/*
 ⚡ TinyCoder AI

 Copyright (c) 2026-2027 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
*/

// Package engine defines the backend-agnostic contract used by the
// tinycoder-openai server to run model inference.
//
// The OpenAPI HTTP layer never talks to C++ directly: it depends only on the
// Engine interface below. The real implementation lives in
// internal/engine/native (CGO + a thin C ABI shim over the tinycoder-inference
// C++ engine), while tests inject a fake. This keeps the HTTP surface fully
// testable without the native toolchain.
package engine

import (
	"context"
	"errors"
	"time"
)

// Sentinel errors returned by Engine implementations.
var (
	// ErrUnavailable indicates the native inference engine could not be used
	// (binary built without native support, or the shared library is missing).
	ErrUnavailable = errors.New("native inference engine unavailable")
	// ErrNotLoaded indicates the engine has no model loaded.
	ErrNotLoaded = errors.New("model not loaded")
	// ErrContextCanceled wraps StopIteration from a canceled request.
	ErrContextCanceled = errors.New("generation canceled")
	// ErrNoToken indicates no token and no progress was reported within the
	// configured inactivity window. It surfaces a hung/misconfigured engine as a
	// bounded (non-200) failure instead of letting the request wedge forever.
	ErrNoToken = errors.New("no token produced within timeout")
	// ErrContextLength indicates the prompt does not fit the model's context
	// window. The callers map it to a client error instead of streaming an
	// empty success.
	ErrContextLength = errors.New("context length exceeded")
)

// Message is a single chat turn.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// LoadOptions configures a single model load.
type LoadOptions struct {
	ModelPath string
	NThreads  int
	MaxSeqLen int
}

// ModelInfo is the runtime metadata reported for a loaded model.
type ModelInfo struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	Architecture  string `json:"architecture"`
	Quantization  string `json:"quantization,omitempty"`
	NumLayers     int    `json:"num_layers"`
	HiddenSize    int    `json:"hidden_size"`
	NumHeads      int    `json:"num_attention_heads"`
	NumKVHeads    int    `json:"num_kv_heads"`
	VocabSize     int    `json:"vocab_size"`
	MaxSeqLen     int    `json:"max_seq_len"`
	ContextLength int    `json:"context_length"`
	SizeBytes     int64  `json:"size_bytes,omitempty"`
}

// GenerateRequest is a single completion request.
//
// Exactly one of Prompt or Messages should be set. When Messages is non-empty
// it takes precedence and is rendered through the model's chat template.
type GenerateRequest struct {
	Model    string
	Prompt   string
	Messages []Message

	MaxTokens     int
	Temperature   float32
	TopP          float32
	TopK          float32
	RepeatPenalty float32
	RepeatLastN   int
	Seed          uint32

	// NoTokenTimeout bounds engine inactivity: generation is aborted when
	// neither a token has been emitted nor prefill progress reported for this
	// long (0 disables). The manager populates it from configuration and also
	// enforces it itself, resetting the clock on tokens and on OnProgress;
	// native engines additionally treat each abort-predicate poll as activity.
	NoTokenTimeout time.Duration
	// OnProgress, when non-nil, is called from the engine's worker thread when
	// it makes progress without emitting a token (a long prefill). It must be
	// cheap and non-blocking, and safe to call concurrently with onToken.
	OnProgress ProgressFunc
	// HardTimeout bounds the total wall-clock time of one Generate call
	// (0 disables). When exceeded the engine worker is abandoned and the call
	// returns ErrContextCanceled, so the concurrency slot and the model lock
	// are always released even if the engine overruns.
	HardTimeout time.Duration
}

// Token is one generated token (id + decoded text).
type Token struct {
	ID   int32  `json:"id"`
	Text string `json:"text"`
}

// Usage reports token accounting for a request.
type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
	// StopReason is set by engines that know why generation ended:
	// "length" (max tokens), "stop" (EOS or caller stop), or "error".
	StopReason string `json:"-"`
}

// GenerateResult is the aggregate result of a Generate call.
type GenerateResult struct {
	Text   string
	Tokens []Token
	Usage  Usage
}

// TokenFunc is invoked for every generated token. Returning false requests an
// early stop; the engine then unwinds cleanly.
type TokenFunc func(Token) bool

// ProgressFunc reports engine progress that has not produced a token yet (a
// long prefill). It must be cheap and non-blocking, and safe to call
// concurrently with onToken from the engine's own threads.
type ProgressFunc func()

// AbortFunc is a cheap, non-blocking predicate the engine polls between
// per-layer / per-block units of work (and between tokens). Returning true
// requests a cooperative stop. It must be safe to call concurrently with
// onToken from the engine's own threads.
type AbortFunc func() bool

// Capabilities describes what an Engine implementation supports. It is exposed
// through the models endpoint so clients can feature-detect.
type Capabilities struct {
	Native    bool `json:"native"`
	Streaming bool `json:"streaming"`
	Chat      bool `json:"chat"`
}

// Engine is the contract every inference backend must satisfy. Implementations
// are not required to be goroutine-safe: the load manager guarantees a single
// caller per loaded model at a time.
type Engine interface {
	// Load loads the model at opts.ModelPath. It must be idempotent-safe for a
	// fresh instance and return a descriptive error on failure.
	Load(ctx context.Context, opts LoadOptions) error
	// Unload releases the model and all associated memory.
	Unload() error
	// Loaded reports whether a model is currently resident.
	Loaded() bool
	// Info returns runtime metadata for the loaded model (zero value if none).
	Info() ModelInfo
	// Generate streams tokens through onToken (which may be nil) and returns
	// aggregate token usage. Implementations abort cooperatively when ctx is
	// canceled (they must check ctx between layers/blocks, not only per token).
	Generate(ctx context.Context, req GenerateRequest, onToken TokenFunc) (Usage, error)
	// CountPromptTokens renders the request's prompt (through the model's chat
	// template when Messages are set) and returns its token count. Engines that
	// cannot tokenize return 0 with an error; callers skip the window check.
	CountPromptTokens(req GenerateRequest) (int, error)
	// Capabilities reports supported features.
	Capabilities() Capabilities
}

// Factory constructs a fresh, empty Engine for the given model id.
type Factory func(modelID string) Engine
