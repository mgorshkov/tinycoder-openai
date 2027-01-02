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

package engine

import (
	"context"
	"fmt"
	"strings"
	"time"
)

// Stub is a deterministic in-process Engine used for development, tests and
// deployments built without the native inference library. It does not run a
// real model: it echoes a short, well-formed response derived from the prompt
// so the whole HTTP surface (registry, streaming, chat templates, accounting)
// can be exercised.
type Stub struct {
	modelID string
	loaded  bool
	info    ModelInfo
}

// NewStub returns a stub engine bound to modelID.
func NewStub(modelID string) *Stub {
	return &Stub{modelID: modelID}
}

// Load marks the stub loaded and fabricates plausible model info.
func (s *Stub) Load(ctx context.Context, opts LoadOptions) error {
	s.loaded = true
	seq := opts.MaxSeqLen
	if seq == 0 {
		seq = 262144
	}
	s.info = ModelInfo{
		ID:            s.modelID,
		Name:          s.modelID,
		Architecture:  "stub",
		NumLayers:     28,
		HiddenSize:    1536,
		NumHeads:      12,
		NumKVHeads:    2,
		VocabSize:     151936,
		MaxSeqLen:     seq,
		ContextLength: seq,
	}
	return nil
}

// Unload clears the stub state.
func (s *Stub) Unload() error { s.loaded = false; s.info = ModelInfo{}; return nil }

// Loaded reports whether Load has been called.
func (s *Stub) Loaded() bool { return s.loaded }

// Info returns fabricated metadata.
func (s *Stub) Info() ModelInfo { return s.info }

// Capabilities reports the stub's feature set.
func (s *Stub) Capabilities() Capabilities {
	return Capabilities{Native: false, Streaming: true, Chat: true}
}

// CountPromptTokens estimates the prompt's token count (about four bytes per
// token) without a real tokenizer. Chat messages include a small per-message
// overhead for the role/template markers the native engine would render.
func (s *Stub) CountPromptTokens(req GenerateRequest) (int, error) {
	if len(req.Messages) > 0 {
		n := 0
		for _, m := range req.Messages {
			n += len(m.Content)/4 + 4
		}
		return n, nil
	}
	n := len(req.Prompt) / 4
	if n < 1 {
		n = 1
	}
	return n, nil
}

// Generate emits a deterministic token stream. Words of a canned reply are
// streamed one at a time with small delays so streaming clients can be tested.
func (s *Stub) Generate(ctx context.Context, req GenerateRequest, onToken TokenFunc) (Usage, error) {
	if !s.loaded {
		return Usage{}, ErrNotLoaded
	}
	// Mimic the native engine: a prompt that does not fit the window is refused
	// with zero generated tokens and ErrContextLength, not an empty success.
	if s.info.ContextLength > 0 {
		if n, err := s.CountPromptTokens(req); err == nil && n > s.info.ContextLength {
			usage := Usage{PromptTokens: n, TotalTokens: n}
			return usage, fmt.Errorf("%w: prompt is too long: %d tokens > %d maximum",
				ErrContextLength, n, s.info.ContextLength)
		}
	}
	promptPreview := strings.TrimSpace(req.Prompt)
	if len(req.Messages) > 0 {
		promptPreview = strings.TrimSpace(req.Messages[len(req.Messages)-1].Content)
	}
	if len(promptPreview) > 80 {
		promptPreview = promptPreview[:80]
	}
	reply := fmt.Sprintf("[stub:%s] Received %d message(s). Last input: %q", s.modelID, len(req.Messages)+1, promptPreview)

	promptTokens := (len(promptPreview) + 3) / 4
	if promptTokens < 1 {
		promptTokens = 1
	}
	var usage Usage
	usage.PromptTokens = promptTokens

	words := strings.Fields(reply)
	usage.StopReason = "stop"
	if req.MaxTokens > 0 && len(words) > req.MaxTokens {
		words = words[:req.MaxTokens]
		usage.StopReason = "length"
	}
	for i, w := range words {
		select {
		case <-ctx.Done():
			return usage, ErrContextCanceled
		default:
		}
		text := w
		if i < len(words)-1 {
			text += " "
		}
		usage.CompletionTokens++
		if onToken != nil && !onToken(Token{ID: int32(i), Text: text}) {
			break
		}
		// Small pacing delay so SSE streams chunk realistically.
		select {
		case <-ctx.Done():
			return usage, ErrContextCanceled
		case <-time.After(10 * time.Millisecond):
		}
	}
	usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
	return usage, nil
}
