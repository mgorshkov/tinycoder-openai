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

package server

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
	"time"

	"github.com/mgorshkov/tinycoder-openai/internal/engine"
)

// ---- Models ----

// modelObject is a single entry in the models list, in an OpenAI-compatible
// shape extended with tinycoder metadata.
type modelObject struct {
	ID            string   `json:"id"`
	Object        string   `json:"object"`
	Created       int64    `json:"created"`
	OwnedBy       string   `json:"owned_by"`
	Name          string   `json:"name,omitempty"`
	Architecture  string   `json:"architecture,omitempty"`
	Quantization  string   `json:"quantization,omitempty"`
	ContextLength int      `json:"context_length"`
	SizeBytes     int64    `json:"size_bytes,omitempty"`
	Loaded        bool     `json:"loaded"`
	Capabilities  []string `json:"capabilities,omitempty"`
	Description   string   `json:"description,omitempty"`
}

type modelsResponse struct {
	Object string        `json:"object"`
	Data   []modelObject `json:"data"`
}

// ---- Chat / completions request ----

type chatMessage struct {
	Role    string         `json:"role"`
	Content messageContent `json:"content"`

	// Tool-calling fields (OpenAI Chat Completions). ToolCalls is populated on
	// assistant messages; ToolCallID/Name identify the call a "tool" role
	// message is answering.
	ToolCalls  []toolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	Name       string     `json:"name,omitempty"`

	// ReasoningContent (or the older "reasoning" spelling) is replayed assistant
	// reasoning. Muse-Glimmer's chat template emits it as an assistant "to=self"
	// channel message; other architectures ignore it.
	ReasoningContent string `json:"reasoning_content,omitempty"`
	Reasoning        string `json:"reasoning,omitempty"`

	// Recipient preserves a native assistant-channel recipient when a client
	// replays one. OpenAI clients normally omit it.
	Recipient string `json:"recipient,omitempty"`
}

// reasoningText returns the assistant reasoning carried in either the modern
// or legacy field name.
func (m chatMessage) reasoningText() string {
	if m.ReasoningContent != "" {
		return m.ReasoningContent
	}
	return m.Reasoning
}

// ---- Tool calling (OpenAI Chat Completions) ----

// toolCall is a function invocation emitted by the model.
type toolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function functionCall `json:"function"`
}

// functionCall is the name/arguments pair of a toolCall. Arguments is kept as a
// raw JSON string: OpenAI models return it string-encoded, but some emit an
// object, so argString accepts both.
type functionCall struct {
	Name      string    `json:"name,omitempty"`
	Arguments argString `json:"arguments"`
}

// toolCallDelta is the streaming form of a toolCall, indexed so fragments can be
// reassembled.
type toolCallDelta struct {
	Index    int          `json:"index"`
	ID       string       `json:"id,omitempty"`
	Type     string       `json:"type,omitempty"`
	Function functionCall `json:"function"`
}

// functionDefinition is one function in a request's tools array.
type functionDefinition struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

// toolDefinition is an entry of the request's tools array.
type toolDefinition struct {
	Type     string             `json:"type"`
	Function functionDefinition `json:"function"`
}

// toolChoice mirrors OpenAI's tool_choice: a mode string ("auto", "none",
// "required") or an object selecting a specific function.
type toolChoice struct {
	Mode string
	Name string
}

func (t *toolChoice) UnmarshalJSON(b []byte) error {
	b = bytes.TrimSpace(b)
	if len(b) == 0 || string(b) == "null" {
		return nil
	}
	if b[0] == '"' {
		var s string
		if err := json.Unmarshal(b, &s); err != nil {
			return err
		}
		t.Mode = s
		return nil
	}
	var obj struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(b, &obj); err != nil {
		return err
	}
	t.Mode = obj.Type
	t.Name = obj.Function.Name
	return nil
}

// argString carries a function's arguments. OpenAI clients send a stringified
// JSON object; this also tolerates a literal object/array by preserving its raw
// JSON. It always marshals back to a string.
type argString string

func (a *argString) UnmarshalJSON(b []byte) error {
	b = bytes.TrimSpace(b)
	if len(b) == 0 || string(b) == "null" {
		*a = ""
		return nil
	}
	if b[0] == '"' {
		var s string
		if err := json.Unmarshal(b, &s); err != nil {
			return err
		}
		*a = argString(s)
		return nil
	}
	*a = argString(string(b))
	return nil
}

func (a argString) MarshalJSON() ([]byte, error) {
	return json.Marshal(string(a))
}

// MarshalJSON emits the OpenAI wire shape, including tool-calling fields.
func (m chatMessage) MarshalJSON() ([]byte, error) {
	type wire struct {
		Role       string         `json:"role"`
		Content    messageContent `json:"content"`
		ToolCalls  []toolCall     `json:"tool_calls,omitempty"`
		ToolCallID string         `json:"tool_call_id,omitempty"`
		Name       string         `json:"name,omitempty"`
	}
	return json.Marshal(wire{
		Role:       m.Role,
		Content:    m.Content,
		ToolCalls:  m.ToolCalls,
		ToolCallID: m.ToolCallID,
		Name:       m.Name,
	})
}

// messageContent is a message's content, which OpenAI-compatible clients send
// either as a plain string or as an array of typed content parts, e.g.
// [{"type":"text","text":"hello"}]. It unmarshals both shapes and renders to
// plain text, so multimodal-shaped requests still generate a completion.
type messageContent struct {
	text string
}

// contentPart is one entry of an array-form content value. Only text parts
// carry promotable data; other part types (images, etc.) are ignored.
type contentPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

func (c *messageContent) UnmarshalJSON(b []byte) error {
	b = bytes.TrimSpace(b)
	if len(b) == 0 || string(b) == "null" {
		c.text = ""
		return nil
	}
	switch b[0] {
	case '"':
		var s string
		if err := json.Unmarshal(b, &s); err != nil {
			return err
		}
		c.text = s
		return nil
	case '[':
		var parts []contentPart
		if err := json.Unmarshal(b, &parts); err != nil {
			return err
		}
		var sb strings.Builder
		for _, p := range parts {
			if p.Text == "" {
				continue
			}
			if sb.Len() > 0 {
				sb.WriteByte('\n')
			}
			sb.WriteString(p.Text)
		}
		c.text = sb.String()
		return nil
	default:
		return errors.New("message content must be a string or an array of parts")
	}
}

func (c messageContent) MarshalJSON() ([]byte, error) {
	return json.Marshal(c.text)
}

type generationRequest struct {
	Model  string        `json:"model"`
	Prompt string        `json:"prompt,omitempty"`
	Input  string        `json:"input,omitempty"`
	Stream bool          `json:"stream,omitempty"`
	Chat   []chatMessage `json:"messages,omitempty"`

	// StreamOptions mirrors OpenAI's stream_options object. Only include_usage
	// changes server behavior: when true, a final usage-only chunk is emitted
	// before the terminating [DONE].
	StreamOptions *streamOptions `json:"stream_options,omitempty"`

	// Tool calling (OpenAI Chat Completions).
	Tools             []toolDefinition `json:"tools,omitempty"`
	ToolChoice        *toolChoice      `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool            `json:"parallel_tool_calls,omitempty"`

	MaxTokens     *int     `json:"max_tokens,omitempty"`
	Temperature   *float32 `json:"temperature,omitempty"`
	TopP          *float32 `json:"top_p,omitempty"`
	TopK          *float32 `json:"top_k,omitempty"`
	RepeatPenalty *float32 `json:"repeat_penalty,omitempty"`
	RepeatLastN   *int     `json:"repeat_last_n,omitempty"`
	Seed          *uint32  `json:"seed,omitempty"`
}

// streamOptions is the OpenAI stream_options object. Unknown sub-fields are
// ignored; only include_usage is honored.
type streamOptions struct {
	IncludeUsage bool `json:"include_usage,omitempty"`
}

func (r generationRequest) promptText() string {
	if r.Prompt != "" {
		return r.Prompt
	}
	return r.Input
}

// ---- Responses ----

type usageDTO struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type completionResponse struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []completionChoice `json:"choices"`
	Usage   usageDTO           `json:"usage"`
}

type completionChoice struct {
	Index        int    `json:"index"`
	Text         string `json:"text"`
	FinishReason string `json:"finish_reason"`
}

type chatResponse struct {
	ID      string       `json:"id"`
	Object  string       `json:"object"`
	Created int64        `json:"created"`
	Model   string       `json:"model"`
	Choices []chatChoice `json:"choices"`
	Usage   usageDTO     `json:"usage"`
}

type chatChoice struct {
	Index        int         `json:"index"`
	Message      chatMessage `json:"message"`
	FinishReason string      `json:"finish_reason"`
}

// ---- Streaming chunks ----

type completionChunk struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []completionChoice `json:"choices"`
	// Usage is only populated on the final chunk when the client requested
	// stream_options.include_usage.
	Usage *usageDTO `json:"usage,omitempty"`
}

type delta struct {
	Role      string          `json:"role,omitempty"`
	Content   string          `json:"content,omitempty"`
	ToolCalls []toolCallDelta `json:"tool_calls,omitempty"`
}

type chatChunk struct {
	ID      string            `json:"id"`
	Object  string            `json:"object"`
	Created int64             `json:"created"`
	Model   string            `json:"model"`
	Choices []chatChoiceDelta `json:"choices"`
	// Usage is only populated on the final chunk when the client requested
	// stream_options.include_usage.
	Usage *usageDTO `json:"usage,omitempty"`
}

type chatChoiceDelta struct {
	Index        int    `json:"index"`
	Delta        delta  `json:"delta"`
	FinishReason string `json:"finish_reason,omitempty"`
}

// ---- Errors ----

type errorBody struct {
	Error errorDetail `json:"error"`
}

type errorDetail struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    string `json:"code,omitempty"`
}

func nowUnix() int64 { return time.Now().Unix() }

// errorTypeFor maps an error to an OpenAI-style type string.
func errorTypeFor(err error) string {
	switch {
	case errors.Is(err, ErrModelNotFound), errors.Is(err, engine.ErrContextLength):
		return "invalid_request_error"
	default:
		return "server_error"
	}
}
