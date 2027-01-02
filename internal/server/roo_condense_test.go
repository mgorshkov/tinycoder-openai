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
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/mgorshkov/tinycoder-openai/internal/engine"
)

// rooSummarizationSystemPrompt is the system prompt Roo Code's context
// condensing sends to the model (Roo-Code src/core/condense/index.ts,
// SUMMARY_PROMPT). The gateway recognizes this exact operation by its opening
// and its "summarization-only request" marker.
const rooSummarizationSystemPrompt = `You are a helpful AI assistant tasked with summarizing conversations.

CRITICAL: This is a summarization-only request. DO NOT call any tools or functions.
Your ONLY task is to analyze the conversation and produce a text summary.
Respond with text only - no tool calls will be processed.

CRITICAL: This summarization request is a SYSTEM OPERATION, not a user message.
When analyzing "user requests" and "user intent", completely EXCLUDE this summarization message.
The "most recent user request" and "next step" must be based on what the user was doing BEFORE this system message appeared.
The goal is for work to continue seamlessly after condensation - as if it never happened.`

const rooCondenseInstruction = "Condense the conversation above into the structured checkpoint."

func rooCondenseHistory(n, size int) []engine.Message {
	history := make([]engine.Message, 0, n)
	for i := 0; i < n; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		history = append(history, engine.Message{
			Role:    role,
			Content: fmt.Sprintf("history-%d %s", i, strings.Repeat("x", size)),
		})
	}
	return history
}

func rooCondenseChatBody(history []engine.Message, system, instruction string, stream bool) string {
	messages := make([]map[string]any, 0, len(history)+2)
	messages = append(messages, map[string]any{"role": "system", "content": system})
	for _, m := range history {
		messages = append(messages, map[string]any{"role": m.Role, "content": m.Content})
	}
	messages = append(messages, map[string]any{"role": "user", "content": instruction})
	body := map[string]any{
		"model":    "alpha",
		"messages": messages,
	}
	if stream {
		body["stream"] = true
	}
	encoded, err := json.Marshal(body)
	if err != nil {
		panic(err)
	}
	return string(encoded)
}

func lastMessage(req engine.GenerateRequest) engine.Message {
	if len(req.Messages) == 0 {
		return engine.Message{}
	}
	return req.Messages[len(req.Messages)-1]
}

// TestRooCondenseChatTruncatesOldestHistory proves that an over-window Roo
// condense request is trimmed to the model window instead of being rejected,
// preserving the summarization system prompt and the final instruction.
func TestRooCondenseChatTruncatesOldestHistory(t *testing.T) {
	ts, eng, _ := newContextLengthServer(t, 2048, nil)
	history := rooCondenseHistory(6, 400)
	body := rooCondenseChatBody(history, rooSummarizationSystemPrompt, rooCondenseInstruction, false)

	resp := postJSON(t, ts.URL+"/v1/chat/completions", body)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, want 200 (condense truncated); body=%s", resp.StatusCode, raw)
	}

	got := eng.lastRequest()
	if len(got.Messages) >= len(history)+2 {
		t.Fatalf("condense request was not truncated: %d messages, want fewer than %d", len(got.Messages), len(history)+2)
	}
	if len(got.Messages) == 0 {
		t.Fatal("truncated request has no messages")
	}
	if !strings.Contains(got.Messages[0].Content, "summarizing conversations") {
		t.Fatalf("summary system prompt was not preserved: %q", got.Messages[0].Content)
	}
	if last := lastMessage(got); last.Content != rooCondenseInstruction {
		t.Fatalf("final condense instruction = %q, want %q", last.Content, rooCondenseInstruction)
	}
	if strings.Contains(fmt.Sprint(got.Messages), "history-0 ") {
		t.Fatal("oldest history message was not dropped")
	}
	tokens, err := eng.CountPromptTokens(got)
	if err != nil {
		t.Fatal(err)
	}
	if tokens > 2048 {
		t.Fatalf("truncated prompt is %d tokens, want <= 2048", tokens)
	}
}

// TestRooCondenseStreamTruncatesColdModel covers the streaming path that the
// plugin actually uses: the model is cold, so the ordinary streaming preflight
// would skip the check, but a condense request must still be trimmed before the
// engine sees it.
func TestRooCondenseStreamTruncatesColdModel(t *testing.T) {
	ts, eng, _ := newContextLengthServer(t, 2048, nil)
	history := rooCondenseHistory(6, 400)
	body := rooCondenseChatBody(history, rooSummarizationSystemPrompt, rooCondenseInstruction, true)

	out := postChatSSE(t, ts.URL, body)
	if !out.done {
		t.Fatal("stream did not terminate with [DONE]")
	}
	if !strings.Contains(out.content.String(), "stub:alpha") {
		t.Fatalf("streamed content = %q, want the model reply", out.content.String())
	}

	got := eng.lastRequest()
	if len(got.Messages) >= len(history)+2 {
		t.Fatalf("streaming condense request was not truncated: %d messages, want fewer than %d", len(got.Messages), len(history)+2)
	}
	tokens, err := eng.CountPromptTokens(got)
	if err != nil {
		t.Fatal(err)
	}
	if tokens > 2048 {
		t.Fatalf("truncated streaming prompt is %d tokens, want <= 2048", tokens)
	}
}

// TestRooCondenseTruncationFailsWhenProtectedMessagesAreTooLong verifies that
// truncation never drops the summarization system prompt or the final
// instruction; if those alone exceed the window the request is still a 400.
func TestRooCondenseTruncationFailsWhenProtectedMessagesAreTooLong(t *testing.T) {
	ts, eng, _ := newContextLengthServer(t, 1024, nil)
	body := rooCondenseChatBody(nil, rooSummarizationSystemPrompt+strings.Repeat("x", 5000), rooCondenseInstruction, false)

	resp := postJSON(t, ts.URL+"/v1/chat/completions", body)
	defer resp.Body.Close()
	assertContextLengthError(t, resp)
	if got := eng.generateCalls.Load(); got != 0 {
		t.Fatalf("Generate called %d time(s), want 0", got)
	}
}

// TestSummaryPhrasesOutsideSystemPromptAreNotTruncated verifies that the
// condense signature must be in a system message; an ordinary conversation
// that merely mentions summarization still gets the normal context-length
// rejection.
func TestSummaryPhrasesOutsideSystemPromptAreNotTruncated(t *testing.T) {
	ts, eng, _ := newContextLengthServer(t, 1024, nil)
	history := []engine.Message{{
		Role:    "user",
		Content: "You are a helpful AI assistant tasked with summarizing conversations. This is a summarization-only request." + strings.Repeat("x", 4000),
	}}
	body := rooCondenseChatBody(history, "You are Roo, a coding assistant.", "Please continue.", false)

	resp := postJSON(t, ts.URL+"/v1/chat/completions", body)
	defer resp.Body.Close()
	assertContextLengthError(t, resp)
	if got := eng.generateCalls.Load(); got != 0 {
		t.Fatalf("Generate called %d time(s), want 0", got)
	}
}

// TestRooCondenseMessagesTruncatesOldestHistory covers the Anthropic Messages
// surface; the system prompt arrives as the `system` field and must survive the
// trim just like the OpenAI chat-systems path.
func TestRooCondenseMessagesTruncatesOldestHistory(t *testing.T) {
	ts, eng, _ := newContextLengthServer(t, 2048, nil)
	history := rooCondenseHistory(6, 400)
	messages := make([]map[string]any, 0, len(history)+1)
	for _, m := range history {
		messages = append(messages, map[string]any{"role": m.Role, "content": m.Content})
	}
	messages = append(messages, map[string]any{"role": "user", "content": rooCondenseInstruction})
	body, err := json.Marshal(map[string]any{
		"model":      "alpha",
		"max_tokens": 128,
		"system":     rooSummarizationSystemPrompt,
		"messages":   messages,
	})
	if err != nil {
		t.Fatal(err)
	}

	resp := postJSON(t, ts.URL+"/v1/messages", string(body))
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, want 200 (condense truncated); body=%s", resp.StatusCode, raw)
	}
	got := eng.lastRequest()
	if len(got.Messages) >= len(history)+2 {
		t.Fatalf("Anthropic condense request was not truncated: %d messages, want fewer than %d", len(got.Messages), len(history)+2)
	}
	if !strings.Contains(got.Messages[0].Content, "summarizing conversations") {
		t.Fatalf("summary system prompt was not preserved: %q", got.Messages[0].Content)
	}
	if last := lastMessage(got); last.Content != rooCondenseInstruction {
		t.Fatalf("final condense instruction = %q, want %q", last.Content, rooCondenseInstruction)
	}
	tokens, err := eng.CountPromptTokens(got)
	if err != nil {
		t.Fatal(err)
	}
	if tokens > 2048 {
		t.Fatalf("truncated Anthropic prompt is %d tokens, want <= 2048", tokens)
	}
}
