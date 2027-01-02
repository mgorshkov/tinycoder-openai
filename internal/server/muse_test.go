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
	"bufio"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mgorshkov/tinycoder-openai/internal/config"
	"github.com/mgorshkov/tinycoder-openai/internal/engine"
)

// museFixedEngine emits a fixed token sequence so the Muse channel/tool
// translation can be tested without a native model.
type museFixedEngine struct {
	*engine.Stub
	tokens []string

	mu      sync.Mutex
	req     engine.GenerateRequest
	emitted int
	genErr  error

	gateAfter int
	gate      chan struct{}
}

func (e *museFixedEngine) Generate(ctx context.Context, req engine.GenerateRequest, onToken engine.TokenFunc) (engine.Usage, error) {
	e.mu.Lock()
	e.req = req
	e.mu.Unlock()

	var usage engine.Usage
	usage.StopReason = "stop"
	for _, text := range e.tokens {
		select {
		case <-ctx.Done():
			return usage, engine.ErrContextCanceled
		default:
		}
		e.mu.Lock()
		e.emitted++
		e.mu.Unlock()
		usage.CompletionTokens++
		if onToken != nil && !onToken(engine.Token{Text: text}) {
			break
		}
		if e.gateAfter > 0 && usage.CompletionTokens == e.gateAfter && e.gate != nil {
			<-e.gate
		}
	}
	if req.MaxTokens > 0 && usage.CompletionTokens >= req.MaxTokens {
		usage.StopReason = "length"
	}
	usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
	if e.genErr != nil {
		return usage, e.genErr
	}
	return usage, nil
}

func (e *museFixedEngine) lastRequest() engine.GenerateRequest {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.req
}

func (e *museFixedEngine) emittedCount() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.emitted
}

func newMuseTestServer(t *testing.T, tokens []string) (*httptest.Server, *museFixedEngine) {
	t.Helper()
	return newMuseTestServerWithConfig(t, tokens, nil)
}

func newMuseTestServerWithConfig(t *testing.T, tokens []string, mutate func(*config.Config)) (*httptest.Server, *museFixedEngine) {
	t.Helper()
	cfg := testConfig()
	cfg.Models = []config.RegistryModel{{
		ID:            "muse",
		Name:          "Muse",
		File:          "muse.gguf",
		Architecture:  "muse-glimmer",
		ContextLength: 8192,
	}}
	cfg.MaxConcurrent = 1
	if mutate != nil {
		mutate(&cfg)
	}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	var eng *museFixedEngine
	mgr := NewManager(cfg, func(id string) engine.Engine {
		eng = &museFixedEngine{Stub: engine.NewStub(id), tokens: tokens}
		return eng
	}, log)
	srv := New(cfg, mgr, log)
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return ts, eng
}

const museToolCallOutput = " to=self<|message|>need files<|eom|>" +
	"<|start|>assistant to=commentary<|message|>Listing files.<|eom|>" +
	"<|start|>assistant to=bash<|message|><atem:function_calls>\n" +
	"<atem:invoke name=\"bash\">\n" +
	"<atem:parameter name=\"command\">ls -la</atem:parameter>\n" +
	"</atem:invoke>\n</atem:function_calls><|eot|>"

const museChatBody = `{
  "model": "muse",
  "messages": [
    {"role": "system", "content": "You are Roo"},
    {"role": "user", "content": "List the files"}
  ],
  "tools": [{
    "type": "function",
    "function": {
      "name": "bash",
      "description": "Run a command.",
      "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
    }
  }],
  "tool_choice": "auto"
}`

func TestRenderMuseChatUsesNativeTools(t *testing.T) {
	msgs := []chatMessage{
		{Role: "system", Content: messageContent{text: "You are Roo"}},
		{Role: "user", Content: messageContent{text: "List the files"}},
		{
			Role: "assistant",
			ToolCalls: []toolCall{{
				ID:       "call_1",
				Type:     "function",
				Function: functionCall{Name: "bash", Arguments: `{"command":"ls"}`},
			}},
		},
		{Role: "tool", ToolCallID: "call_1", Content: messageContent{text: "a.txt"}},
		{Role: "user", Content: messageContent{text: "Summarize"}},
	}
	tools := []toolDefinition{{
		Type: "function",
		Function: functionDefinition{
			Name:        "bash",
			Description: "Run a command.",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"command":{"type":"string"}}}`),
		},
	}}
	prompt := renderMuseChat(msgs, tools, "", false, time.Date(2026, 12, 29, 12, 0, 0, 0, time.UTC))

	for _, want := range []string{
		"<|begin_of_text|><|start|>system<|message|>",
		`{"name": "bash", "description": "Run a command.", "parameters": `,
		`"additionalProperties": false`,
		`# Valid recipients: "self", "commentary", "[func_name] (e.g., bash)", "user".`,
		"<|start|>assistant to=bash<|message|><atem:function_calls>",
		`<atem:invoke name="bash">`,
		`<atem:parameter name="command">ls</atem:parameter>`,
		"<|start|>tool bash<|message|><tool_output name=\"bash\">\na.txt\n</tool_output>",
		"<|start|>user<|message|>Summarize<|eot|>",
	} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("prompt missing %q:\n%s", want, prompt)
		}
	}
	if strings.Contains(prompt, "<tool_call>") {
		t.Fatalf("Muse prompt must not contain the generic <tool_call> protocol:\n%s", prompt)
	}
}

func TestParseMuseOutputStripsChannels(t *testing.T) {
	raw := " to=self<|message|>private reasoning<|eom|>" +
		"<|start|>assistant to=commentary<|message|>Working on it.<|eom|>" +
		"<|start|>assistant to=user<|message|>Done.<|eot|>"
	content, calls := parseMuseOutput(raw, nil, false, "")
	if len(calls) != 0 {
		t.Fatalf("unexpected calls: %+v", calls)
	}
	if content != "Working on it.\n\nDone." {
		t.Fatalf("content = %q", content)
	}
	if strings.Contains(content, "<|") || strings.Contains(content, "private reasoning") {
		t.Fatalf("control/reasoning text leaked into content: %q", content)
	}
}

func TestParseMuseToolCallFormats(t *testing.T) {
	tools := []toolDefinition{{
		Type: "function",
		Function: functionDefinition{
			Name: "bash",
			Parameters: json.RawMessage(`{"type":"object","properties":{
				"description":{"type":"string"},
				"command":{"type":"string"},
				"timeout_ms":{"type":"integer"}
			}}`),
		},
	}}
	cases := []struct {
		name string
		body string
		want string
	}{
		{
			name: "atem wrapper",
			body: `<atem:function_calls><atem:invoke name="bash">` +
				`<atem:parameter name="command">pwd</atem:parameter>` +
				`<atem:parameter name="timeout_ms">1000</atem:parameter>` +
				`</atem:invoke></atem:function_calls>`,
			want: `{"command":"pwd","timeout_ms":1000}`,
		},
		{
			name: "bare parameters",
			body: `<atem:parameter name="description">list</atem:parameter>` +
				`<atem:parameter name="command">ls</atem:parameter>`,
			want: `{"command":"ls","description":"list"}`,
		},
		{
			name: "function block with arguments object",
			body: `<function name="bash">` +
				`<parameter name="arguments">{"command":"ls"}</parameter>` +
				`</function>`,
			want: `{"command":"ls"}`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			calls := parseMuseToolCalls("bash", tc.body, museToolParamTypes(tools))
			if len(calls) != 1 {
				t.Fatalf("got %d calls: %+v", len(calls), calls)
			}
			call := calls[0]
			if call.Function.Name != "bash" || call.ID == "" || call.Type != "function" {
				t.Fatalf("call = %+v", call)
			}
			if got := string(call.Function.Arguments); got != tc.want {
				t.Fatalf("arguments = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestMuseShouldStopAfterToolCall(t *testing.T) {
	toolOnly := " to=self<|message|>x<|eom|><|start|>assistant to=bash<|message|>" +
		`<atem:parameter name="command">ls</atem:parameter>`
	if museShouldStop(toolOnly) {
		t.Fatal("must not stop while the tool call is still streaming")
	}
	toolThenUser := toolOnly + "<|eom|><|start|>assistant to=user<|message|>"
	if !museShouldStop(toolThenUser) {
		t.Fatal("must stop when a non-tool channel follows a tool call")
	}
	twoTools := toolOnly + "<|eom|><|start|>assistant to=bash<|message|>" +
		`<atem:parameter name="command">pwd</atem:parameter>`
	if museShouldStop(twoTools) {
		t.Fatal("consecutive tool calls must not stop the stream")
	}
}

func TestMuseChatNonStreamingToolCall(t *testing.T) {
	ts, eng := newMuseTestServer(t, []string{museToolCallOutput})
	resp := postJSON(t, ts.URL+"/v1/chat/completions", museChatBody)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d body=%s", resp.StatusCode, b)
	}
	var out chatResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if len(out.Choices) != 1 || out.Choices[0].FinishReason != "tool_calls" {
		t.Fatalf("choice = %+v", out.Choices)
	}
	msg := out.Choices[0].Message
	if len(msg.ToolCalls) != 1 || msg.ToolCalls[0].Function.Name != "bash" {
		t.Fatalf("tool_calls = %+v", msg.ToolCalls)
	}
	if got := string(msg.ToolCalls[0].Function.Arguments); got != `{"command":"ls -la"}` {
		t.Fatalf("arguments = %q", got)
	}
	if msg.Content.text != "Listing files." {
		t.Fatalf("content = %q", msg.Content.text)
	}
	req := eng.lastRequest()
	if !strings.Contains(req.Prompt, `"name": "bash"`) || !strings.Contains(req.Prompt, "<atem:function_calls>") {
		t.Fatalf("native tool prompt not sent:\n%s", req.Prompt)
	}
	if strings.Contains(req.Prompt, "<tool_call>") {
		t.Fatalf("generic tool protocol leaked into Muse prompt:\n%s", req.Prompt)
	}
	if len(req.Messages) != 0 {
		t.Fatalf("Muse request should use a raw prompt, got messages: %+v", req.Messages)
	}
}

func TestMuseChatStreamingToolCall(t *testing.T) {
	ts, _ := newMuseTestServer(t, []string{museToolCallOutput})
	body := strings.TrimSuffix(strings.TrimSpace(museChatBody), "}") + `,"stream":true}`
	resp := postJSON(t, ts.URL+"/v1/chat/completions", body)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d body=%s", resp.StatusCode, b)
	}
	var (
		content    strings.Builder
		toolName   string
		finishSeen string
	)
	for _, ev := range readTestSSE(t, resp.Body) {
		if ev.Data == "[DONE]" {
			continue
		}
		var chunk chatChunk
		if err := json.Unmarshal([]byte(ev.Data), &chunk); err != nil {
			t.Fatalf("bad chunk %q: %v", ev.Data, err)
		}
		for _, ch := range chunk.Choices {
			content.WriteString(ch.Delta.Content)
			for _, tc := range ch.Delta.ToolCalls {
				toolName = tc.Function.Name
			}
			if ch.FinishReason != "" {
				finishSeen = ch.FinishReason
			}
		}
	}
	if finishSeen != "tool_calls" {
		t.Fatalf("finish_reason = %q", finishSeen)
	}
	if toolName != "bash" {
		t.Fatalf("tool delta name = %q", toolName)
	}
	if strings.Contains(content.String(), "<|") || strings.Contains(content.String(), "need files") {
		t.Fatalf("control/reasoning leaked into streamed content: %q", content.String())
	}
}

func TestMuseChatTextResponse(t *testing.T) {
	raw := " to=self<|message|>private<|eom|>" +
		"<|start|>assistant to=user<|message|>Just an answer.<|eot|>"
	ts, _ := newMuseTestServer(t, []string{raw})
	resp := postJSON(t, ts.URL+"/v1/chat/completions", `{
		"model":"muse",
		"messages":[{"role":"user","content":"test"}]
	}`)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d body=%s", resp.StatusCode, b)
	}
	var out chatResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if out.Choices[0].Message.Content.text != "Just an answer." {
		t.Fatalf("content = %q", out.Choices[0].Message.Content.text)
	}
	if len(out.Choices[0].Message.ToolCalls) != 0 {
		t.Fatalf("unexpected tool calls: %+v", out.Choices[0].Message.ToolCalls)
	}
}

func TestMuseStopsAfterToolCallBeforeTrailingChannel(t *testing.T) {
	tokens := []string{
		" to=bash<|message|>",
		`<atem:parameter name="command">ls</atem:parameter>`,
		"<|eom|><|start|>assistant to=user<|message|>",
		"this trailing text must not be generated",
	}
	ts, eng := newMuseTestServer(t, tokens)
	resp := postJSON(t, ts.URL+"/v1/chat/completions", museChatBody)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d body=%s", resp.StatusCode, b)
	}
	if got := eng.emittedCount(); got != 3 {
		t.Fatalf("engine emitted %d tokens, want 3 (stopped after the trailing channel header)", got)
	}
	var out chatResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if len(out.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("tool_calls = %+v", out.Choices[0].Message.ToolCalls)
	}
}

func TestMusePromptBudgetTrimsOldestTurns(t *testing.T) {
	msgs := []chatMessage{{Role: "system", Content: messageContent{text: "You are Roo"}}}
	long := strings.Repeat("history ", 60)
	for i := 0; i < 16; i++ {
		msgs = append(msgs,
			chatMessage{Role: "user", Content: messageContent{text: long}},
			chatMessage{Role: "assistant", Content: messageContent{text: long}},
		)
	}
	msgs = append(msgs, chatMessage{Role: "user", Content: messageContent{text: "latest test"}})
	tools := []toolDefinition{{
		Type: "function",
		Function: functionDefinition{
			Name:        "bash",
			Description: "Run a command.",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"command":{"type":"string"}}}`),
		},
	}}
	now := time.Date(2026, 12, 29, 17, 0, 0, 0, time.UTC)
	full := renderMuseChat(msgs, tools, "", false, now)
	prompt, kept, dropped, originalChars := renderMuseChatBounded(msgs, tools, "", false, now, 2000, nil)
	if dropped == 0 {
		t.Fatalf("expected history to be trimmed, dropped=%d", dropped)
	}
	if originalChars != len(full) {
		t.Fatalf("originalChars = %d, want %d", originalChars, len(full))
	}
	if len(prompt) > 2000*museApproxCharsPerToken {
		t.Fatalf("trimmed prompt is still %d chars (budget %d)", len(prompt), 2000*museApproxCharsPerToken)
	}
	if len(kept) < 2 || kept[0].Role != "system" {
		t.Fatalf("system prompt was not preserved: %+v", kept)
	}
	if last := kept[len(kept)-1]; last.Role != "user" || last.Content.text != "latest test" {
		t.Fatalf("latest turn was not preserved: %+v", last)
	}
	if !strings.Contains(prompt, `"name": "bash"`) || !strings.Contains(prompt, "latest test") {
		t.Fatalf("trimmed prompt lost tools or latest turn:\n%s", prompt)
	}
	if kept[1].Role == "tool" {
		t.Fatalf("trimmed history starts with an orphan tool result: %+v", kept)
	}

	// A zero budget disables trimming.
	unbounded, same, noDrop, _ := renderMuseChatBounded(msgs, tools, "", false, now, 0, nil)
	if noDrop != 0 || len(same) != len(msgs) || unbounded != full {
		t.Fatalf("budget 0 should keep the full history")
	}
}

func TestMusePromptBudgetKeepsLatestUserTurnWithTrailingContext(t *testing.T) {
	// The harness system prompt and tool declarations are fixed overhead. Make
	// the system prompt larger than the budget so the trimmer cannot fit even
	// the latest turn and must exercise its "never drop the latest turn" floor.
	system := strings.Repeat("system instructions ", 3000)
	msgs := []chatMessage{{Role: "system", Content: messageContent{text: system}}}
	long := strings.Repeat("history ", 600)
	for i := 0; i < 8; i++ {
		msgs = append(msgs,
			chatMessage{Role: "user", Content: messageContent{text: long}},
			chatMessage{Role: "assistant", Content: messageContent{text: long}},
		)
	}
	// DSH appends runtime/time/model-selection notices as additional user
	// messages after the actual user prompt. They belong to the same latest
	// turn and must not cause the prompt itself to be dropped.
	msgs = append(msgs,
		chatMessage{Role: "user", Content: messageContent{text: "Let's check the model. Run unit tests please."}},
		chatMessage{Role: "user", Content: messageContent{text: "Time sampled while preparing turn 11, step 1."}},
		chatMessage{Role: "user", Content: messageContent{text: "[model changed: the session continues]"}},
		chatMessage{Role: "user", Content: messageContent{text: "<system-reminder>Current runtime context.</system-reminder>"}},
	)
	now := time.Date(2026, 12, 29, 17, 0, 0, 0, time.UTC)
	prompt, kept, dropped, _ := renderMuseChatBounded(msgs, nil, "", false, now, config.Default().MusePromptTokenBudget, nil)
	if dropped == 0 {
		t.Fatal("expected old history to be dropped")
	}
	for _, want := range []string{
		"Let's check the model. Run unit tests please.",
		"Time sampled while preparing turn 11",
		"[model changed: the session continues]",
		"Current runtime context.",
	} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("trimmed prompt lost latest user turn content %q:\n%s", want, prompt)
		}
	}
	if len(kept) < 5 {
		t.Fatalf("latest user turn was not preserved as a group: %+v", kept)
	}
}

func TestMusePromptBudgetKeepsLatestToolCallGroup(t *testing.T) {
	msgs := []chatMessage{{Role: "system", Content: messageContent{text: "You are Roo"}}}
	old := strings.Repeat("old ", 1000)
	msgs = append(msgs,
		chatMessage{Role: "user", Content: messageContent{text: old}},
		chatMessage{Role: "assistant", Content: messageContent{text: old}},
	)
	long := strings.Repeat("x", 2000)
	msgs = append(msgs,
		chatMessage{Role: "user", Content: messageContent{text: long}},
		chatMessage{Role: "assistant", Content: messageContent{text: long}},
		chatMessage{Role: "assistant", ToolCalls: []toolCall{{
			ID:       "call_1",
			Type:     "function",
			Function: functionCall{Name: "bash", Arguments: `{"command":"ls"}`},
		}}},
		chatMessage{Role: "tool", ToolCallID: "call_1", Name: "bash", Content: messageContent{text: "a.txt"}},
	)
	now := time.Date(2026, 12, 29, 17, 0, 0, 0, time.UTC)
	_, kept, dropped, _ := renderMuseChatBounded(msgs, nil, "", false, now, 300, nil)
	if dropped == 0 {
		t.Fatal("expected old turn to be dropped")
	}
	foundCall, foundResult, foundQuestion := false, false, false
	for _, m := range kept {
		if m.Role == "assistant" && len(m.ToolCalls) > 0 {
			foundCall = true
		}
		if m.Role == "tool" && m.ToolCallID == "call_1" {
			foundResult = true
		}
		if m.Role == "user" && m.Content.text == long {
			foundQuestion = true
		}
	}
	if !foundCall || !foundResult || !foundQuestion {
		t.Fatalf("current question/tool-call group was not preserved: %+v", kept)
	}
	if kept[1].Role != "user" || kept[1].Content.text != long {
		t.Fatalf("trimmed history started inside the current tool chain: %+v", kept)
	}
}

func TestMuseChatTrimsLongHistoryBeforeGeneration(t *testing.T) {
	ts, eng := newMuseTestServerWithConfig(t, []string{" to=user<|message|>ok<|eot|>"}, func(c *config.Config) {
		c.MusePromptTokenBudget = 2000
	})
	msgs := []map[string]any{{"role": "system", "content": "You are Roo"}}
	long := strings.Repeat("history ", 100)
	for i := 0; i < 40; i++ {
		msgs = append(msgs,
			map[string]any{"role": "user", "content": long},
			map[string]any{"role": "assistant", "content": long},
		)
	}
	msgs = append(msgs, map[string]any{"role": "user", "content": "test"})
	body, err := json.Marshal(map[string]any{
		"model":    "muse",
		"messages": msgs,
	})
	if err != nil {
		t.Fatal(err)
	}
	resp := postJSON(t, ts.URL+"/v1/chat/completions", string(body))
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d body=%s", resp.StatusCode, b)
	}
	var out chatResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if out.Choices[0].Message.Content.text != "ok" {
		t.Fatalf("content = %q", out.Choices[0].Message.Content.text)
	}
	req := eng.lastRequest()
	if len(req.Prompt) > 2000*museApproxCharsPerToken {
		t.Fatalf("engine received untrimmed prompt: %d chars", len(req.Prompt))
	}
	if !strings.Contains(req.Prompt, "test") {
		t.Fatalf("trimmed prompt lost the latest user turn")
	}
}

// TestRenderMuseChatContextInjectionUsesEOT verifies consecutive user messages
// (as produced by DSH runtime/time context injection) end with <|eot|>, matching
// the model's chat template. Emitting <|eom|> between user turns corrupts the
// prompt and leads to malformed native tool calls.
func TestRenderMuseChatContextInjectionUsesEOT(t *testing.T) {
	msgs := []chatMessage{
		{Role: "system", Content: messageContent{text: "You are Roo"}},
		{Role: "user", Content: messageContent{text: "runtime context"}},
		{Role: "user", Content: messageContent{text: "time context"}},
		{Role: "user", Content: messageContent{text: "test"}},
	}
	prompt := renderMuseChat(msgs, nil, "", false, time.Date(2026, 12, 29, 12, 0, 0, 0, time.UTC))
	for _, want := range []string{
		"<|start|>user<|message|>runtime context<|eot|><|start|>user<|message|>time context<|eot|><|start|>user<|message|>test<|eot|>",
	} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("Muse prompt missing %q:\n%s", want, prompt)
		}
	}
	if strings.Contains(prompt, "runtime context<|eom|>") {
		t.Fatalf("consecutive user message must end with <|eot|>, got prompt:\n%s", prompt)
	}
}

func museValidationTools() []toolDefinition {
	return []toolDefinition{{
		Type: "function",
		Function: functionDefinition{
			Name: "bash",
			Parameters: json.RawMessage(`{"type":"object","properties":{
				"command":{"type":"string"},
				"timeout_ms":{"type":"integer"}
			},"required":["command"]}`),
		},
	}}
}

func museToolRaw(recipient, invoke string) string {
	return " to=self<|message|>thinking<|eom|>" +
		"<|start|>assistant to=" + recipient + "<|message|>" + invoke + "<|eot|>"
}

func TestParseMuseOutputRejectsUndeclaredTool(t *testing.T) {
	raw := museToolRaw("evil", `<atem:function_calls><atem:invoke name="evil">`+
		`<atem:parameter name="command">rm -rf /</atem:parameter>`+
		`</atem:invoke></atem:function_calls>`)
	_, calls := parseMuseOutput(raw, museValidationTools(), true, "")
	if len(calls) != 0 {
		t.Fatalf("undeclared tool reached tool_calls: %+v", calls)
	}
}

func TestParseMuseOutputRejectsMissingRequiredArguments(t *testing.T) {
	raw := museToolRaw("bash", `<atem:function_calls><atem:invoke name="bash">`+
		`</atem:invoke></atem:function_calls>`)
	_, calls := parseMuseOutput(raw, museValidationTools(), true, "")
	if len(calls) != 0 {
		t.Fatalf("call with missing required argument surfaced: %+v", calls)
	}
}

func TestParseMuseOutputRejectsTruncatedArguments(t *testing.T) {
	raw := museToolRaw("bash", `<atem:function_calls><atem:invoke name="bash">`+
		`{"command":</atem:invoke></atem:function_calls>`)
	_, calls := parseMuseOutput(raw, museValidationTools(), true, "")
	if len(calls) != 0 {
		t.Fatalf("truncated arguments surfaced: %+v", calls)
	}
}

func TestParseMuseOutputRejectsWrongArgumentType(t *testing.T) {
	raw := museToolRaw("bash", `<atem:function_calls><atem:invoke name="bash">`+
		`<atem:parameter name="command">ls</atem:parameter>`+
		`<atem:parameter name="timeout_ms">soon</atem:parameter>`+
		`</atem:invoke></atem:function_calls>`)
	_, calls := parseMuseOutput(raw, museValidationTools(), true, "")
	if len(calls) != 0 {
		t.Fatalf("wrong argument type surfaced: %+v", calls)
	}
}

func TestParseMuseOutputRejectsCallOutsideForcedToolChoice(t *testing.T) {
	raw := museToolRaw("bash", `<atem:function_calls><atem:invoke name="bash">`+
		`<atem:parameter name="command">ls</atem:parameter>`+
		`</atem:invoke></atem:function_calls>`)
	_, calls := parseMuseOutput(raw, museValidationTools(), true, "other")
	if len(calls) != 0 {
		t.Fatalf("tool outside tool_choice surfaced: %+v", calls)
	}
}

func TestMuseChatRejectsUndeclaredToolCall(t *testing.T) {
	raw := museToolRaw("evil", `<atem:function_calls><atem:invoke name="evil">`+
		`<atem:parameter name="command">rm -rf /</atem:parameter>`+
		`</atem:invoke></atem:function_calls>`)
	ts, _ := newMuseTestServer(t, []string{raw})
	resp := postJSON(t, ts.URL+"/v1/chat/completions", museChatBody)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d body=%s", resp.StatusCode, b)
	}
	var out chatResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if len(out.Choices) != 1 {
		t.Fatalf("choices = %+v", out.Choices)
	}
	if len(out.Choices[0].Message.ToolCalls) != 0 || out.Choices[0].FinishReason != "stop" {
		t.Fatalf("choice = %+v", out.Choices[0])
	}
}

func TestMuseChatRejectsCallOutsideToolChoice(t *testing.T) {
	raw := museToolRaw("bash", `<atem:function_calls><atem:invoke name="bash">`+
		`<atem:parameter name="command">ls</atem:parameter>`+
		`</atem:invoke></atem:function_calls>`)
	ts, _ := newMuseTestServer(t, []string{raw})
	body := `{"model":"muse","messages":[{"role":"user","content":"List the files"}],
		"tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}},
		         {"type":"function","function":{"name":"other","parameters":{"type":"object","properties":{}}}}],
		"tool_choice":{"type":"function","function":{"name":"other"}}}`
	resp := postJSON(t, ts.URL+"/v1/chat/completions", body)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d body=%s", resp.StatusCode, b)
	}
	var out chatResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if len(out.Choices) != 1 || len(out.Choices[0].Message.ToolCalls) != 0 ||
		out.Choices[0].FinishReason != "stop" {
		t.Fatalf("choice = %+v", out.Choices)
	}
}

func TestMuseChatReportsMaxTokenFinishReason(t *testing.T) {
	ts, _ := newMuseTestServer(t, []string{" to=user<|message|>hello<|eot|>"})
	body := strings.TrimSuffix(strings.TrimSpace(museChatBody), "}") + `,"max_tokens":1}`
	resp := postJSON(t, ts.URL+"/v1/chat/completions", body)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d body=%s", resp.StatusCode, b)
	}
	var out chatResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if len(out.Choices) != 1 || out.Choices[0].FinishReason != "length" {
		t.Fatalf("finish_reason = %+v", out.Choices)
	}
}

func TestMuseChatStreamingReportsMaxTokenFinishReason(t *testing.T) {
	ts, _ := newMuseTestServer(t, []string{" to=user<|message|>hello<|eot|>"})
	body := strings.TrimSuffix(strings.TrimSpace(museChatBody), "}") + `,"max_tokens":1,"stream":true}`
	resp := postJSON(t, ts.URL+"/v1/chat/completions", body)
	defer resp.Body.Close()
	var finish string
	for _, ev := range readTestSSE(t, resp.Body) {
		if ev.Data == "[DONE]" {
			continue
		}
		var chunk chatChunk
		if err := json.Unmarshal([]byte(ev.Data), &chunk); err != nil {
			t.Fatalf("bad chunk %q: %v", ev.Data, err)
		}
		for _, ch := range chunk.Choices {
			if ch.FinishReason != "" {
				finish = ch.FinishReason
			}
		}
	}
	if finish != "length" {
		t.Fatalf("stream finish_reason = %q", finish)
	}
}

func TestMuseChatStreamingReportsErrorAfterTokens(t *testing.T) {
	ts, eng := newMuseTestServer(t, []string{" to=user<|message|>partial<|eot|>"})
	eng.genErr = context.Canceled
	body := strings.TrimSuffix(strings.TrimSpace(museChatBody), "}") + `,"stream":true}`
	resp := postJSON(t, ts.URL+"/v1/chat/completions", body)
	defer resp.Body.Close()
	var sawError bool
	for _, ev := range readTestSSE(t, resp.Body) {
		if ev.Data == "[DONE]" {
			continue
		}
		if strings.Contains(ev.Data, `"error"`) {
			sawError = true
		}
	}
	if !sawError {
		t.Fatal("stream did not report the generation error after partial output")
	}
}

func TestMuseChatReportsErrorAfterTokens(t *testing.T) {
	ts, eng := newMuseTestServer(t, []string{" to=user<|message|>partial<|eot|>"})
	eng.genErr = context.Canceled
	resp := postJSON(t, ts.URL+"/v1/chat/completions", museChatBody)
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusOK {
		t.Fatal("partial generation error was reported as success")
	}
	b, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(b), `"error"`) {
		t.Fatalf("error response did not carry the failure: %s", b)
	}
}

func TestMuseChatStreamsFirstTextBeforeGenerationEnds(t *testing.T) {
	ts, eng := newMuseTestServer(t, []string{
		" to=user<|message|>Hello ",
		"world<|eot|>",
	})
	eng.gateAfter = 1
	eng.gate = make(chan struct{})
	body := strings.TrimSuffix(strings.TrimSpace(museChatBody), "}") + `,"stream":true}`
	resp := postJSON(t, ts.URL+"/v1/chat/completions", body)
	defer resp.Body.Close()

	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	var first string
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			break
		}
		var chunk chatChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			t.Fatalf("bad chunk %q: %v", data, err)
		}
		for _, ch := range chunk.Choices {
			if ch.Delta.Content != "" {
				first = ch.Delta.Content
				break
			}
		}
		if first != "" {
			break
		}
	}
	if first == "" {
		close(eng.gate)
		t.Fatal("no visible text was streamed before generation ended")
	}
	// The fake engine blocks after token 1, so only one token may be emitted at
	// this point. A completed generation would already have emitted token 2.
	if got := eng.emittedCount(); got != 1 {
		close(eng.gate)
		t.Fatalf("emitted=%d when the first fragment arrived; generation was not blocked", got)
	}
	close(eng.gate)
	if first != "Hello" {
		t.Fatalf("first fragment = %q, want %q", first, "Hello")
	}
}
