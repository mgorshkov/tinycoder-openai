package server

import (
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
}

func (e *museFixedEngine) Generate(ctx context.Context, req engine.GenerateRequest, onToken engine.TokenFunc) (engine.Usage, error) {
	e.mu.Lock()
	e.req = req
	e.mu.Unlock()

	var usage engine.Usage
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
	}
	usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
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
	cfg := testConfig()
	cfg.Models = []config.RegistryModel{{
		ID:            "muse",
		Name:          "Muse",
		File:          "muse.gguf",
		Architecture:  "muse-glimmer",
		ContextLength: 8192,
	}}
	cfg.MaxConcurrent = 1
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
	content, calls := parseMuseOutput(raw, nil, false)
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
