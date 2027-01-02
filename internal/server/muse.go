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
	"regexp"
	"sort"
	"strings"
	"time"
)

// Muse-Glimmer 1.5 does not use the generic <tool_call> JSON protocol. Its
// chat template is a channel/recipient protocol:
//
//	<|start|>assistant to=user<|message|>answer<|eot|>
//	<|start|>assistant to=<tool><|message|><atem:function_calls>...
//
// The model was trained on that template, so for muse-glimmer the gateway
// renders the prompt itself (instead of injecting the generic tool protocol
// into a system message) and parses the native output back into OpenAI
// content/tool_calls. This file owns both sides of that translation.

const museArchitecture = "muse-glimmer"

// museControlReplacer removes the model's framing tokens from user-visible text.
// Unknown <|...|> sequences are left alone: they can legitimately be part of
// source code or a tool argument.
var museControlTokens = []string{
	"<|begin_of_text|>", "<|end_of_text|>", "<|finetune_right_pad|>",
	"<|start|>", "<|message|>", "<|eom|>", "<|eot|>",
	"<|image_start|>", "<|image_end|>", "<|vid_start|>", "<|vid_end|>",
	"<|vid_frame_separator|>",
}

var museControlReplacer = func() *strings.Replacer {
	pairs := make([]string, 0, len(museControlTokens)*2)
	for _, token := range museControlTokens {
		pairs = append(pairs, token, "")
	}
	return strings.NewReplacer(pairs...)
}()

func museStripControl(s string) string {
	return museControlReplacer.Replace(s)
}

// museEscape mirrors the chat template's esc() helper: user-controlled text
// must never be tokenized as chat framing.
func museEscape(s string) string {
	s = strings.ReplaceAll(s, "<|", "< |")
	s = strings.ReplaceAll(s, "<image>", "< image>")
	s = strings.ReplaceAll(s, "<video>", "< video>")
	return s
}

func museEscHeader(s string) string {
	s = museEscape(s)
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	return s
}

func museEscAttr(s string) string {
	s = museEscHeader(s)
	return strings.NewReplacer(
		"&", "&amp;",
		`"`, "&quot;",
		"'", "&#39;",
		"<", "&lt;",
		">", "&gt;",
	).Replace(s)
}

// renderMuseSystemPrompt builds the system/developer part of Muse's template.
func renderMuseSystemPrompt(instructions string, tools []toolDefinition, forced string, required bool, now time.Time) string {
	instructions = museEscape(instructions)
	instructions = strings.NewReplacer(
		"Reasoning effort", "Reasoning strength",
		"Reasoning Effort", "Reasoning Strength",
		"reasoning effort", "reasoning strength",
		"REASONING EFFORT", "REASONING STRENGTH",
	).Replace(instructions)
	instructions = strings.TrimSpace(instructions)

	parts := []string{
		"You are an open source large language model trained by Meta Superintelligence Labs",
		"Knowledge cutoff: 2026-02-28.",
	}
	if !now.IsZero() {
		parts = append(parts, "Current date: "+now.Format("2006-01-02")+".")
	}
	if instructions != "" {
		parts = append(parts, instructions)
	}

	valid := validMuseTools(tools)
	if len(valid) > 0 {
		parts = append(parts, renderMuseToolDefs(valid))
	}
	if !strings.Contains(strings.ToLower(instructions), "reasoning strength:") {
		parts = append(parts, "Reasoning strength: 8.")
	}
	parts = append(parts, renderMuseValidRecipients(valid))
	if forced != "" {
		parts = append(parts, `For this request you MUST call the function "`+museEscHeader(forced)+`".`)
	} else if required && len(valid) > 0 {
		parts = append(parts, "For this request you MUST call at least one function.")
	}
	return strings.Join(parts, "\n\n")
}

// validMuseTools filters out entries that cannot be addressed by name.
func validMuseTools(tools []toolDefinition) []toolDefinition {
	out := make([]toolDefinition, 0, len(tools))
	for _, t := range tools {
		if strings.TrimSpace(t.Function.Name) != "" {
			out = append(out, t)
		}
	}
	return out
}

// renderMuseToolDefs replicates the template's render_tool_defs for the
// function tools the gateway receives.
func renderMuseToolDefs(tools []toolDefinition) string {
	var b strings.Builder
	b.WriteString(`In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:`)
	b.WriteString("\n// Tool metadata")
	b.WriteString("\n{\"name\": \"\", \"description\": \"\"}")
	b.WriteString("\n// Function schemas")
	for _, t := range tools {
		b.WriteString(museFnLine(t))
	}
	b.WriteString(`

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as ` + "`example_function_name_1`" + ` rather than ` + "`example_tool_name_1.example_function_name_1`" + `)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.`)
	return b.String()
}

func museJSONString(s string) string {
	b, _ := json.Marshal(s)
	return museEscape(string(b))
}

func museFnLine(t toolDefinition) string {
	fn := t.Function
	return "\n{\"name\": " + museJSONString(fn.Name) +
		", \"description\": " + museJSONString(fn.Description) +
		", \"parameters\": " + museParametersJSON(fn.Parameters) + "}"
}

// museParametersJSON mirrors the template's fn_line parameter normalization:
// empty parameters become an empty object schema, and a missing
// additionalProperties is added as false.
func museParametersJSON(raw json.RawMessage) string {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return `{"type": "object", "properties": {}, "additionalProperties": false}`
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal([]byte(trimmed), &obj); err == nil {
		if len(obj) == 0 {
			return `{"type": "object", "properties": {}, "additionalProperties": false}`
		}
		if _, ok := obj["additionalProperties"]; !ok && strings.HasSuffix(trimmed, "}") {
			trimmed = strings.TrimSuffix(trimmed, "}") + `, "additionalProperties": false}`
		}
	}
	return museEscape(trimmed)
}

// renderMuseValidRecipients replicates the template's valid-recipient block.
func renderMuseValidRecipients(tools []toolDefinition) string {
	var b strings.Builder
	b.WriteString("Use the appropriate recipient for each message:\n\n")
	b.WriteString("- \"self\": private reasoning and tool planning.\n")
	b.WriteString("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n")
	if len(tools) > 0 {
		b.WriteString("- \"tool\" or \"[tool name]\": the name of the tool to call.\n")
	}
	b.WriteString("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n")
	b.WriteString("\n# Valid recipients: \"self\", \"commentary\"")
	if len(tools) > 0 {
		b.WriteString(", \"[func_name] (e.g., " + museEscHeader(tools[0].Function.Name) + ")\"")
	}
	b.WriteString(", \"user\".")
	return b.String()
}

// renderMuseChat renders a full OpenAI chat request through Muse's native
// template. The first system/developer message supplies the instructions;
// subsequent messages are rendered as channel messages with their tool-call
// history intact.
func renderMuseChat(messages []chatMessage, tools []toolDefinition, forced string, required bool, now time.Time) string {
	instructions := ""
	start := 0
	if len(messages) > 0 && (messages[0].Role == "system" || messages[0].Role == "developer") {
		instructions = messages[0].Content.text
		start = 1
	}
	rest := messages[start:]

	toolNames := make(map[string]string)
	for _, m := range messages {
		for _, tc := range m.ToolCalls {
			if tc.ID != "" && tc.Function.Name != "" {
				toolNames[tc.ID] = tc.Function.Name
			}
		}
	}

	var b strings.Builder
	b.WriteString("<|begin_of_text|><|start|>system<|message|>")
	b.WriteString(renderMuseSystemPrompt(instructions, tools, forced, required, now))
	b.WriteString("<|eot|>")
	for i, m := range rest {
		end := "<|eot|>"
		if i+1 < len(rest) && rest[i+1].Role == m.Role {
			end = "<|eom|>"
		}
		b.WriteString(renderMuseMessage(m, end, toolNames))
	}
	b.WriteString("<|start|>assistant")
	return b.String()
}

func renderMuseMessage(m chatMessage, endToken string, toolNames map[string]string) string {
	var b strings.Builder
	switch m.Role {
	case "assistant":
		reasoning := museEscape(m.reasoningText())
		body := museEscape(m.Content.text)
		if reasoning != "" {
			b.WriteString("<|start|>assistant to=self<|message|>")
			b.WriteString(reasoning)
			b.WriteString("<|eom|>")
		}
		if len(m.ToolCalls) > 0 {
			if body != "" {
				b.WriteString("<|start|>assistant to=commentary<|message|>")
				b.WriteString(body)
				b.WriteString("<|eom|>")
			}
			for i, tc := range m.ToolCalls {
				b.WriteString("<|start|>assistant to=")
				b.WriteString(museEscHeader(tc.Function.Name))
				b.WriteString("<|message|>")
				b.WriteString(renderMuseAtem(tc))
				if i == len(m.ToolCalls)-1 {
					b.WriteString(endToken)
				} else {
					b.WriteString("<|eom|>")
				}
			}
			return b.String()
		}
		if body != "" || reasoning == "" {
			recipient := m.Recipient
			if recipient == "" {
				recipient = "user"
			}
			b.WriteString("<|start|>assistant to=")
			b.WriteString(museEscHeader(recipient))
			b.WriteString("<|message|>")
			b.WriteString(body)
			// Match the Muse template: a user-facing assistant message ends the
			// turn with <|eot|>; self/commentary channels continue with <|eom|>.
			if recipient == "user" {
				b.WriteString("<|eot|>")
			} else {
				b.WriteString("<|eom|>")
			}
		}
	case "tool":
		name := m.Name
		if name == "" {
			name = toolNames[m.ToolCallID]
		}
		if name == "" {
			name = m.ToolCallID
		}
		if name == "" {
			name = "unknown"
		}
		b.WriteString("<|start|>tool ")
		b.WriteString(museEscHeader(name))
		b.WriteString("<|message|><tool_output name=\"")
		b.WriteString(museEscAttr(name))
		b.WriteString("\">\n")
		b.WriteString(museEscape(m.Content.text))
		b.WriteString("\n</tool_output>")
		b.WriteString("<|eot|>")
	case "system", "developer":
		b.WriteString("<|start|>")
		b.WriteString(m.Role)
		b.WriteString("<|message|>")
		b.WriteString(museEscape(m.Content.text))
		b.WriteString("<|eot|>")
	default:
		// The Muse template terminates every user message with <|eot|>, even
		// when consecutive user/context messages appear back-to-back.
		b.WriteString("<|start|>user<|message|>")
		b.WriteString(museEscape(m.Content.text))
		b.WriteString("<|eot|>")
	}
	return b.String()
}

// museArg is one tool argument in the order it appeared in the JSON.
type museArg struct {
	name string
	raw  json.RawMessage
}

func museOrderedArgs(argsJSON string) []museArg {
	argsJSON = strings.TrimSpace(argsJSON)
	if argsJSON == "" || argsJSON == "null" {
		return nil
	}
	dec := json.NewDecoder(strings.NewReader(argsJSON))
	tok, err := dec.Token()
	if err != nil {
		return nil
	}
	if delim, ok := tok.(json.Delim); !ok || delim != '{' {
		return nil
	}
	var out []museArg
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			break
		}
		key, ok := keyTok.(string)
		if !ok {
			break
		}
		var raw json.RawMessage
		if err := dec.Decode(&raw); err != nil {
			break
		}
		out = append(out, museArg{name: key, raw: raw})
	}
	return out
}

// renderMuseAtem renders an OpenAI tool call as an atem function-call block.
func renderMuseAtem(tc toolCall) string {
	var b strings.Builder
	b.WriteString("<atem:function_calls>\n<atem:invoke name=\"")
	b.WriteString(museEscAttr(tc.Function.Name))
	b.WriteString("\">\n")
	for _, a := range museOrderedArgs(string(tc.Function.Arguments)) {
		var v any
		if err := json.Unmarshal(a.raw, &v); err != nil {
			v = string(a.raw)
		}
		b.WriteString("<atem:parameter name=\"")
		b.WriteString(museEscAttr(a.name))
		b.WriteString("\">")
		switch val := v.(type) {
		case string:
			b.WriteString(museEscape(val))
		default:
			raw, _ := json.Marshal(v)
			b.WriteString(museEscape(string(raw)))
		}
		b.WriteString("</atem:parameter>\n")
	}
	b.WriteString("</atem:invoke>\n</atem:function_calls>")
	return b.String()
}

// ---- Native output parsing ----

var (
	museHeaderRe = regexp.MustCompile(`(?s)(?:(?:<\|start\|>\s*)?assistant\s+)?to=([^\s<]+)<\|message\|>`)

	museInvokeRe = regexp.MustCompile(`(?s)<atem:invoke\s+[^>]*?name\s*=\s*"([^"]+)"[^>]*>(.*?)</atem:invoke>`)

	museFunctionRe = regexp.MustCompile(`(?s)<function\s+[^>]*?name\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))[^>]*>(.*?)</function>`)

	museParamRe = regexp.MustCompile(`(?s)<(?:atem:)?parameter\s+name\s*=\s*(?:"([^"]+)"|'([^']+)')[^>]*>(.*?)</(?:atem:)?parameter>`)
)

type museMessage struct {
	recipient string
	body      string
}

func splitMuseMessages(raw string) []museMessage {
	idx := museHeaderRe.FindAllStringSubmatchIndex(raw, -1)
	if len(idx) == 0 {
		return nil
	}
	out := make([]museMessage, 0, len(idx))
	for i, m := range idx {
		start := m[1]
		end := len(raw)
		if i+1 < len(idx) {
			end = idx[i+1][0]
		}
		out = append(out, museMessage{
			recipient: raw[m[2]:m[3]],
			body:      raw[start:end],
		})
	}
	return out
}

func museIsSpecialRecipient(lower string) bool {
	switch lower {
	case "self", "commentary", "user":
		return true
	}
	return false
}

// museShouldStop tells the generation callback whether the model has moved on
// to a non-tool channel after emitting a tool call. Stopping there prevents the
// model from continuing to "wait" for a tool result inside the same turn.
func museShouldStop(raw string) bool {
	msgs := splitMuseMessages(raw)
	sawTool := false
	for _, msg := range msgs {
		lower := strings.ToLower(msg.recipient)
		isTool := !museIsSpecialRecipient(lower)
		if isTool {
			sawTool = true
			continue
		}
		if sawTool {
			return true
		}
	}
	return false
}

// museConfirmedContent returns the user-visible prefix that can be streamed
// from a partial Muse channel stream. It emits only user/commentary text,
// skips the self (reasoning) channel, and stops at the first tool channel. The
// last message is truncated before a channel end/start marker and before any
// partial control token, so a fragment that is still arriving is never shown.
func museConfirmedContent(raw string) string {
	msgs := splitMuseMessages(raw)
	if len(msgs) == 0 {
		return ""
	}
	var parts []string
	for i, msg := range msgs {
		lower := strings.ToLower(msg.recipient)
		if !museIsSpecialRecipient(lower) {
			break // tool channels are held for the final parse
		}
		if lower == "self" {
			continue
		}
		body := msg.body
		if i == len(msgs)-1 {
			body = museConfirmedBody(body)
		}
		if text := strings.TrimSpace(museStripControl(body)); text != "" {
			parts = append(parts, text)
		}
	}
	return strings.TrimSpace(strings.Join(parts, "\n\n"))
}

func museConfirmedBody(body string) string {
	cut := len(body)
	for _, marker := range []string{"<|eot|>", "<|eom|>", "<|start|>"} {
		if i := strings.Index(body, marker); i >= 0 && i < cut {
			cut = i
		}
	}
	return museSafeControlTail(body[:cut])
}

func museSafeControlTail(text string) string {
	i := strings.LastIndex(text, "<|")
	if i < 0 {
		return text
	}
	tail := text[i:]
	for _, token := range museControlTokens {
		if len(tail) < len(token) && strings.HasPrefix(token, tail) {
			return text[:i]
		}
	}
	return text
}

// parseMuseOutput converts the model's channel output into OpenAI content and
// tool calls. allowCalls is false when no tools were offered (or tool_choice
// was "none"), in which case tool-channel text is dropped.
func parseMuseOutput(raw string, tools []toolDefinition, allowCalls bool, forced string) (string, []toolCall) {
	msgs := splitMuseMessages(raw)
	if len(msgs) == 0 {
		content := strings.TrimSpace(museStripControl(raw))
		if allowCalls && strings.Contains(raw, "<tool_call>") {
			if calls := parseToolCalls(content); len(calls) > 0 &&
				museToolCallsAllowed(calls, tools, forced) {
				return stripToolCalls(content), calls
			}
		}
		return content, nil
	}

	schemas := museToolParamTypes(tools)
	var (
		parts   []string
		calls   []toolCall
		sawTool bool
	)
	for _, msg := range msgs {
		lower := strings.ToLower(msg.recipient)
		isTool := !museIsSpecialRecipient(lower)
		if sawTool && !isTool {
			break // the turn ended; ignore anything the model continued with
		}
		if isTool {
			if !allowCalls {
				sawTool = true
				continue
			}
			body := museStripControl(msg.body)
			parsed := parseMuseToolCalls(msg.recipient, body, schemas)
			if len(parsed) > 0 && museToolCallsAllowed(parsed, tools, forced) {
				calls = append(calls, parsed...)
				sawTool = true
				continue
			}
			// An unparseable tool message is still better surfaced as text than
			// silently dropped.
			if text := strings.TrimSpace(body); text != "" {
				parts = append(parts, text)
			}
			continue
		}
		if lower == "self" {
			continue
		}
		if text := strings.TrimSpace(museStripControl(msg.body)); text != "" {
			parts = append(parts, text)
		}
	}
	return strings.TrimSpace(strings.Join(parts, "\n\n")), calls
}

// museToolParamTypes maps tool name -> parameter name -> JSON Schema type.
func museToolParamTypes(tools []toolDefinition) map[string]map[string]string {
	out := make(map[string]map[string]string, len(tools))
	for _, t := range tools {
		name := t.Function.Name
		if name == "" {
			continue
		}
		props := map[string]string{}
		var schema struct {
			Properties map[string]struct {
				Type  any `json:"type"`
				AnyOf []struct {
					Type string `json:"type"`
				} `json:"anyOf"`
			} `json:"properties"`
		}
		if err := json.Unmarshal(t.Function.Parameters, &schema); err == nil {
			for pname, p := range schema.Properties {
				typ := ""
				switch v := p.Type.(type) {
				case string:
					typ = v
				case []any:
					if len(v) > 0 {
						if s, ok := v[0].(string); ok {
							typ = s
						}
					}
				}
				if typ == "" && len(p.AnyOf) > 0 {
					typ = p.AnyOf[0].Type
				}
				if typ != "" {
					props[pname] = strings.ToLower(typ)
				}
			}
		}
		out[name] = props
	}
	return out
}

// parseMuseToolCalls parses the body of one "to=<tool>" channel message. It
// accepts the template's <atem:function_calls>/<atem:invoke> blocks, a bare
// <function name=...> block, and parameter-only output (the checkpoint
// sometimes omits the wrapper).
func parseMuseToolCalls(recipient, body string, schemas map[string]map[string]string) []toolCall {
	body = museStripControl(body)
	type invocation struct {
		name  string
		inner string
	}
	var invocations []invocation
	for _, m := range museInvokeRe.FindAllStringSubmatch(body, -1) {
		invocations = append(invocations, invocation{name: m[1], inner: m[2]})
	}
	if len(invocations) == 0 {
		for _, m := range museFunctionRe.FindAllStringSubmatch(body, -1) {
			name := m[1]
			if name == "" {
				name = m[2]
			}
			if name == "" {
				name = m[3]
			}
			invocations = append(invocations, invocation{name: name, inner: m[4]})
		}
	}
	if len(invocations) == 0 {
		invocations = append(invocations, invocation{name: recipient, inner: body})
	}

	var calls []toolCall
	for _, inv := range invocations {
		name := inv.name
		if name == "" {
			name = recipient
		}
		if _, allowed := schemas[name]; !allowed {
			continue
		}
		args, ok := parseMuseArgs(inv.inner, name, schemas)
		if !ok {
			continue
		}
		calls = append(calls, toolCall{
			ID:       newID("call"),
			Type:     "function",
			Function: functionCall{Name: name, Arguments: argString(args)},
		})
	}
	return calls
}

// museToolCallsAllowed enforces the request's tool list and tool_choice before
// any parsed call reaches the client.  The client decides whether to execute
// the call, so a name the client did not offer (or was not forced to use) must
// never be surfaced as a tool_call.
func museToolCallsAllowed(calls []toolCall, tools []toolDefinition, forced string) bool {
	for _, call := range calls {
		name := call.Function.Name
		if forced != "" && name != forced {
			return false
		}
		var def *toolDefinition
		for i := range tools {
			if strings.TrimSpace(tools[i].Function.Name) == name {
				def = &tools[i]
				break
			}
		}
		if def == nil {
			return false
		}
		if !museArgumentsValid(string(call.Function.Arguments), def.Function.Parameters) {
			return false
		}
	}
	return len(calls) > 0
}

// museArgumentsValid checks that the emitted argument object is complete JSON
// and satisfies the tool schema's required list, declared properties, and
// top-level types.  A truncated object or a missing required parameter must
// not turn into an empty "{}" call.
func museArgumentsValid(argJSON string, parameters json.RawMessage) bool {
	if strings.TrimSpace(argJSON) == "" || !json.Valid([]byte(argJSON)) {
		return false
	}
	var args map[string]json.RawMessage
	if err := json.Unmarshal([]byte(argJSON), &args); err != nil {
		return false
	}
	if len(parameters) == 0 {
		return true
	}
	var schema struct {
		Required             []string                   `json:"required"`
		Properties           map[string]json.RawMessage `json:"properties"`
		AdditionalProperties *bool                      `json:"additionalProperties"`
	}
	if err := json.Unmarshal(parameters, &schema); err != nil {
		return false
	}
	for _, name := range schema.Required {
		if _, ok := args[name]; !ok {
			return false
		}
	}
	for name, value := range args {
		prop, declared := schema.Properties[name]
		if !declared {
			if schema.AdditionalProperties != nil && !*schema.AdditionalProperties {
				return false
			}
			continue
		}
		if !museJSONMatchesSchema(value, prop) {
			return false
		}
	}
	return true
}

func museJSONMatchesSchema(value json.RawMessage, schema json.RawMessage) bool {
	var prop struct {
		Type  any               `json:"type"`
		AnyOf []json.RawMessage `json:"anyOf"`
		OneOf []json.RawMessage `json:"oneOf"`
	}
	if err := json.Unmarshal(schema, &prop); err != nil {
		return false
	}
	if len(prop.AnyOf) > 0 {
		for _, alt := range prop.AnyOf {
			if museJSONMatchesSchema(value, alt) {
				return true
			}
		}
		return false
	}
	if len(prop.OneOf) > 0 {
		for _, alt := range prop.OneOf {
			if museJSONMatchesSchema(value, alt) {
				return true
			}
		}
		return false
	}
	var types []string
	switch t := prop.Type.(type) {
	case string:
		types = []string{strings.ToLower(t)}
	case []any:
		for _, v := range t {
			if s, ok := v.(string); ok {
				types = append(types, strings.ToLower(s))
			}
		}
	}
	if len(types) == 0 {
		return true
	}
	name, integer := museJSONValueType(value)
	for _, want := range types {
		if want == name || (want == "number" && name == "number") ||
			(want == "integer" && integer) || (want == "number" && integer) {
			return true
		}
	}
	return false
}

func museJSONValueType(value json.RawMessage) (string, bool) {
	var v any
	if err := json.Unmarshal(value, &v); err != nil {
		return "", false
	}
	switch x := v.(type) {
	case nil:
		return "null", false
	case string:
		return "string", false
	case bool:
		return "boolean", false
	case []any:
		return "array", false
	case map[string]any:
		return "object", false
	case float64:
		return "number", x == float64(int64(x))
	}
	return "", false
}

func parseMuseArgs(inner, toolName string, schemas map[string]map[string]string) (string, bool) {
	props := schemas[toolName]
	var (
		params []struct {
			name  string
			value string
		}
	)
	for _, m := range museParamRe.FindAllStringSubmatch(inner, -1) {
		name := m[1]
		if name == "" {
			name = m[2]
		}
		params = append(params, struct {
			name  string
			value string
		}{name: name, value: museStripControl(m[3])})
	}

	if len(params) == 0 {
		trimmed := strings.TrimSpace(inner)
		if trimmed == "" {
			return "{}", true
		}
		if raw, _, ok := firstCompleteJSON(trimmed); ok && strings.HasPrefix(raw, "{") {
			return raw, true
		}
		return "", false
	}

	// Some checkpoints emit a single {"arguments": {...}} parameter. Treat that
	// as the argument object itself when the schema has no such property.
	if len(params) == 1 && params[0].name == "arguments" {
		if _, defined := props["arguments"]; !defined {
			trimmed := strings.TrimSpace(params[0].value)
			if strings.HasPrefix(trimmed, "{") && json.Valid([]byte(trimmed)) {
				return trimmed, true
			}
		}
	}

	args := make(map[string]any, len(params))
	for _, p := range params {
		args[p.name] = museConvertParam(p.value, props[p.name])
	}
	if len(args) == 0 {
		return "{}", true
	}
	// Sort keys for deterministic output in tests and logs.
	keys := make([]string, 0, len(args))
	for k := range args {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	ordered := make(map[string]any, len(args))
	for _, k := range keys {
		ordered[k] = args[k]
	}
	raw, err := json.Marshal(ordered)
	if err != nil {
		return "", false
	}
	return string(raw), true
}

func museConvertParam(value, schemaType string) any {
	trimmed := strings.TrimSpace(value)
	switch schemaType {
	case "integer", "number", "boolean", "object", "array", "null":
		var v any
		if err := json.Unmarshal([]byte(trimmed), &v); err == nil {
			return v
		}
		return value
	case "string":
		return value
	}
	// No schema: keep strings as strings; only unwrap obvious JSON containers.
	if strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[") {
		var v any
		if err := json.Unmarshal([]byte(trimmed), &v); err == nil {
			return v
		}
	}
	return value
}

// isMuseModel reports whether the request targets a Muse-Glimmer checkpoint.
// The config architecture is authoritative; the id prefix is a fallback for
// hand-built configs that omit architecture.
func (s *Server) isMuseModel(modelID string) bool {
	if rm, ok := s.mgr.ModelByID(modelID); ok && strings.EqualFold(rm.Architecture, museArchitecture) {
		return true
	}
	return strings.HasPrefix(strings.ToLower(modelID), museArchitecture)
}

// museApproxCharsPerToken is the conservative character/token ratio used by
// the soft prompt budget. The model's real tokenizer averages ~5 chars/token on
// chat/tool JSON; using 4 trims a little more than necessary so the rendered
// prompt stays comfortably inside the requested budget.
const museApproxCharsPerToken = 4

// museIsTrailingContextNotice reports whether a user-role message is one of
// the harness's trailing runtime/time/model-selection notices rather than the
// user's actual prompt. DSH appends these notices after the prompt, so a trimmer
// that only protects the final message can silently discard the request.
func museIsTrailingContextNotice(text string) bool {
	t := strings.TrimSpace(text)
	if t == "" {
		return true
	}
	for _, prefix := range []string{
		"<system-reminder>",
		"Time sampled while preparing ",
		"[model changed:",
		"This is an automatically generated checkpoint condensing",
		"The user changed the approval policy",
		"The following workspace instructions",
		"The available skill catalog changed",
	} {
		if strings.HasPrefix(t, prefix) {
			return true
		}
	}
	return false
}

// museLatestUserPromptStart finds the current real user prompt. It walks past
// runtime/time notices and past the assistant/tool chain of the current turn,
// so a request that ends in tool results still keeps the question that started
// the chain. Older history before that prompt may be dropped.
func museLatestUserPromptStart(messages []chatMessage, firstKept int) (int, bool) {
	for i := len(messages) - 1; i >= firstKept; i-- {
		if messages[i].Role != "user" {
			continue
		}
		if !museIsTrailingContextNotice(messages[i].Content.text) {
			return i, true
		}
	}
	return 0, false
}

// renderMuseChatBounded renders a Muse chat prompt, optionally dropping the
// oldest complete turns until the approximate token budget fits. It always
// keeps the leading system prompt, the tool declarations, and the latest user
// prompt together with the harness runtime notices that follow it, or the
// latest tool call/result group when the request ends in a tool result. The
// returned trimmed slice is the message list that was rendered.
func renderMuseChatBounded(messages []chatMessage, tools []toolDefinition, forced string, required bool, now time.Time, budgetTokens int, tokenCount func(string) (int, error)) (string, []chatMessage, int, int) {
	full := renderMuseChat(messages, tools, forced, required, now)
	originalChars := len(full)
	if budgetTokens <= 0 || len(messages) == 0 {
		return full, messages, 0, originalChars
	}
	budgetChars := budgetTokens * museApproxCharsPerToken
	// Count with the engine's tokenizer when it is available. The character
	// estimate stays as the fallback so the pure renderer and tests can run
	// without a model; Russian and other non-ASCII prompts differ sharply from
	// the 4-bytes-per-token assumption.
	fits := func(rendered string) bool {
		if tokenCount != nil {
			if n, err := tokenCount(rendered); err == nil {
				return n <= budgetTokens
			}
		}
		return len(rendered) <= budgetChars
	}
	if fits(full) {
		return full, messages, 0, originalChars
	}

	firstKept := 0
	if messages[0].Role == "system" || messages[0].Role == "developer" {
		firstKept = 1
	}
	// Never drop into the latest turn. When it ends in tool result(s), keep the
	// assistant tool-call message that introduced them so the template can
	// render a valid tool call/result pair.
	minStart := len(messages) - 1
	if messages[len(messages)-1].Role == "tool" {
		i := len(messages) - 1
		for i > firstKept && messages[i-1].Role == "tool" {
			i--
		}
		if i > firstKept && messages[i-1].Role == "assistant" && len(messages[i-1].ToolCalls) > 0 {
			i--
		}
		minStart = i
	}
	// Never let the budget floor fall after the user's prompt just because the
	// fixed system/tool overhead is already larger than the budget. Keep the
	// prompt and its trailing runtime notices as one indivisible suffix; older
	// turns (and a compaction checkpoint) may still be dropped.
	if start, ok := museLatestUserPromptStart(messages, firstKept); ok {
		minStart = start
	}
	if minStart < firstKept {
		minStart = firstKept
	}

	start := firstKept
	dropped := 0
	for start < minStart {
		start++
		dropped++
		// Dropping an assistant tool-call message orphans any tool result that
		// immediately follows it; drop those too until the next message starts a
		// fresh turn.
		for start < minStart && messages[start].Role == "tool" {
			start++
			dropped++
		}
		candidate := make([]chatMessage, 0, len(messages)-start+firstKept)
		if firstKept == 1 {
			candidate = append(candidate, messages[0])
		}
		candidate = append(candidate, messages[start:]...)
		rendered := renderMuseChat(candidate, tools, forced, required, now)
		if fits(rendered) {
			return rendered, candidate, dropped, originalChars
		}
	}

	candidate := make([]chatMessage, 0, len(messages)-start+firstKept)
	if firstKept == 1 {
		candidate = append(candidate, messages[0])
	}
	candidate = append(candidate, messages[start:]...)
	return renderMuseChat(candidate, tools, forced, required, now), candidate, dropped, originalChars
}
