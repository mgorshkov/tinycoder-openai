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
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/mgorshkov/tinycoder-openai/internal/engine"
)

// sseHeartbeat is the interval between keep-alive comment lines written on an
// otherwise idle SSE stream. The inference engine emits no bytes during model
// load and prompt prefill (which can take minutes for large prompts on the
// shared GPU), so without a periodic heartbeat the client's idle/read timeout
// fires before the first token and the stream appears to hang with no output.
//
// 10s is comfortably below the default read timeouts of common clients
// (Node/undici ~30s, most HTTP clients 60s+) while adding negligible traffic.
// It is a var (not a const) so tests can shorten it.
var sseHeartbeat = 10 * time.Second

// handleModels lists the model registry.
func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error", "")
		return
	}
	if !s.authorize(w, r) {
		return
	}
	resp := modelsResponse{Object: "list"}
	resp.Data = s.modelObjects()
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) modelObjects() []modelObject {
	// The config file is authoritative: advertise exactly the declared models.
	reg := s.cfg.Models
	out := make([]modelObject, 0, len(reg))
	for _, m := range reg {
		out = append(out, modelObject{
			ID:            m.ID,
			Object:        "model",
			Created:       nowUnix(),
			OwnedBy:       "tinycoder",
			Name:          m.Name,
			Architecture:  m.Architecture,
			Quantization:  m.Quantization,
			ContextLength: s.mgr.ContextLength(m.ID),
			SizeBytes:     m.SizeBytes,
			Loaded:        s.mgr.IsLoaded(m.ID),
			Capabilities:  s.capabilities(),
			Description:   m.Description,
		})
	}
	return out
}

// capabilities lists the feature strings advertised for a model.
func (s *Server) capabilities() []string {
	caps := []string{"generate", "chat", "streaming"}
	if s.cfg.ToolCalling {
		caps = append(caps, "tools")
	}
	return caps
}

// modelInRegistry reports whether id is declared in the config registry. This is
// the single source of truth for which model ids the API will serve; discovery
// of GGUFs on disk never widens it.
func (s *Server) modelInRegistry(id string) bool {
	for _, m := range s.cfg.Models {
		if m.ID == id {
			return true
		}
	}
	return false
}

// handleGenerate is the tinycoder-native endpoint. It accepts either a raw
// prompt or a messages array.
func (s *Server) handleGenerate(w http.ResponseWriter, r *http.Request) {
	s.handleCompletion(w, r, false)
}

// handleCompletions is the OpenAI-style text completion endpoint.
func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	s.handleCompletion(w, r, false)
}

// handleChatCompletions is the OpenAI-style chat endpoint.
func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	s.handleCompletion(w, r, true)
}

func (s *Server) handleCompletion(w http.ResponseWriter, r *http.Request, chatRequired bool) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error", "")
		return
	}
	if !s.authorize(w, r) {
		return
	}

	var req generationRequest
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 8<<20))
	// OpenAI-compatible clients send many optional fields we do not model
	// (response_format, frequency_penalty, ...). Unknown fields are ignored
	// rather than rejected so the endpoint stays wire-compatible with clients.
	if err := dec.Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body: "+err.Error(), "invalid_request_error", "")
		return
	}

	isChat := chatRequired || len(req.Chat) > 0

	genReq, modelID, err := s.buildRequest(req, chatRequired, "")
	if err != nil {
		// Every buildRequest failure is a client-side request problem (unknown
		// model id, missing messages/prompt, out-of-range parameter), so it is
		// typed as an invalid request rather than a server error.
		code := ""
		status := http.StatusBadRequest
		if errors.Is(err, ErrModelNotFound) {
			code = "model_not_found"
			status = http.StatusNotFound
		}
		writeError(w, status, err.Error(), "invalid_request_error", code)
		return
	}

	// Tool calling is a chat-only feature. Most models use the gateway's
	// <tool_call> JSON protocol injected into the system message. Muse-Glimmer
	// has its own native channel/tool template, so for it the tools are
	// rendered into the native prompt and parsed back out of its channel
	// output below.
	muse := isChat && s.isMuseModel(modelID)
	parseTools := false
	var museTools []toolDefinition
	var museForced string
	var museRequired bool
	if isChat && s.cfg.ToolCalling {
		mode, forced := normalizeToolChoice(req.ToolChoice, req.Tools)
		if mode != "none" && len(req.Tools) > 0 {
			if muse {
				museTools = req.Tools
				museForced = forced
				museRequired = mode == "required"
			} else {
				toolInstr := buildToolInstructions(req.Tools)
				if toolInstr != "" && forced != "" {
					toolInstr += "\n\nFor this request you MUST call the function \"" + forced + "\"."
				}
				if toolInstr != "" {
					injectSystem(&genReq.Messages, toolInstr)
					parseTools = true
				}
			}
		}
	}
	// One request context bounds request handling, the prompt-window preflight
	// and generation (including streaming). Cancellation is cooperative: a
	// native model load is a blocking C call that does not honor it. Create it
	// before the Muse trim so the trim can use the engine tokenizer.
	ctx, cancel := s.requestContext(r)
	defer cancel()

	if muse {
		// The engine's generic Muse framing has no tool definitions and uses a
		// single assistant->user channel for history. Render the model's real
		// template here and let the engine tokenize the resulting raw prompt.
		// A long harness history is trimmed to the configured prompt budget so
		// prefill completes inside typical client stream-idle windows. Count
		// tokens with the engine's tokenizer rather than UTF-8 byte length.
		now := time.Now()
		tokenCount := func(rendered string) (int, error) {
			n, _, err := s.mgr.PromptTokens(ctx, modelID, engine.GenerateRequest{Prompt: rendered})
			return n, err
		}
		prompt, kept, dropped, originalChars := renderMuseChatBounded(
			req.Chat, museTools, museForced, museRequired, now, s.cfg.MusePromptTokenBudget,
			tokenCount)
		if dropped > 0 {
			s.log.Warn("trimmed Muse chat history to prompt budget",
				"model", modelID,
				"dropped_messages", dropped,
				"kept_messages", len(kept),
				"original_prompt_chars", originalChars,
				"final_prompt_chars", len(prompt),
				"budget_tokens", s.cfg.MusePromptTokenBudget,
				"token_counted", true)
		}
		genReq.Prompt = prompt
		genReq.Messages = nil
	}

	// Reject a prompt that cannot fit the model's window before opening any
	// stream. Ordinary streaming requests are only preflighted when the model
	// is already warm and idle; a cold or busy stream opens immediately, as
	// before. Roo Code condense requests are counted and trimmed instead.
	if err := s.checkContextWindow(ctx, modelID, &genReq, req.Stream); err != nil {
		s.writeGenerateError(w, err)
		return
	}

	includeUsage := req.StreamOptions != nil && req.StreamOptions.IncludeUsage
	if req.Stream {
		if isChat {
			if muse {
				s.streamChatMuse(w, ctx, modelID, genReq, includeUsage, museTools, museForced)
			} else {
				s.streamChat(w, ctx, modelID, genReq, includeUsage, parseTools)
			}
		} else {
			s.streamCompletion(w, ctx, modelID, genReq, includeUsage)
		}
		return
	}

	var b strings.Builder
	usage, err := s.mgr.Generate(ctx, modelID, genReq, func(t engine.Token) bool {
		b.WriteString(t.Text)
		// Stop as soon as the model leaves a completed tool call for a
		// non-tool channel; otherwise it keeps "waiting" for the tool result
		// inside the same assistant turn.
		if muse && strings.Contains(t.Text, "<|message|>") && museShouldStop(b.String()) {
			return false
		}
		return true
	})
	if err != nil {
		s.writeGenerateError(w, err)
		return
	}

	if isChat {
		if muse {
			content, calls := parseMuseOutput(b.String(), museTools, len(museTools) > 0, museForced)
			finish := finishReason(usage, len(calls) > 0)
			writeJSON(w, http.StatusOK, chatResponse{
				ID:      newID("chatcmpl"),
				Object:  "chat.completion",
				Created: nowUnix(),
				Model:   modelID,
				Choices: []chatChoice{{
					Index: 0,
					Message: chatMessage{
						Role:      "assistant",
						Content:   messageContent{text: content},
						ToolCalls: calls,
					},
					FinishReason: finish,
				}},
				Usage: toUsageDTO(usage),
			})
			return
		}
		text := b.String()
		if parseTools {
			if calls := parseToolCalls(text); len(calls) > 0 {
				writeJSON(w, http.StatusOK, chatResponse{
					ID:      newID("chatcmpl"),
					Object:  "chat.completion",
					Created: nowUnix(),
					Model:   modelID,
					Choices: []chatChoice{{
						Index:        0,
						Message:      chatMessage{Role: "assistant", ToolCalls: calls},
						FinishReason: "tool_calls",
					}},
					Usage: toUsageDTO(usage),
				})
				return
			}
			text = stripToolCalls(text)
		}
		writeJSON(w, http.StatusOK, chatResponse{
			ID:      newID("chatcmpl"),
			Object:  "chat.completion",
			Created: nowUnix(),
			Model:   modelID,
			Choices: []chatChoice{{
				Index:        0,
				Message:      chatMessage{Role: "assistant", Content: messageContent{text: text}},
				FinishReason: finishReason(usage, false),
			}},
			Usage: toUsageDTO(usage),
		})
		return
	}
	writeJSON(w, http.StatusOK, completionResponse{
		ID:      newID("cmpl"),
		Object:  "text_completion",
		Created: nowUnix(),
		Model:   modelID,
		Choices: []completionChoice{{
			Index:        0,
			Text:         b.String(),
			FinishReason: finishReason(usage, false),
		}},
		Usage: toUsageDTO(usage),
	})
}

// finishReason maps the engine's terminal reason into the OpenAI finish reason.
// A request that hit max_tokens must not be reported as a natural stop.
func finishReason(usage engine.Usage, hasToolCalls bool) string {
	if hasToolCalls {
		return "tool_calls"
	}
	if usage.StopReason == "length" {
		return "length"
	}
	return "stop"
}

// resolveModelID applies the request's model id (defaulting to the only
// registry model) and enforces the config registry, which is the single source
// of truth for which ids the API will serve.
func (s *Server) resolveModelID(modelID string) (string, error) {
	if modelID == "" && len(s.cfg.Models) == 1 {
		modelID = s.cfg.Models[0].ID
	}
	if modelID == "" {
		return "", errors.New("field 'model' is required")
	}
	// A model id that is not declared in the config file is rejected with 404,
	// even if a matching GGUF exists on disk (models_dir is not the registry).
	if !s.modelInRegistry(modelID) {
		return modelID, fmt.Errorf("%w: %s", ErrModelNotFound, modelID)
	}
	return modelID, nil
}

// newGenerateRequest applies the default sampling parameters and the
// max_prompt_tokens policy shared by every generation endpoint.
func (s *Server) newGenerateRequest(maxTokens *int, temperature, topP, topK *float32) (engine.GenerateRequest, error) {
	out := engine.GenerateRequest{
		MaxTokens:     s.cfg.DefaultMaxTokens,
		Temperature:   0.7,
		TopP:          0.9,
		TopK:          40,
		RepeatPenalty: 1.1,
		RepeatLastN:   64,
	}
	if maxTokens != nil {
		out.MaxTokens = *maxTokens
	}
	if temperature != nil {
		out.Temperature = *temperature
	}
	if topP != nil {
		out.TopP = *topP
	}
	if topK != nil {
		out.TopK = *topK
	}

	// max_prompt_tokens is a server-side ceiling on generation length, not a
	// hard request-validation bound. OpenAI-compatible clients routinely ask for
	// more than a deployment allows (e.g. Roo Code clamps max_tokens to 20% of
	// the model's declared context window, which exceeds this ceiling for any
	// model above ~163k tokens). Clamp rather than reject so a standard request
	// never fails with a 400: the server quietly generates at most
	// max_prompt_tokens. A request that asks for less than one token is still a
	// client error.
	if out.MaxTokens < 1 {
		return out, errors.New("max_tokens must be at least 1")
	}
	if out.MaxTokens > s.cfg.MaxPromptTokens {
		out.MaxTokens = s.cfg.MaxPromptTokens
	}
	if out.Temperature < 0 || out.Temperature > 2 {
		return out, errors.New("temperature must be between 0 and 2")
	}
	if out.TopP < 0 || out.TopP > 1 {
		return out, errors.New("top_p must be between 0 and 1")
	}
	return out, nil
}

// buildRequest validates the request and resolves it to an engine.GenerateRequest.
func (s *Server) buildRequest(req generationRequest, chatRequired bool, toolInstr string) (engine.GenerateRequest, string, error) {
	modelID, err := s.resolveModelID(req.Model)
	if err != nil {
		return engine.GenerateRequest{}, modelID, err
	}

	out, err := s.newGenerateRequest(req.MaxTokens, req.Temperature, req.TopP, req.TopK)
	if err != nil {
		return out, modelID, err
	}
	if req.RepeatPenalty != nil {
		out.RepeatPenalty = *req.RepeatPenalty
	}
	if req.RepeatLastN != nil {
		out.RepeatLastN = *req.RepeatLastN
	}
	if req.Seed != nil {
		out.Seed = *req.Seed
	}

	if len(req.Chat) > 0 {
		for _, m := range req.Chat {
			out.Messages = append(out.Messages, engine.Message{Role: m.Role, Content: chatContentForEngine(m)})
		}
		injectSystem(&out.Messages, toolInstr)
		return out, modelID, nil
	}
	if chatRequired {
		return out, modelID, errors.New("field 'messages' is required")
	}
	if strings.TrimSpace(req.promptText()) == "" {
		return out, modelID, errors.New("field 'prompt' (or 'input') is required")
	}
	out.Prompt = req.promptText()
	return out, modelID, nil
}

// checkContextWindow is the shared prompt-window preflight for every generation
// endpoint.
//
// Non-streaming requests always preflight through the blocking PromptTokens,
// which may load the model: an over-long prompt is an HTTP 400 written before
// anything else.
//
// Streaming requests use the non-blocking TryPromptTokens and skip the check
// when it cannot run (model cold, busy, evicted, or untokenizable). This is what
// keeps a second streaming client from waiting behind the first generation
// before its SSE headers are written. A streaming check that does run is still
// authoritative for a warm, idle model, so a warm over-long prompt gets a clean
// 400 before any SSE header. A skipped check leaves an over-long prompt to the
// engine-refusal fallback, which surfaces as an SSE error event carrying code
// "context_length_exceeded" instead of an empty success.
//
// The preflight is best-effort: a failure to determine the prompt size
// (tokenizer unavailable, model load error) returns nil, leaving generation to
// surface the error as it did before.
//
// Roo Code's context-condensing call is the one exception to the over-window
// rejection: its client-side context window can be larger than the served
// model's, so the gateway trims the oldest history from that specific request
// until it fits. An ordinary request still gets the 400.
func (s *Server) checkContextWindow(ctx context.Context, modelID string, genReq *engine.GenerateRequest, streaming bool) error {
	condense := isRooCondenseRequest(genReq.Messages)
	var (
		tokens, window int
		ok             bool
	)
	if streaming && !condense {
		tokens, window, ok = s.mgr.TryPromptTokens(modelID, *genReq)
		if !ok {
			return nil
		}
	} else {
		// A condense request must be counted even when cold/busy so its
		// history can be trimmed before the engine sees it. PromptTokens only
		// loads the model; generation will do that anyway.
		var err error
		tokens, window, err = s.mgr.PromptTokens(ctx, modelID, *genReq)
		if err != nil {
			return nil
		}
	}
	if window > 0 && tokens > window {
		if condense {
			trimmed, newTokens, dropped, fits := s.fitRooCondenseToWindow(ctx, modelID, *genReq, tokens)
			if fits {
				*genReq = trimmed
				s.log.Warn("Roo Code condense request truncated to fit context window",
					"model", modelID, "original_tokens", tokens, "prompt_tokens", newTokens,
					"window", window, "messages_dropped", dropped)
				return nil
			}
		}
		return fmt.Errorf("%w: prompt is too long: %d tokens > %d maximum", engine.ErrContextLength, tokens, window)
	}
	return nil
}

// writeGenerateError maps a generation failure to a non-200 HTTP response.
//
// Every branch below writes a status >= 400: cancellation, deadline expiry and
// the no-token guard must never surface as a 200 (a truncation or a hang must
// be observable by the client).
func (s *Server) writeGenerateError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, ErrModelNotFound):
		writeError(w, http.StatusNotFound, err.Error(), "invalid_request_error", "model_not_found")
	case errors.Is(err, ErrCapacity):
		writeError(w, http.StatusServiceUnavailable, err.Error(), "server_error", "capacity")
	case errors.Is(err, engine.ErrContextLength):
		// The prompt does not fit the model's window (the preflight normally
		// catches this; this also maps an engine-side refusal).
		writeError(w, http.StatusBadRequest, err.Error(), "invalid_request_error", "context_length_exceeded")
	case errors.Is(err, engine.ErrNoToken):
		// The engine produced no token within the guard window: report 504
		// rather than hanging the request indefinitely.
		writeError(w, http.StatusGatewayTimeout, err.Error(), "server_error", "no_token")
	case errors.Is(err, engine.ErrContextCanceled),
		errors.Is(err, context.DeadlineExceeded),
		errors.Is(err, context.Canceled):
		// Client went away or timed out; the response may already be gone, but
		// when it is still writable the client must see a timeout status.
		writeError(w, http.StatusGatewayTimeout, "generation canceled", "server_error", "timeout")
	case errors.Is(err, engine.ErrNotLoaded):
		writeError(w, http.StatusConflict, "model not loaded", "server_error", "not_loaded")
	default:
		s.log.Error("generation failed", "err", err)
		writeError(w, http.StatusInternalServerError, "generation failed: "+err.Error(), "server_error", "")
	}
}

// ---- streaming ----

func (s *Server) streamCompletion(w http.ResponseWriter, ctx context.Context, modelID string, req engine.GenerateRequest, includeUsage bool) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeError(w, http.StatusInternalServerError, "streaming unsupported", "server_error", "")
		return
	}
	setSSEHeaders(w)
	sw := newSSEWriter(w, flusher)
	stopHB := sw.startHeartbeat(sseHeartbeat)
	defer stopHB()

	id := newID("cmpl")
	sw.write(map[string]any{
		"id": id, "object": "text_completion", "created": nowUnix(), "model": modelID,
		"choices": []map[string]any{{"index": 0, "text": "", "finish_reason": nil}},
	})

	usage, genErr := s.runStream(ctx, modelID, req, func(text string) {
		sw.write(completionChunk{
			ID: id, Object: "text_completion", Created: nowUnix(), Model: modelID,
			Choices: []completionChoice{{Index: 0, Text: text, FinishReason: ""}},
		})
	})
	if genErr != nil {
		stopHB()
		sw.writeError(genErr)
		sw.writeDone()
		return
	}
	// Stop keep-alives before the terminal events so no comment can be written
	// after [DONE].
	stopHB()
	sw.write(completionChunk{
		ID: id, Object: "text_completion", Created: nowUnix(), Model: modelID,
		Choices: []completionChoice{{Index: 0, Text: "", FinishReason: "stop"}},
	})
	if includeUsage {
		u := toUsageDTO(usage)
		sw.write(completionChunk{
			ID: id, Object: "text_completion", Created: nowUnix(), Model: modelID,
			Choices: []completionChoice{}, Usage: &u,
		})
	}
	sw.writeDone()
}

func (s *Server) streamChat(w http.ResponseWriter, ctx context.Context, modelID string, req engine.GenerateRequest, includeUsage, parseTools bool) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeError(w, http.StatusInternalServerError, "streaming unsupported", "server_error", "")
		return
	}
	setSSEHeaders(w)
	sw := newSSEWriter(w, flusher)
	stopHB := sw.startHeartbeat(sseHeartbeat)
	defer stopHB()

	id := newID("chatcmpl")
	sw.write(chatChunk{
		ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
		Choices: []chatChoiceDelta{{Index: 0, Delta: delta{Role: "assistant"}}},
	})

	var (
		acc          strings.Builder
		emitted      int
		emittedCalls int
	)
	usage, genErr := s.runStream(ctx, modelID, req, func(text string) {
		acc.WriteString(text)
		if !parseTools {
			sw.write(chatChunk{
				ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
				Choices: []chatChoiceDelta{{Index: 0, Delta: delta{Content: text}}},
			})
			return
		}
		full := acc.String()
		calls, consumed := parseToolCallsAt(full, true)
		if len(calls) > emittedCalls {
			// The accumulated text still contains earlier complete calls. Emit
			// only the new suffix so each call reaches the client exactly once.
			emitToolCallDeltasFrom(sw, id, modelID, calls, emittedCalls)
			emittedCalls = len(calls)
		}
		end := emitted
		if consumed > 0 {
			// Hold back everything from the first call block onward; only the
			// leading prose (if any) is streamed as content.
			marker := strings.Index(full, "<tool_call>")
			if marker < 0 || marker > len(full) {
				marker = consumed
			}
			end = marker
		} else {
			// No complete call yet: emit all but a possible partial-block tail.
			end = safeContentLen(full)
		}
		if end < emitted {
			end = emitted
		}
		if end > emitted {
			sw.write(chatChunk{
				ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
				Choices: []chatChoiceDelta{{Index: 0, Delta: delta{Content: full[emitted:end]}}},
			})
			emitted = end
		}
	})
	if genErr != nil {
		// Surface the failure as an SSE error event instead of a silently
		// truncated stream, then terminate cleanly so the client does not hang.
		stopHB()
		sw.writeError(genErr)
		sw.writeDone()
		return
	}
	// Stop keep-alives before the terminal events so no comment can be written
	// after [DONE].
	stopHB()

	finish := finishReason(usage, false)
	if parseTools {
		if calls, _ := parseToolCallsAt(acc.String(), false); len(calls) > emittedCalls {
			emitToolCallDeltasFrom(sw, id, modelID, calls, emittedCalls)
			emittedCalls = len(calls)
		}
		if emittedCalls > 0 {
			finish = "tool_calls"
		} else {
			// No tool call: flush any remaining prose held back by the parser.
			rest := stripToolCalls(acc.String())
			if len(rest) > emitted {
				sw.write(chatChunk{
					ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
					Choices: []chatChoiceDelta{{Index: 0, Delta: delta{Content: rest[emitted:]}}},
				})
			}
		}
	}
	sw.write(chatChunk{
		ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
		Choices: []chatChoiceDelta{{Index: 0, Delta: delta{}, FinishReason: finish}},
	})
	if includeUsage {
		u := toUsageDTO(usage)
		sw.write(chatChunk{
			ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
			Choices: []chatChoiceDelta{}, Usage: &u,
		})
	}
	sw.writeDone()
}

// streamChatMuse serves a Muse-Glimmer chat stream. The native channel protocol
// is still parsed as a whole for tool calls, but confirmed user-visible text is
// emitted as it arrives; self/reasoning and tool channels, partial control
// markers, and arguments are held until they are complete.
func (s *Server) streamChatMuse(w http.ResponseWriter, ctx context.Context, modelID string, req engine.GenerateRequest, includeUsage bool, tools []toolDefinition, forced string) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeError(w, http.StatusInternalServerError, "streaming unsupported", "server_error", "")
		return
	}
	setSSEHeaders(w)
	sw := newSSEWriter(w, flusher)
	stopHB := sw.startHeartbeat(sseHeartbeat)
	defer stopHB()

	id := newID("chatcmpl")
	sw.write(chatChunk{
		ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
		Choices: []chatChoiceDelta{{Index: 0, Delta: delta{Role: "assistant"}}},
	})

	var (
		acc     strings.Builder
		emitted string
	)
	usage, genErr := s.mgr.Generate(ctx, modelID, req, func(t engine.Token) bool {
		acc.WriteString(t.Text)
		confirmed := museConfirmedContent(acc.String())
		if strings.HasPrefix(confirmed, emitted) && len(confirmed) > len(emitted) {
			sw.write(chatChunk{
				ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
				Choices: []chatChoiceDelta{{Index: 0, Delta: delta{Content: confirmed[len(emitted):]}}},
			})
			emitted = confirmed
		}
		if strings.Contains(t.Text, "<|message|>") && museShouldStop(acc.String()) {
			return false
		}
		return true
	})
	if genErr != nil {
		s.log.Warn("stream generation ended", "model", modelID, "err", genErr)
		stopHB()
		sw.writeError(genErr)
		sw.writeDone()
		return
	}
	stopHB()

	content, calls := parseMuseOutput(acc.String(), tools, len(tools) > 0, forced)
	// The final parse is authoritative. Anything not already streamed (an
	// unparseable tool body surfaced as content, or a last fragment) is flushed
	// here; a confirmed prefix is not sent twice.
	rest := content
	if strings.HasPrefix(content, emitted) {
		rest = content[len(emitted):]
	}
	if rest != "" {
		sw.write(chatChunk{
			ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
			Choices: []chatChoiceDelta{{Index: 0, Delta: delta{Content: rest}}},
		})
	}
	if len(calls) > 0 {
		emitToolCallDeltas(sw, id, modelID, calls)
	}
	finish := finishReason(usage, len(calls) > 0)
	sw.write(chatChunk{
		ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
		Choices: []chatChoiceDelta{{Index: 0, Delta: delta{}, FinishReason: finish}},
	})
	if includeUsage {
		u := toUsageDTO(usage)
		sw.write(chatChunk{
			ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
			Choices: []chatChoiceDelta{}, Usage: &u,
		})
	}
	sw.writeDone()
}

// emitToolCallDeltas streams tool calls as delta fragments (one chunk per call,
// carrying id, name and the full argument string).
func emitToolCallDeltas(sw *sseWriter, id, modelID string, calls []toolCall) {
	emitToolCallDeltasFrom(sw, id, modelID, calls, 0)
}

// emitToolCallDeltasFrom streams calls[start:] with stable OpenAI indexes. The
// streaming parser keeps returning the whole accumulated call list, so start is
// the number of calls already sent to the client.
func emitToolCallDeltasFrom(sw *sseWriter, id, modelID string, calls []toolCall, start int) {
	if start < 0 {
		start = 0
	}
	for i, c := range calls[start:] {
		index := start + i
		sw.write(chatChunk{
			ID: id, Object: "chat.completion.chunk", Created: nowUnix(), Model: modelID,
			Choices: []chatChoiceDelta{{Index: 0, Delta: delta{ToolCalls: []toolCallDelta{{
				Index:    index,
				ID:       c.ID,
				Type:     "function",
				Function: functionCall{Name: c.Function.Name, Arguments: c.Function.Arguments},
			}}}}},
		})
	}
}

// safeContentLen returns the length of the leading prose that is safe to stream
// before any tool-call protocol appears: everything up to a "<tool_call>" marker
// or a trailing partial marker.
func safeContentLen(full string) int {
	idx := strings.Index(full, "<tool_call>")
	if idx < 0 {
		idx = len(full)
	}
	// Hold back a partial "<tool_call>" that may be split across tokens.
	const marker = "<tool_call>"
	maxHold := len(marker) - 1
	if maxHold > idx {
		maxHold = idx
	}
	for hold := maxHold; hold > 0; hold-- {
		if strings.HasSuffix(full[:idx], marker[:hold]) {
			return idx - hold
		}
	}
	return idx
}

// runStream executes generation, forwarding each token through emit and
// returning aggregate usage plus any terminal error. It runs on the caller's
// single request context: if the client disconnects or the request deadline
// expires, that context is canceled and generation stops; the error is logged
// and returned so the caller can terminate the SSE stream instead of hanging.
func (s *Server) runStream(ctx context.Context, modelID string, req engine.GenerateRequest, emit func(string)) (engine.Usage, error) {
	usage, err := s.mgr.Generate(ctx, modelID, req, func(t engine.Token) bool {
		emit(t.Text)
		return true
	})
	if err != nil {
		s.log.Warn("stream generation ended", "model", modelID, "err", err)
	}
	return usage, err
}

func setSSEHeaders(w http.ResponseWriter) {
	h := w.Header()
	h.Set("Content-Type", "text/event-stream; charset=utf-8")
	h.Set("Cache-Control", "no-cache, no-transform")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
}

// sseWriter serializes writes to a Server-Sent Events stream. It guards against
// concurrent writes so the periodic heartbeat (sent from a separate goroutine
// while the engine is loading or prefilling, producing no tokens yet) can never
// interleave with or race a token write on the same ResponseWriter.
type sseWriter struct {
	w       http.ResponseWriter
	flusher http.Flusher
	mu      sync.Mutex
}

func newSSEWriter(w http.ResponseWriter, flusher http.Flusher) *sseWriter {
	return &sseWriter{w: w, flusher: flusher}
}

// write emits one SSE data event.
func (s *sseWriter) write(v any) {
	data, err := json.Marshal(v)
	if err != nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	fmt.Fprintf(s.w, "data: %s\n\n", data)
	s.flusher.Flush()
}

// comment emits an SSE comment line (": ..."), which every compliant client
// ignores. It keeps the connection alive during long idle periods.
func (s *sseWriter) comment(text string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	fmt.Fprintf(s.w, ": %s\n\n", text)
	s.flusher.Flush()
}

// writeEvent emits one SSE event with an explicit event name, used by the
// Responses and Messages APIs whose streams are typed (and, unlike Chat
// Completions, carry no [DONE] sentinel).
func (s *sseWriter) writeEvent(event string, v any) {
	data, err := json.Marshal(v)
	if err != nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	fmt.Fprintf(s.w, "event: %s\ndata: %s\n\n", event, data)
	s.flusher.Flush()
}

// writeDone emits the terminating [DONE] sentinel.
func (s *sseWriter) writeDone() {
	s.mu.Lock()
	defer s.mu.Unlock()
	fmt.Fprint(s.w, "data: [DONE]\n\n")
	s.flusher.Flush()
}

// writeError reports a generation failure to the client before the stream ends.
// The payload is an OpenAI-style error object; clients that do not understand it
// simply ignore the event, and the subsequent [DONE] terminates the stream.
func (s *sseWriter) writeError(err error) {
	typ := errorTypeFor(err)
	code := ""
	if errors.Is(err, engine.ErrContextLength) {
		code = "context_length_exceeded"
	}
	s.write(errorBody{Error: errorDetail{Message: "generation failed: " + err.Error(), Type: typ, Code: code}})
}

// startHeartbeat launches a goroutine that emits a keep-alive comment every
// interval until the returned stop function is called. It returns a stop
// function that is safe to call more than once.
func (s *sseWriter) startHeartbeat(interval time.Duration) (stop func()) {
	done := make(chan struct{})
	var once sync.Once
	go func() {
		t := time.NewTicker(interval)
		defer t.Stop()
		for {
			select {
			case <-done:
				return
			case <-t.C:
				s.comment("keep-alive")
			}
		}
	}()
	return func() { once.Do(func() { close(done) }) }
}

func toUsageDTO(u engine.Usage) usageDTO {
	return usageDTO{PromptTokens: u.PromptTokens, CompletionTokens: u.CompletionTokens, TotalTokens: u.TotalTokens}
}

// newID returns an id like "chatcmpl-<16 hex chars>" using crypto/rand.
func newID(prefix string) string { return newIDSep(prefix, "-") }

// newIDSep returns an id using the given prefix/separator, e.g. the
// underscore-separated "resp_..." / "msg_..." ids of the Responses and Messages
// APIs.
func newIDSep(prefix, sep string) string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return prefix + sep + "0000000000000000"
	}
	return prefix + sep + hex.EncodeToString(b[:])
}
