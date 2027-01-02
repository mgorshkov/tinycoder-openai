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
	"strings"

	"github.com/mgorshkov/tinycoder-openai/internal/engine"
)

// Roo Code's context-condensing call sends the whole conversation to the active
// model with this fixed system prompt (SUMMARY_PROMPT in
// Roo-Code/src/core/condense/index.ts). Roo Code does not read the gateway's
// /v1/models context window, so a long conversation can reach the condense call
// larger than the model window; the gateway recognizes the operation and keeps
// the newest messages that fit instead of rejecting the call.
const (
	rooCondenseSystemOpening = "You are a helpful AI assistant tasked with summarizing conversations."
	rooCondenseSystemMarker  = "This is a summarization-only request."
)

// isRooCondenseRequest reports whether the request is a Roo Code context
// condensation. Only a system message counts as the signature: ordinary user
// content that happens to mention summarization must keep the normal
// over-window rejection.
func isRooCondenseRequest(msgs []engine.Message) bool {
	for _, m := range msgs {
		if m.Role != "system" {
			continue
		}
		if strings.Contains(m.Content, rooCondenseSystemOpening) &&
			strings.Contains(m.Content, rooCondenseSystemMarker) {
			return true
		}
	}
	return false
}

// condenseProtection marks messages a condense truncation must keep: every
// system message (the summarization directive) and the final message (Roo
// Code's condense instruction). The remaining messages are conversation history
// and are dropped oldest-first.
func condenseProtection(msgs []engine.Message) []bool {
	keep := make([]bool, len(msgs))
	for i, m := range msgs {
		if m.Role == "system" {
			keep[i] = true
		}
	}
	if len(keep) > 0 {
		keep[len(keep)-1] = true
	}
	return keep
}

// condenseCandidate returns msgs with the oldest drop unprotected messages
// removed.
func condenseCandidate(msgs []engine.Message, keep []bool, drop int) []engine.Message {
	out := make([]engine.Message, 0, len(msgs))
	dropped := 0
	for i, m := range msgs {
		if !keep[i] && dropped < drop {
			dropped++
			continue
		}
		out = append(out, m)
	}
	return out
}

// fitRooCondenseToWindow removes the oldest unprotected history messages until
// the condense prompt fits the model window. It returns the trimmed request,
// its token count, the number of dropped messages, and whether a fitting
// request was found. The protected messages are never dropped.
func (s *Server) fitRooCondenseToWindow(ctx context.Context, modelID string, req engine.GenerateRequest, originalTokens int) (engine.GenerateRequest, int, int, bool) {
	keep := condenseProtection(req.Messages)
	droppable := 0
	for _, protected := range keep {
		if !protected {
			droppable++
		}
	}
	if droppable == 0 {
		return req, originalTokens, 0, false
	}

	count := func(messages []engine.Message) (int, int, error) {
		candidate := req
		candidate.Messages = messages
		return s.mgr.PromptTokens(ctx, modelID, candidate)
	}

	// Even dropping every history message must fit; otherwise the directive
	// itself is too long and the request stays a context-length error.
	allDropped := condenseCandidate(req.Messages, keep, droppable)
	allTokens, window, err := count(allDropped)
	if err != nil || window <= 0 || allTokens > window {
		return req, originalTokens, 0, false
	}

	// Token count falls monotonically as older messages are dropped, so binary
	// search for the smallest drop count that fits.
	lo, hi := 1, droppable
	bestReq, bestTokens, bestDrop := req, allTokens, droppable
	bestReq.Messages = allDropped
	for lo <= hi {
		mid := (lo + hi) / 2
		candidate := condenseCandidate(req.Messages, keep, mid)
		tokens, candidateWindow, err := count(candidate)
		if err != nil || candidateWindow <= 0 {
			return req, originalTokens, 0, false
		}
		if tokens <= candidateWindow {
			bestReq = req
			bestReq.Messages = candidate
			bestTokens, bestDrop = tokens, mid
			hi = mid - 1
		} else {
			lo = mid + 1
		}
	}
	return bestReq, bestTokens, bestDrop, true
}
