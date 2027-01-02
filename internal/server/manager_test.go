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
	"errors"
	"io"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mgorshkov/tinycoder-openai/internal/engine"
)

// newWatchdogManager builds a Manager whose configured no-token timeout is
// disabled; these tests exercise the per-request value only.
func newWatchdogManager(t *testing.T, factory engine.Factory) *Manager {
	t.Helper()
	cfg := testConfig()
	cfg.NoTokenTimeoutSec = 0
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	return NewManager(cfg, factory, log)
}

// progressEngine simulates a long prefill: it keeps reporting engine progress
// through req.OnProgress and never emits a token.
type progressEngine struct {
	*engine.Stub
	interval time.Duration
	duration time.Duration
}

func (e *progressEngine) Generate(ctx context.Context, req engine.GenerateRequest, onToken engine.TokenFunc) (engine.Usage, error) {
	deadline := time.Now().Add(e.duration)
	for {
		if req.OnProgress != nil {
			req.OnProgress()
		}
		select {
		case <-ctx.Done():
			return engine.Usage{}, ctx.Err()
		case <-time.After(e.interval):
		}
		if time.Now().After(deadline) {
			return engine.Usage{}, nil
		}
	}
}

// hungEngine never emits a token and never reports progress. It returns
// engine.ErrContextCanceled as soon as the request context is canceled (the
// native engine's cooperative abort), or after block if block is positive (used
// to prove the guard can be disabled).
type hungEngine struct {
	*engine.Stub
	block time.Duration
}

func (e *hungEngine) Generate(ctx context.Context, req engine.GenerateRequest, onToken engine.TokenFunc) (engine.Usage, error) {
	if e.block > 0 {
		select {
		case <-ctx.Done():
			return engine.Usage{}, engine.ErrContextCanceled
		case <-time.After(e.block):
			return engine.Usage{}, nil
		}
	}
	<-ctx.Done()
	return engine.Usage{}, engine.ErrContextCanceled
}

// tokenEngine emits a fixed token sequence, which the watchdog wrapper must
// forward to the caller unchanged.
type tokenEngine struct {
	*engine.Stub
	tokens []engine.Token
}

func (e *tokenEngine) Generate(ctx context.Context, req engine.GenerateRequest, onToken engine.TokenFunc) (engine.Usage, error) {
	for _, tok := range e.tokens {
		if onToken != nil && !onToken(tok) {
			break
		}
	}
	return engine.Usage{CompletionTokens: len(e.tokens)}, nil
}

// The watchdog wrapper replaces onToken to refresh its clock. It must chain to
// the caller's original callback once per emitted token, not to itself: a
// self-reference makes the first token recurse until the Go stack overflows.
func TestNoTokenWatchdogDeliversTokens(t *testing.T) {
	mgr := newWatchdogManager(t, func(id string) engine.Engine {
		return &tokenEngine{
			Stub: engine.NewStub(id),
			tokens: []engine.Token{
				{ID: 1, Text: "one"},
				{ID: 2, Text: "two"},
			},
		}
	})
	var got []engine.Token
	_, err := mgr.Generate(context.Background(), "alpha", engine.GenerateRequest{
		Prompt:         "hi",
		MaxTokens:      8,
		NoTokenTimeout: time.Second,
	}, func(tok engine.Token) bool {
		got = append(got, tok)
		return true
	})
	if err != nil {
		t.Fatalf("Generate returned %v, want nil", err)
	}
	if len(got) != 2 || got[0].ID != 1 || got[1].ID != 2 {
		t.Fatalf("callback saw %+v, want tokens 1 then 2", got)
	}
}

// A long prefill that emits no token but keeps reporting engine progress must
// not trip the no-token watchdog: progress proves the engine is alive, even
// though the request then runs for five times the inactivity window.
func TestNoTokenWatchdogSurvivesPrefillProgress(t *testing.T) {
	const window = 60 * time.Millisecond
	mgr := newWatchdogManager(t, func(id string) engine.Engine {
		return &progressEngine{
			Stub:     engine.NewStub(id),
			interval: 10 * time.Millisecond,
			duration: 300 * time.Millisecond,
		}
	})

	start := time.Now()
	_, err := mgr.Generate(context.Background(), "alpha", engine.GenerateRequest{
		Prompt:         "hi",
		MaxTokens:      8,
		NoTokenTimeout: window,
	}, nil)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("Generate returned %v after %s; a prefill that reports progress must not be aborted",
			err, elapsed)
	}
	// Prove the request really outlived the inactivity window by a wide margin,
	// so the test cannot pass trivially by finishing early.
	if elapsed <= 3*window {
		t.Fatalf("Generate returned after %s, want well past 3x the %s inactivity window", elapsed, window)
	}
}

// A hung engine that never reports progress must still be aborted with the
// existing no-token error, promptly and with the same message.
func TestNoTokenWatchdogAbortsHungEngine(t *testing.T) {
	mgr := newWatchdogManager(t, func(id string) engine.Engine {
		return &hungEngine{Stub: engine.NewStub(id)}
	})

	type result struct {
		err error
	}
	done := make(chan result, 1)
	start := time.Now()
	go func() {
		_, err := mgr.Generate(context.Background(), "alpha", engine.GenerateRequest{
			Prompt:         "hi",
			MaxTokens:      8,
			NoTokenTimeout: 60 * time.Millisecond,
		}, nil)
		done <- result{err: err}
	}()

	// Own deadline: a watchdog regression fails fast instead of hanging until
	// the Go test timeout.
	var err error
	select {
	case r := <-done:
		err = r.err
	case <-time.After(2 * time.Second):
		t.Fatal("Generate did not return within 2s; the inactivity watchdog failed to abort a hung engine")
	}
	elapsed := time.Since(start)
	if !errors.Is(err, engine.ErrNoToken) {
		t.Fatalf("Generate returned %v, want engine.ErrNoToken", err)
	}
	if elapsed > time.Second {
		t.Fatalf("hung engine aborted after %s, want well under a second", elapsed)
	}
}

// lateErrorEngine outlives the inactivity window (ignoring cancellation) and
// then returns a genuine engine failure.
type lateErrorEngine struct {
	*engine.Stub
	delay time.Duration
}

func (e *lateErrorEngine) Generate(ctx context.Context, req engine.GenerateRequest, onToken engine.TokenFunc) (engine.Usage, error) {
	time.Sleep(e.delay)
	return engine.Usage{}, errors.New("kernel launched a bad grid")
}

// A genuine engine error must win over a simultaneously tripped watchdog; only
// a nil/canceled result is rewritten to ErrNoToken.
func TestNoTokenWatchdogDoesNotMaskEngineError(t *testing.T) {
	mgr := newWatchdogManager(t, func(id string) engine.Engine {
		return &lateErrorEngine{Stub: engine.NewStub(id), delay: 120 * time.Millisecond}
	})

	start := time.Now()
	_, err := mgr.Generate(context.Background(), "alpha", engine.GenerateRequest{
		Prompt:         "hi",
		MaxTokens:      8,
		NoTokenTimeout: 30 * time.Millisecond,
	}, nil)
	if err == nil || !strings.Contains(err.Error(), "bad grid") {
		t.Fatalf("Generate returned %v, want the engine's own error", err)
	}
	if errors.Is(err, engine.ErrNoToken) {
		t.Fatalf("Generate returned %v, want the genuine engine error, not ErrNoToken", err)
	}
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Fatalf("Generate returned after %s, want well under a second", elapsed)
	}
}

// A zero timeout disables the guard entirely: a request that reports no
// progress for longer than any window still completes normally.
func TestNoTokenWatchdogDisabledWhenZero(t *testing.T) {
	mgr := newWatchdogManager(t, func(id string) engine.Engine {
		return &hungEngine{Stub: engine.NewStub(id), block: 150 * time.Millisecond}
	})

	start := time.Now()
	_, err := mgr.Generate(context.Background(), "alpha", engine.GenerateRequest{
		Prompt:         "hi",
		MaxTokens:      8,
		NoTokenTimeout: 0,
	}, nil)
	if err != nil {
		t.Fatalf("Generate returned %v with the guard disabled, want nil", err)
	}
	if elapsed := time.Since(start); elapsed < 150*time.Millisecond {
		t.Fatalf("Generate returned after %s, want the engine's 150ms", elapsed)
	}
}

// loadGate coordinates two model loads so a test can observe whether they run
// concurrently.
type loadGate struct {
	started   chan string
	release   chan struct{}
	releaseMu sync.Once
	active    atomic.Int32
	maxActive atomic.Int32
}

func newLoadGate() *loadGate {
	return &loadGate{started: make(chan string, 2), release: make(chan struct{})}
}

func (g *loadGate) releaseAll() { g.releaseMu.Do(func() { close(g.release) }) }

type gatedLoadEngine struct {
	*engine.Stub
	id   string
	gate *loadGate
}

func (e *gatedLoadEngine) Load(ctx context.Context, opts engine.LoadOptions) error {
	n := e.gate.active.Add(1)
	for {
		max := e.gate.maxActive.Load()
		if n <= max || e.gate.maxActive.CompareAndSwap(max, n) {
			break
		}
	}
	e.gate.started <- e.id
	select {
	case <-e.gate.release:
	case <-ctx.Done():
		e.gate.active.Add(-1)
		return ctx.Err()
	}
	e.gate.active.Add(-1)
	return e.Stub.Load(ctx, opts)
}

// TestManagerCapacityReservesForInFlightLoad verifies max_loaded_models=1
// prevents two different models from starting to load at the same time. The
// check-only ensureCapacity implementation let both Acquire calls pass the
// residency check before either model was marked loaded.
func TestManagerCapacityReservesForInFlightLoad(t *testing.T) {
	gate := newLoadGate()
	cfg := testConfig()
	cfg.MaxLoadedModels = 1
	cfg.IdleTimeoutSec = 3600
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	mgr := NewManager(cfg, func(id string) engine.Engine {
		return &gatedLoadEngine{Stub: engine.NewStub(id), id: id, gate: gate}
	}, log)

	var wg sync.WaitGroup
	errs := make(chan error, 2)
	for _, id := range []string{"alpha", "beta"} {
		wg.Add(1)
		go func(id string) {
			defer wg.Done()
			lease, err := mgr.Acquire(context.Background(), id)
			if lease != nil {
				lease.Release()
			}
			errs <- err
		}(id)
	}
	defer func() {
		gate.releaseAll()
		wg.Wait()
	}()

	select {
	case <-gate.started:
	case <-time.After(2 * time.Second):
		t.Fatal("no model load started")
	}
	// Give the second goroutine time to reach ensureCapacity/Load. With the
	// race, both loads enter Load and stay blocked here.
	time.Sleep(200 * time.Millisecond)
	if got := gate.maxActive.Load(); got > 1 {
		t.Fatalf("concurrent model loads = %d, want at most 1 with max_loaded_models=1", got)
	}
	gate.releaseAll()
	wg.Wait()
	if got := gate.maxActive.Load(); got > 1 {
		t.Fatalf("concurrent model loads = %d, want at most 1", got)
	}
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatalf("Acquire failed: %v", err)
		}
	}
}
