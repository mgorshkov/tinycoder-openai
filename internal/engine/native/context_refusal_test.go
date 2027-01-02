//go:build !tinycoder_stub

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

package native

import "testing"

// TestContextRefusal pins the empty-success fix: a zero-token generation is
// reported as a context-length refusal only when the prompt is known to exceed
// a known window. An unknown prompt size or window must not fabricate a
// refusal, and a partial generation is a normal (truncated) result.
func TestContextRefusal(t *testing.T) {
	tests := []struct {
		name         string
		generated    int
		promptTokens int
		window       int
		want         bool
	}{
		{name: "unknown prompt size", generated: 0, promptTokens: 0, window: 1024, want: false},
		{name: "prompt over window", generated: 0, promptTokens: 1025, window: 1024, want: true},
		{name: "prompt exactly at window", generated: 0, promptTokens: 1024, window: 1024, want: false},
		{name: "partial generation is not a refusal", generated: 5, promptTokens: 5000, window: 1024, want: false},
		{name: "unknown window", generated: 0, promptTokens: 1, window: 0, want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := contextRefusal(tt.generated, tt.promptTokens, tt.window); got != tt.want {
				t.Fatalf("contextRefusal(%d, %d, %d) = %v, want %v",
					tt.generated, tt.promptTokens, tt.window, got, tt.want)
			}
		})
	}
}

// TestPromptExceedsWindow pins the fast-fail decision used before the C++
// forward pass. An unknown prompt size or window must not fabricate a refusal,
// and a prompt exactly at the window is still accepted.
func TestPromptExceedsWindow(t *testing.T) {
	tests := []struct {
		name         string
		promptTokens int
		window       int
		want         bool
	}{
		{name: "unknown prompt size", promptTokens: 0, window: 1024, want: false},
		{name: "prompt over window", promptTokens: 1025, window: 1024, want: true},
		{name: "prompt exactly at window", promptTokens: 1024, window: 1024, want: false},
		{name: "unknown window", promptTokens: 5000, window: 0, want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := promptExceedsWindow(tt.promptTokens, tt.window); got != tt.want {
				t.Fatalf("promptExceedsWindow(%d, %d) = %v, want %v",
					tt.promptTokens, tt.window, got, tt.want)
			}
		})
	}
}
