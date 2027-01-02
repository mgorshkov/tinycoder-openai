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

// Package config loads tinycoder-openai server configuration from a JSON file,
// environment variables and command-line flags (in increasing precedence).
package config

import (
	"encoding/json"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"time"
)

// RegistryModel describes one model exposed by /v1/models. File is the model
// path relative to ModelsDir (or absolute): a GGUF file, an EXL3 checkpoint
// directory, or a Muse-Glimmer packed INT4 directory. The engine auto-detects
// the format.
type RegistryModel struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	File          string `json:"file"`
	Architecture  string `json:"architecture,omitempty"`
	Quantization  string `json:"quantization,omitempty"`
	ContextLength int    `json:"context_length,omitempty"`
	// NThreads overrides the global n_threads for this model's own CPU thread
	// pool (the engine gives every model a private pool). 0 inherits n_threads.
	NThreads    int    `json:"n_threads,omitempty"`
	SizeBytes   int64  `json:"size_bytes,omitempty"`
	Description string `json:"description,omitempty"`
}

// Config is the fully resolved server configuration.
type Config struct {
	Listen    string   `json:"listen"`
	PublicURL string   `json:"public_url"`
	APIKeys   []string `json:"api_keys"`
	// AllowUnauthenticated explicitly permits starting without API keys. It is
	// accepted only with a loopback listen address so a misconfigured server
	// cannot silently expose an unauthenticated API on the network.
	AllowUnauthenticated bool     `json:"allow_unauthenticated"`
	ToolCalling          bool     `json:"tool_calling"`
	AllowedOrigins       []string `json:"allowed_origins"`
	ModelsDir            string   `json:"models_dir"`
	ScanModelsDir        bool     `json:"scan_models_dir"`
	MaxLoadedModels      int      `json:"max_loaded_models"`
	IdleTimeoutSec       int      `json:"idle_timeout_sec"`
	NThreads             int      `json:"n_threads"`
	MaxSeqLen            int      `json:"max_seq_len"`
	DefaultMaxTokens     int      `json:"default_max_tokens"`
	MaxPromptTokens      int      `json:"max_prompt_tokens"`
	// MusePromptTokenBudget bounds the approximate prompt size of a Muse-Glimmer
	// chat request. When a long conversation would exceed it, the gateway drops
	// the oldest turns (system prompt, tools and the latest turn are kept) so
	// prefill finishes inside typical client stream-idle windows. The estimate
	// is approximate (4 characters per token); 0 disables history trimming.
	MusePromptTokenBudget int `json:"muse_prompt_token_budget"`
	RequestTimeoutSec     int `json:"request_timeout_sec"`
	// NoTokenTimeoutSec aborts a generation when neither a token nor an engine
	// prefill-progress event arrives for this many seconds; 0 disables the guard
	// (the default), and request_timeout_sec / hard_timeout_sec remain the
	// wall-clock bounds.
	NoTokenTimeoutSec int `json:"no_token_timeout_sec"`
	// HardTimeoutSec bounds the total wall-clock time of one generation; when
	// exceeded the engine worker is abandoned and the request fails, so the
	// concurrency slot is released. 0 disables.
	HardTimeoutSec int `json:"hard_timeout_sec"`
	MaxConcurrent  int `json:"max_concurrent_requests"`
	// Preload warms the registry at startup instead of on the first request.
	// With several registered models it requires preload_models.
	Preload bool `json:"preload"`
	// PreloadModels lists the model ids to warm at startup (takes precedence
	// over Preload when both are set).
	PreloadModels []string `json:"preload_models"`
	// PreloadTimeoutSec bounds one model's warm-up (0 disables the bound).
	PreloadTimeoutSec int             `json:"preload_timeout_sec"`
	LogLevel          string          `json:"log_level"`
	Models            []RegistryModel `json:"models"`
}

// Default returns a configuration with sensible production defaults and a
// built-in model registry covering the model families supported by
// tinycoder-inference (see its README).
func Default() Config {
	return Config{
		// Bind loopback by default; a public deployment must opt in explicitly
		// with --listen / TINYCODER_LISTEN and configure an API key.
		Listen:    "127.0.0.1:8080",
		PublicURL: "https://api.tinycoder.dev/v1",
		// Tool calling is a text-based protocol injected into the chat prompt;
		// see internal/server/tools.go. On by default.
		ToolCalling: true,
		// No cross-origin browser access by default.
		AllowedOrigins: []string{},
		ModelsDir:      "/data/models",
		// Only models declared in "models" are advertised by /v1/models. Model
		// directory scanning is opt-in (TINYCODER_SCAN_MODELS_DIR / DiscoverModels)
		// for tooling that wants to enumerate on-disk GGUFs; it is never merged
		// into the served registry.
		ScanModelsDir:         false,
		MaxLoadedModels:       1,
		IdleTimeoutSec:        900,
		NThreads:              0,
		MaxSeqLen:             262144,
		DefaultMaxTokens:      2048,
		MaxPromptTokens:       32768,
		MusePromptTokenBudget: 8192,
		RequestTimeoutSec:     600,
		NoTokenTimeoutSec:     0,
		HardTimeoutSec:        660,
		// 0 means "one slot per registered model", resolved in Validate. The
		// engine runs one request at a time, so this bounds how many requests may
		// wait for a model, not how many run; set it explicitly to change the
		// queue depth.
		MaxConcurrent: 0,
		// Warm-up is opt-in. The budget is cooperative and reporting-only: a
		// native load is a blocking C call that cannot be canceled, but readiness
		// still reports the budget expiry as an error instead of staying "loading"
		// forever.
		Preload:           false,
		PreloadTimeoutSec: 300,
		LogLevel:          "info",
		Models:            builtinModels(),
	}
}

func builtinModels() []RegistryModel {
	return []RegistryModel{
		{
			ID:            "qwen3.6-35b-a3b",
			Name:          "Qwen3.6-35B-A3B",
			File:          "qwen/qwen3.6/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
			Architecture:  "qwen35moe",
			Quantization:  "UD-Q4_K_M",
			ContextLength: 262144,
			Description:   "35B-A3B mixture-of-experts coding model (recommended).",
		},
		{
			ID:            "qwen3.8-27b",
			Name:          "Qwen3.8-27B",
			File:          "qwen/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf",
			Architecture:  "qwen35",
			Quantization:  "UD-Q4_K_M",
			ContextLength: 262144,
			Description:   "27B dense hybrid (gated-delta-net + full attention).",
		},
		{
			ID:            "qwen2.5-coder-1.5b",
			Name:          "Qwen2.5-Coder-1.5B",
			File:          "qwen/qwen2.5/qwen2.5-coder-1.5b-instruct-q2_k.gguf",
			Architecture:  "qwen2",
			Quantization:  "Q2_K",
			ContextLength: 262144,
			Description:   "Lightweight fast coding model.",
		},
		{
			ID:            "qwen2.5-coder-1.5b-iq3-xxs",
			Name:          "Qwen2.5-Coder-1.5B IQ3_XXS",
			File:          "qwen/qwen2.5/qwen2.5-coder-1.5b-iq3_xxs-imat.gguf",
			Architecture:  "qwen2",
			Quantization:  "IQ3_XXS",
			ContextLength: 262144,
			Description:   "Higher-quality 1.5B benchmark variant.",
		},
		{
			ID:            "qwen3.5-4b",
			Name:          "Qwen3.5-4B",
			File:          "qwen/qwen3.5/Qwen3.5-4B-Q4_K_M.gguf",
			Architecture:  "qwen35",
			Quantization:  "Q4_K_M",
			ContextLength: 262144,
			Description:   "4B dense model; fast small-model option.",
		},
		{
			ID:            "qwen2.5-coder-7b",
			Name:          "Qwen2.5-Coder-7B",
			File:          "qwen/qwen2.5/qwen2.5-coder-7b-instruct-iq3_xxs-imat.gguf",
			Architecture:  "qwen2",
			Quantization:  "IQ3_XXS",
			ContextLength: 262144,
			Description:   "Recommended balanced 7B coding model.",
		},
		{
			ID:            "qwen2.5-coder-7b-iq2-s",
			Name:          "Qwen2.5-Coder-7B IQ2_S",
			File:          "qwen/qwen2.5/Qwen2.5-Coder-7B-Instruct-IQ2_S.gguf",
			Architecture:  "qwen2",
			Quantization:  "IQ2_S",
			ContextLength: 262144,
			Description:   "Lower-bit 7B benchmark variant.",
		},
		{
			ID:            "gemma4-26b-a4b",
			Name:          "Gemma 4 26B-A4B IT",
			File:          "gemma/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
			Architecture:  "gemma4",
			Quantization:  "QAT-UD-Q4_K_XL",
			ContextLength: 262144,
			Description:   "Instruction-tuned Gemma MoE.",
		},
		{
			ID:            "exlv3",
			Name:          "Qwen3.8-27B EXL3 1.60bpw",
			File:          "qwen/qwen3.8-27b/qwen3.8-27B-exl3-1.60bpw",
			Architecture:  "qwen35",
			Quantization:  "EXL3-1.60bpw",
			ContextLength: 12288,
			Description:   "27B dense hybrid loaded from an EXL3 checkpoint directory; the 1.60 bpw benchmark granted 12,288 tokens on an 11 GB card.",
		},
		{
			ID:            "bonsai-2-27b",
			Name:          "Ternary Bonsai 2 27B",
			File:          "bonsai/Ternary-Bonsai-2-27B-PQ2_0.gguf",
			Architecture:  "bonsai",
			Quantization:  "Q2_0",
			ContextLength: 64256,
			Description:   "27B ternary-weight model (PQ2_0); benchmarked to 64,256 tokens on an 11 GB card.",
		},
		{
			ID:            "bonsai-2-27b-ptq1-0",
			Name:          "Ternary Bonsai 2 27B PTQ1_0",
			File:          "bonsai/Ternary-Bonsai-2-27B-PTQ1_0.gguf",
			Architecture:  "bonsai",
			Quantization:  "PTQ1_0",
			ContextLength: 64256,
			Description:   "Lower-bit 27B ternary-weight benchmark variant.",
		},
		{
			ID:            "ornith-1.5-9b",
			Name:          "Ornith-1.5-9B",
			File:          "ornith/Ornith-1.5-9B-Q4_K_M.gguf",
			Architecture:  "qwen35",
			Quantization:  "Q4_K_M",
			ContextLength: 196352,
			Description:   "9B dense hybrid; benchmarked long-context coding model (196,352 tokens granted on an 11 GB card).",
		},
		{
			ID:            "ornith-1.5-35b-a3b",
			Name:          "Ornith-1.5-35B-A3B",
			File:          "ornith/Ornith-1.5-35B-A3B-Q8_0.gguf",
			Architecture:  "qwen35moe",
			Quantization:  "Q8_0",
			ContextLength: 262144,
			Description:   "35B-A3B mixture-of-experts benchmark model.",
		},
		{
			ID:            "inkling-2-mini",
			Name:          "Inkling-2-Mini",
			File:          "inkling/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf",
			Architecture:  "inkling2",
			Quantization:  "IQ2_XXS",
			ContextLength: 262144,
			Description:   "26.4B-parameter looped mixture-of-experts benchmark model.",
		},
		{
			ID:            "gigachat3.1-10b-a1.8b-q6-k",
			Name:          "GigaChat3.1-10B-A1.8B Q6_K",
			File:          "gigachat/GigaChat3.1-10B-A1.8B-q6_K.gguf",
			Architecture:  "deepseek2",
			Quantization:  "Q6_K",
			ContextLength: 262144,
			Description:   "10B-A1.8B MLA + MoE benchmark model.",
		},
		{
			ID:            "gigachat3.1-10b-a1.8b-q4-k-m",
			Name:          "GigaChat3.1-10B-A1.8B Q4_K_M",
			File:          "gigachat/GigaChat3.1-10B-A1.8B-q4_K_M.gguf",
			Architecture:  "deepseek2",
			Quantization:  "Q4_K_M",
			ContextLength: 262144,
			Description:   "Lower-bit GigaChat 10B-A1.8B benchmark variant.",
		},
		{
			ID:            "nemotron-3.5-bolt-e4b",
			Name:          "NVIDIA Nemotron-3.5-Bolt-E4B",
			File:          "nvidia/nemotron/NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf",
			Architecture:  "gemma4",
			Quantization:  "Q4_K_M",
			ContextLength: 262144,
			Description:   "NVIDIA Nemotron 3.5 Bolt E4B benchmark model.",
		},
		{
			ID:            "qwen4-35b-a3b",
			Name:          "Qwen4-35B-A3B",
			File:          "qwen/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
			Architecture:  "qwen4exp",
			Quantization:  "UD-IQ4_XS",
			ContextLength: 262144,
			Description:   "41-block hybrid MoE benchmark model (two-part split GGUF).",
		},
		{
			ID:           "glm-5.3-flash",
			Name:         "GLM-5.3-Flash",
			File:         "glm/GLM-5.3-Flash-UD-IQ2_XXS.gguf",
			Architecture: "glm5-next",
			Quantization: "UD-IQ2_XXS",
			// The dedicated glm5-next engine currently caps its context at 2048.
			ContextLength: 2048,
			Description:   "320B-A18B CPU-path benchmark model.",
		},
		{
			ID:            "qwen2.5-0.5b",
			Name:          "Qwen2.5-0.5B-Instruct",
			File:          "qwen/qwen2.5/Qwen2.5-0.5B-Instruct-Q2_K.gguf",
			Architecture:  "qwen2",
			Quantization:  "Q2_K",
			ContextLength: 262144,
			Description:   "Smallest fast Qwen2.5 benchmark model.",
		},
		{
			ID:            "muse-glimmer-1.5-30b",
			Name:          "Muse-Glimmer-1.5-30B",
			File:          "muse-glimmer/Muse-Glimmer-1.5-30B-INT4-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
			Architecture:  "muse-glimmer",
			Quantization:  "INT4-Q4_K",
			ContextLength: 262144,
			Description:   "30B dense local/global-attention model with gated attention (official Q4_K GGUF; the 256K window uses the engine's two-card split).",
		},
		{
			ID:            "muse-glimmer-1.5-30b-packed",
			Name:          "Muse-Glimmer-1.5-30B Packed INT4",
			File:          "muse-glimmer/Muse-Glimmer-1.5-30B-INT4",
			Architecture:  "muse-glimmer",
			Quantization:  "fractional_q4",
			ContextLength: 262144,
			Description:   "Same 30B model loaded from Meta's packed INT4 folder (requantized to Q4_K at load; slower than the Q4_K GGUF).",
		},
		{
			ID:            "dory2.0-4b",
			Name:          "NVIDIA-Nemotron-Labs Dory2.0-4B",
			File:          "nvidia/nemotron/Dory2.0-4B-Q4_K_M.gguf",
			Architecture:  "dory2",
			Quantization:  "Q4_K_M",
			ContextLength: 262144,
			Description:   "4B looped hybrid (gated-delta-product / full-attention / relu2-MLP) benchmark model.",
		},
		{
			ID:            "nemotron-cascade-14b-thinking",
			Name:          "NVIDIA Nemotron-Cascade-14B-Thinking",
			File:          "nvidia/nemotron/Nemotron-Cascade-14B-Thinking-Q4_K_M.gguf",
			Architecture:  "qwen3",
			Quantization:  "Q4_K_M",
			ContextLength: 32768,
			Description:   "14B dense Qwen3 thinking model with a 32,768-token context.",
		},
	}
}

// configKeyTags maps each lower-cased Config JSON tag to its canonical
// spelling, so top-level file keys can be matched case-insensitively.
var configKeyTags = func() map[string]string {
	t := reflect.TypeOf(Config{})
	tags := make(map[string]string, t.NumField())
	for i := 0; i < t.NumField(); i++ {
		tag := strings.Split(t.Field(i).Tag.Get("json"), ",")[0]
		if tag == "" || tag == "-" {
			continue
		}
		tags[strings.ToLower(tag)] = tag
	}
	return tags
}()

// configSliceTags is the set of canonical Config JSON tags whose field is a
// slice. Load treats an explicit JSON null differently for these: a null scalar
// keeps the default, while a null list clears the list (nil), matching the
// pre-branch behavior that a config without CORS origins or models relied on.
var configSliceTags = func() map[string]bool {
	t := reflect.TypeOf(Config{})
	tags := make(map[string]bool)
	for i := 0; i < t.NumField(); i++ {
		if t.Field(i).Type.Kind() != reflect.Slice {
			continue
		}
		tag := strings.Split(t.Field(i).Tag.Get("json"), ",")[0]
		if tag == "" || tag == "-" {
			continue
		}
		tags[tag] = true
	}
	return tags
}()

// Load reads a JSON config file and overlays it on the defaults. An empty path
// means "no config file" and returns the defaults; an explicitly named path
// that cannot be read is an error. An explicit JSON
// null keeps the default for a scalar field but clears a list field (api_keys,
// allowed_origins, preload_models, models) to nil, preserving pre-branch
// behavior: null means "no CORS origins" and "no models", not the defaults.
// A "models" key present in the file (in any case) replaces the built-in
// registry exactly, with zero-value fields for anything the file omits; a file
// without a "models" key keeps the built-in list.
func Load(path string) (Config, error) {
	cfg := Default()
	if path == "" {
		return cfg, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return cfg, fmt.Errorf("read config %q: %w", path, err)
	}
	// Decode into an overlay map so absent keys keep defaults.
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return cfg, fmt.Errorf("parse config %q: %w", path, err)
	}
	// Resolve the file's top-level keys against the Config JSON tags so
	// "Models", "MODELS" and "models" behave identically. An explicit null is
	// dropped for scalar fields so it keeps the default (the decoder would
	// otherwise zero non-pointer fields, unlike a no-op overlay); for a slice
	// field the null is kept so the fresh-zero decode nils the list. Unknown
	// keys are left as-is (the decoder ignores them). Keys are processed in
	// sorted order: when the exact canonical spelling is present it wins,
	// otherwise the lexicographically smallest case variant wins, so duplicate
	// variants never race on map iteration order.
	keys := make([]string, 0, len(raw))
	for k := range raw {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	normalized := make(map[string]json.RawMessage, len(raw))
	for _, k := range keys {
		v := raw[k]
		tag, known := configKeyTags[strings.ToLower(k)]
		if known && strings.TrimSpace(string(v)) == "null" && !configSliceTags[tag] {
			continue
		}
		if !known {
			normalized[k] = v
			continue
		}
		if tag == k {
			normalized[tag] = v
			continue
		}
		// A case variant applies only when the canonical spelling is absent and
		// no lexicographically smaller variant already claimed this tag.
		if _, exact := raw[tag]; exact {
			continue
		}
		if _, claimed := normalized[tag]; claimed {
			continue
		}
		normalized[tag] = v
	}
	raw = normalized
	// Re-marshal merged: decode defaults then the file over the top.
	merged, err := json.Marshal(cfg)
	if err != nil {
		return cfg, err
	}
	var base map[string]json.RawMessage
	if err := json.Unmarshal(merged, &base); err != nil {
		return cfg, err
	}
	for k, v := range raw {
		base[k] = v
	}
	final, err := json.Marshal(base)
	if err != nil {
		return cfg, err
	}
	// Decode into a fresh zero Config, never into the default-valued cfg: the
	// JSON decoder reuses an existing slice's backing array and would let
	// fields the file omits keep the built-in model's values at the same index.
	var out Config
	if err := json.Unmarshal(final, &out); err != nil {
		return cfg, fmt.Errorf("apply config %q: %w", path, err)
	}
	return out, nil
}

// ApplyEnv overlays environment variables (TINYCODER_*).
func (c *Config) ApplyEnv() error {
	if v := os.Getenv("TINYCODER_ALLOW_UNAUTHENTICATED"); v != "" {
		b, err := strconv.ParseBool(v)
		if err != nil {
			return fmt.Errorf("TINYCODER_ALLOW_UNAUTHENTICATED: %w", err)
		}
		c.AllowUnauthenticated = b
	}
	if v := os.Getenv("TINYCODER_LISTEN"); v != "" {
		c.Listen = v
	}
	if v := os.Getenv("TINYCODER_PUBLIC_URL"); v != "" {
		c.PublicURL = v
	}
	if v := os.Getenv("TINYCODER_API_KEYS"); v != "" {
		c.APIKeys = splitCSV(v)
	}
	if v := os.Getenv("TINYCODER_MODELS_DIR"); v != "" {
		c.ModelsDir = v
	}
	if v := os.Getenv("TINYCODER_ALLOWED_ORIGINS"); v != "" {
		c.AllowedOrigins = splitCSV(v)
	}
	if v := os.Getenv("TINYCODER_LOG_LEVEL"); v != "" {
		c.LogLevel = v
	}
	if err := envInt("TINYCODER_MAX_LOADED_MODELS", &c.MaxLoadedModels); err != nil {
		return err
	}
	if err := envInt("TINYCODER_IDLE_TIMEOUT_SEC", &c.IdleTimeoutSec); err != nil {
		return err
	}
	if err := envInt("TINYCODER_THREADS", &c.NThreads); err != nil {
		return err
	}
	if err := envInt("TINYCODER_MAX_SEQ_LEN", &c.MaxSeqLen); err != nil {
		return err
	}
	if err := envInt("TINYCODER_DEFAULT_MAX_TOKENS", &c.DefaultMaxTokens); err != nil {
		return err
	}
	if err := envInt("TINYCODER_MAX_PROMPT_TOKENS", &c.MaxPromptTokens); err != nil {
		return err
	}
	if err := envInt("TINYCODER_MUSE_PROMPT_TOKEN_BUDGET", &c.MusePromptTokenBudget); err != nil {
		return err
	}
	if err := envInt("TINYCODER_REQUEST_TIMEOUT_SEC", &c.RequestTimeoutSec); err != nil {
		return err
	}
	if err := envInt("TINYCODER_NO_TOKEN_TIMEOUT_SEC", &c.NoTokenTimeoutSec); err != nil {
		return err
	}
	if err := envInt("TINYCODER_HARD_TIMEOUT_SEC", &c.HardTimeoutSec); err != nil {
		return err
	}
	if err := envInt("TINYCODER_MAX_CONCURRENT", &c.MaxConcurrent); err != nil {
		return err
	}
	if v := os.Getenv("TINYCODER_PRELOAD_MODELS"); v != "" {
		c.PreloadModels = splitCSV(v)
	}
	if err := envInt("TINYCODER_PRELOAD_TIMEOUT_SEC", &c.PreloadTimeoutSec); err != nil {
		return err
	}
	if err := envBool("TINYCODER_PRELOAD", &c.Preload); err != nil {
		return err
	}
	if err := envBool("TINYCODER_SCAN_MODELS_DIR", &c.ScanModelsDir); err != nil {
		return err
	}
	if err := envBool("TINYCODER_TOOL_CALLING", &c.ToolCalling); err != nil {
		return err
	}
	return nil
}

// Validate checks the resolved configuration for consistency.
func (c *Config) Validate() error {
	if c.Listen == "" {
		return fmt.Errorf("listen address must not be empty")
	}
	if c.AllowUnauthenticated {
		if !isLoopbackListen(c.Listen) {
			return fmt.Errorf("allow_unauthenticated requires a loopback listen address, got %q", c.Listen)
		}
	} else if len(c.AuthKeySet()) == 0 {
		return fmt.Errorf("api_keys must contain at least one non-empty key (set api_keys/TINYCODER_API_KEYS, or allow_unauthenticated: true for loopback-only development)")
	}
	if c.MaxLoadedModels < 1 {
		return fmt.Errorf("max_loaded_models must be >= 1")
	}
	if c.MaxConcurrent == 0 {
		// Default: one admission slot per registered model, so a request for one
		// model never waits behind a request for another at the semaphore. The
		// engine still executes one request at a time (see Manager.exec); this is
		// queue depth, not parallelism.
		c.MaxConcurrent = len(c.Models)
		if c.MaxConcurrent < 1 {
			c.MaxConcurrent = 1
		}
	}
	if c.MaxConcurrent < 1 {
		return fmt.Errorf("max_concurrent_requests must be >= 1")
	}
	if c.DefaultMaxTokens < 1 {
		return fmt.Errorf("default_max_tokens must be >= 1")
	}
	seen := map[string]bool{}
	for _, m := range c.Models {
		if m.ID == "" {
			return fmt.Errorf("model entry with empty id")
		}
		if seen[m.ID] {
			return fmt.Errorf("duplicate model id %q", m.ID)
		}
		seen[m.ID] = true
	}
	if c.PreloadTimeoutSec < 0 {
		return fmt.Errorf("preload_timeout_sec must be >= 0")
	}
	if c.MusePromptTokenBudget < 0 {
		return fmt.Errorf("muse_prompt_token_budget must be >= 0")
	}
	for _, id := range c.PreloadModels {
		if !seen[id] {
			return fmt.Errorf("preload_models: unknown model id %q", id)
		}
	}
	if c.Preload && len(c.PreloadModels) == 0 && len(c.Models) != 1 {
		return fmt.Errorf("preload requires a single registered model or preload_models")
	}
	return nil
}

// isLoopbackListen reports whether a TCP listen address is bound to a loopback
// interface (or localhost), i.e. cannot be reached from another host.
func isLoopbackListen(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return false
	}
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// AuthKeySet returns the set of accepted API keys from the api_keys list, with
// blank entries ignored. An empty set means authentication is disabled (the
// server is open).
func (c Config) AuthKeySet() map[string]struct{} {
	set := map[string]struct{}{}
	for _, k := range c.APIKeys {
		if k = strings.TrimSpace(k); k != "" {
			set[k] = struct{}{}
		}
	}
	return set
}

// IdleTimeout returns the configured idle-eviction window.
func (c Config) IdleTimeout() time.Duration {
	return time.Duration(c.IdleTimeoutSec) * time.Second
}

// RequestTimeout returns the per-request generation deadline.
func (c Config) RequestTimeout() time.Duration {
	return time.Duration(c.RequestTimeoutSec) * time.Second
}

// NoTokenTimeout returns the no-token idle guard window (0 disables).
func (c Config) NoTokenTimeout() time.Duration {
	return time.Duration(c.NoTokenTimeoutSec) * time.Second
}

// HardRequestTimeout returns the hard wall-clock bound on one generation call
// (0 disables).
func (c Config) HardRequestTimeout() time.Duration {
	return time.Duration(c.HardTimeoutSec) * time.Second
}

// PreloadIDs resolves the model ids the startup warm-up should load:
// preload_models when non-empty, else the single registered model when preload
// is true, else no targets (the default lazy-load behavior). Duplicate ids are
// collapsed to their first occurrence so a model is warmed (and listed on
// /readyz) at most once.
func (c Config) PreloadIDs() []string {
	if len(c.PreloadModels) > 0 {
		// Always return a copy: callers (notably readiness) must not be able to
		// mutate the resolved configuration.
		ids := make([]string, 0, len(c.PreloadModels))
		seen := make(map[string]struct{}, len(c.PreloadModels))
		for _, id := range c.PreloadModels {
			if _, dup := seen[id]; dup {
				continue
			}
			seen[id] = struct{}{}
			ids = append(ids, id)
		}
		return ids
	}
	if c.Preload && len(c.Models) == 1 {
		return []string{c.Models[0].ID}
	}
	return nil
}

// ApplyModelFlags applies the one-model-per-process command-line flags. --model
// resolves against the process working directory (like a shell path, not
// against ModelsDir) and replaces the whole registry with that single entry;
// --model-id overrides the id derived from the file name and --ctx sets the
// entry's context window (0 inherits max_seq_len, the engine default). --model-id
// and --ctx without --model are errors.
func (c *Config) ApplyModelFlags(model, modelID string, ctx int) error {
	if model == "" {
		if modelID != "" || ctx != 0 {
			return fmt.Errorf("--model-id/--ctx require --model")
		}
		return nil
	}
	if ctx < 0 {
		return fmt.Errorf("--ctx must be >= 0")
	}
	// Resolve "engine default" up front: the manager treats a zero registry
	// context_length as max_seq_len, and /v1/models must advertise the window
	// that is actually used. An explicit --ctx N > 0 is unchanged.
	if ctx == 0 {
		ctx = c.MaxSeqLen
	}
	abs, err := filepath.Abs(model)
	if err != nil {
		return fmt.Errorf("resolve --model %q: %w", model, err)
	}
	base := modelFileStem(filepath.Base(abs))
	if modelID == "" {
		// The stem-derived id is the default; an explicit --model-id may
		// legitimately rescue a path whose stem carries no usable identity
		// (for example ".gguf", whose stem is empty).
		modelID = slugify(base)
	}
	if modelID == "" {
		return fmt.Errorf("--model: cannot derive a model id from %q; pass --model-id", model)
	}
	// Replace the registry rather than mutating one entry: fields the flags do
	// not set (architecture, quantization, n_threads, ...) must stay zero and
	// never be inherited from a config-file model.
	c.Models = []RegistryModel{{
		ID:            modelID,
		Name:          base,
		File:          abs,
		ContextLength: ctx,
	}}
	return nil
}

// modelFileStem returns base with only a case-insensitive ".gguf" extension
// stripped. Any other dotted suffix is part of the model identity: a
// checkpoint directory such as qwen3.8-27B-exl3-1.60bpw (or a plain stem like
// qwen2.5-coder) must keep its full name, because trimming the last dot-suffix
// would silently drop the quantization/bit width and advertise the wrong model.
func modelFileStem(base string) string {
	const ext = ".gguf"
	if len(base) >= len(ext) && strings.EqualFold(base[len(base)-len(ext):], ext) {
		return base[:len(base)-len(ext)]
	}
	return base
}

// ResolveModelPath returns the absolute model path for a registry entry. A file
// field that is already absolute is returned as-is; otherwise it is joined to
// ModelsDir.
func (c Config) ResolveModelPath(m RegistryModel) string {
	if filepath.IsAbs(m.File) {
		return m.File
	}
	return filepath.Join(c.ModelsDir, m.File)
}

// DiscoverModels walks ModelsDir for *.gguf files and returns registry entries
// for any that are not already covered by an existing entry's resolved path.
// IDs are derived from the file name (lower-cased, non-alphanumerics replaced
// with '-'). Discovery is best-effort: unreadable directories yield no results.
func (c Config) DiscoverModels() []RegistryModel {
	if !c.ScanModelsDir || c.ModelsDir == "" {
		return nil
	}
	existing := map[string]bool{}
	for _, m := range c.Models {
		existing[c.ResolveModelPath(m)] = true
	}
	var found []RegistryModel
	_ = filepath.WalkDir(c.ModelsDir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if !strings.EqualFold(filepath.Ext(path), ".gguf") {
			return nil
		}
		if existing[path] {
			return nil
		}
		rel, relErr := filepath.Rel(c.ModelsDir, path)
		if relErr != nil {
			rel = path
		}
		var size int64
		if info, statErr := d.Info(); statErr == nil {
			size = info.Size()
		}
		base := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
		found = append(found, RegistryModel{
			ID:        slugify(base),
			Name:      base,
			File:      rel,
			SizeBytes: size,
		})
		existing[path] = true
		return nil
	})
	return found
}

// slugify converts a model file base name into a URL-safe id.
func slugify(s string) string {
	var b strings.Builder
	prevDash := false
	for _, r := range strings.ToLower(s) {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '.':
			b.WriteRune(r)
			prevDash = false
		default:
			if !prevDash {
				b.WriteByte('-')
				prevDash = true
			}
		}
	}
	return strings.Trim(b.String(), "-")
}

func envInt(key string, dst *int) error {
	v := os.Getenv(key)
	if v == "" {
		return nil
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return fmt.Errorf("%s: %w", key, err)
	}
	*dst = n
	return nil
}

func envBool(key string, dst *bool) error {
	v := os.Getenv(key)
	if v == "" {
		return nil
	}
	b, err := strconv.ParseBool(v)
	if err != nil {
		return fmt.Errorf("%s: %w", key, err)
	}
	*dst = b
	return nil
}

func splitCSV(v string) []string {
	parts := strings.Split(v, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}
