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

package config

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestDiscoverModels(t *testing.T) {
	dir := t.TempDir()
	// Create a nested GGUF file and a non-GGUF file.
	if err := os.MkdirAll(filepath.Join(dir, "qwen"), 0o755); err != nil {
		t.Fatal(err)
	}
	gguf := filepath.Join(dir, "qwen", "My Model-v2.Q4_K_M.gguf")
	if err := os.WriteFile(gguf, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}

	cfg := Default()
	cfg.ModelsDir = dir
	cfg.ScanModelsDir = true
	// Existing entry points at a DIFFERENT file, so discovery should still find
	// the one real .gguf on disk.
	cfg.Models = []RegistryModel{{ID: "custom", Name: "Custom", File: filepath.Join(dir, "other.gguf")}}

	got := cfg.DiscoverModels()
	if len(got) != 1 {
		t.Fatalf("expected 1 discovered model, got %d: %+v", len(got), got)
	}
	if got[0].ID == "" || got[0].File == "" {
		t.Fatalf("incomplete entry: %+v", got[0])
	}
	if got[0].SizeBytes != 1 {
		t.Fatalf("expected size 1, got %d", got[0].SizeBytes)
	}
}

func TestDiscoverModelsDeduplicates(t *testing.T) {
	dir := t.TempDir()
	gguf := filepath.Join(dir, "m.gguf")
	if err := os.WriteFile(gguf, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := Default()
	cfg.ModelsDir = dir
	cfg.ScanModelsDir = true
	// Existing entry already covers this exact file (absolute path match).
	cfg.Models = []RegistryModel{{ID: "m", File: gguf}}
	if got := cfg.DiscoverModels(); len(got) != 0 {
		t.Fatalf("expected dedup to yield 0, got %+v", got)
	}
}

func TestLoadOverlaysDefaults(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	if err := os.WriteFile(path, []byte(`{"listen":"127.0.0.1:9999","max_loaded_models":3}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Listen != "127.0.0.1:9999" {
		t.Fatalf("listen not overlaid: %q", cfg.Listen)
	}
	if cfg.MaxLoadedModels != 3 {
		t.Fatalf("max_loaded_models not overlaid: %d", cfg.MaxLoadedModels)
	}
	// Unspecified fields keep defaults (including the built-in registry).
	if cfg.DefaultMaxTokens != Default().DefaultMaxTokens {
		t.Fatal("default_max_tokens should retain the default")
	}
	if len(cfg.Models) == 0 {
		t.Fatal("built-in registry should be retained")
	}
}

// TestLoadReplacesModels verifies that a "models" list present in the file
// replaces the built-in registry exactly: fields the file omits must be zero,
// never inherited from the built-in model at the same slice index (report
// defect 5: a one-model config leaked architecture/quantization/description
// from built-in model 0).
func TestLoadReplacesModels(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	body := `{"models":[{"id":"ornith","name":"Ornith","file":"ornith.gguf","context_length":33536}]}`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Models) != 1 {
		t.Fatalf("len(models) = %d, want 1: %+v", len(cfg.Models), cfg.Models)
	}
	m := cfg.Models[0]
	if m.ID != "ornith" {
		t.Fatalf("id = %q, want %q", m.ID, "ornith")
	}
	if m.ContextLength != 33536 {
		t.Fatalf("context_length = %d, want 33536", m.ContextLength)
	}
	if m.Architecture != "" || m.Quantization != "" || m.Description != "" {
		t.Fatalf("file-omitted fields leaked from the built-in registry: architecture=%q quantization=%q description=%q",
			m.Architecture, m.Quantization, m.Description)
	}
	// Every other default must survive the fresh-zero decode.
	def := Default()
	if cfg.Listen != def.Listen {
		t.Fatalf("listen = %q, want default %q", cfg.Listen, def.Listen)
	}
	if cfg.DefaultMaxTokens != def.DefaultMaxTokens {
		t.Fatalf("default_max_tokens = %d, want default %d",
			cfg.DefaultMaxTokens, def.DefaultMaxTokens)
	}
}

// TestLoadNullScalarsKeepDefaults verifies that an explicit JSON null for a
// scalar top-level key keeps that field's default instead of zeroing it, so an
// existing config.json that uses null keeps starting and behaving as before.
func TestLoadNullScalarsKeepDefaults(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	body := `{"listen":null,"tool_calling":null,"max_seq_len":null}`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	def := Default()
	if cfg.Listen != def.Listen {
		t.Fatalf("listen = %q, want default %q", cfg.Listen, def.Listen)
	}
	if cfg.ToolCalling != def.ToolCalling {
		t.Fatalf("tool_calling = %v, want default %v", cfg.ToolCalling, def.ToolCalling)
	}
	if cfg.MaxSeqLen != def.MaxSeqLen {
		t.Fatalf("max_seq_len = %d, want default %d", cfg.MaxSeqLen, def.MaxSeqLen)
	}
}

// TestLoadNullListsClearLists verifies the pre-branch null semantics for list
// fields: an explicit null clears the list to nil instead of restoring the
// default. This matters most for allowed_origins (null previously meant "no
// CORS origins", not the permissive ["*"]) and models (null meant zero models,
// not the built-in registry).
func TestLoadNullListsClearLists(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	body := `{"allowed_origins":null,"models":null,"api_keys":null,"preload_models":null}`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.AllowedOrigins != nil {
		t.Fatalf("allowed_origins = %v, want nil (an explicit null clears the list)", cfg.AllowedOrigins)
	}
	if cfg.Models != nil {
		t.Fatalf("models = %+v, want nil (an explicit null clears the list)", cfg.Models)
	}
	if len(cfg.Models) != 0 {
		t.Fatalf("len(models) = %d, want 0", len(cfg.Models))
	}
	if cfg.APIKeys != nil {
		t.Fatalf("api_keys = %v, want nil", cfg.APIKeys)
	}
	if cfg.PreloadModels != nil {
		t.Fatalf("preload_models = %v, want nil", cfg.PreloadModels)
	}
}

// TestLoadAbsentListsKeepBuiltins verifies the other half of the null rule: a
// config that does not mention the list keys keeps the built-in defaults,
// including the default registry and the deny-all CORS default.
func TestLoadAbsentListsKeepBuiltins(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	if err := os.WriteFile(path, []byte(`{"listen":"127.0.0.1:9999"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	def := Default()
	if len(cfg.Models) != len(def.Models) {
		t.Fatalf("len(models) = %d, want the built-in %d", len(cfg.Models), len(def.Models))
	}
	if len(cfg.AllowedOrigins) != 0 {
		t.Fatalf("allowed_origins = %v, want the default empty list", cfg.AllowedOrigins)
	}
}

// TestLoadDuplicateCaseVariantKeysDeterministic verifies that a file containing
// several case variants of one top-level key resolves deterministically: the
// exact canonical spelling ("models") wins, not whichever key Go's map
// iteration happens to visit last.
func TestLoadDuplicateCaseVariantKeysDeterministic(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	body := `{"models":[{"id":"canonical","name":"Canonical","file":"canonical.gguf"}],` +
		`"Models":[{"id":"variant","name":"Variant","file":"variant.gguf"}]}`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 50; i++ {
		cfg, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}
		if len(cfg.Models) != 1 || cfg.Models[0].ID != "canonical" {
			t.Fatalf("iteration %d: models = %+v, want exactly the canonical \"models\" entry",
				i, cfg.Models)
		}
	}
}

// TestLoadEmptyModelsServesNone verifies an explicit empty list serves no
// models rather than falling back to the built-ins.
func TestLoadEmptyModelsServesNone(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	if err := os.WriteFile(path, []byte(`{"models":[]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Models) != 0 {
		t.Fatalf("len(models) = %d, want 0: %+v", len(cfg.Models), cfg.Models)
	}
}

// TestLoadModelsKeyCaseInsensitive verifies a "Models"/"MODELS" top-level key
// behaves like "models" instead of adding a second key that json.Marshal sorts
// after the built-in one (which silently ignored the file's list).
func TestLoadModelsKeyCaseInsensitive(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	body := `{"Models":[{"id":"solo","name":"Solo","file":"solo.gguf"}]}`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Models) != 1 {
		t.Fatalf("len(models) = %d, want 1: %+v", len(cfg.Models), cfg.Models)
	}
	if cfg.Models[0].ID != "solo" {
		t.Fatalf("id = %q, want %q", cfg.Models[0].ID, "solo")
	}
}

// TestLoadMissingModelsKeepsBuiltin verifies a config file without a "models"
// key still serves the built-in registry.
func TestLoadMissingModelsKeepsBuiltin(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	if err := os.WriteFile(path, []byte(`{"listen":":1234"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if want := len(Default().Models); len(cfg.Models) != want {
		t.Fatalf("len(models) = %d, want %d built-ins", len(cfg.Models), want)
	}
}

func TestAuthKeySet(t *testing.T) {
	cfg := Default()
	cfg.APIKeys = []string{"sk-one", "sk-two", "", "  "}
	set := cfg.AuthKeySet()
	want := []string{"sk-one", "sk-two"}
	if len(set) != len(want) {
		t.Fatalf("set = %v, want keys %v", set, want)
	}
	for _, k := range want {
		if _, ok := set[k]; !ok {
			t.Fatalf("missing key %q in %v", k, set)
		}
	}
	if _, ok := set[""]; ok {
		t.Fatal("blank key must not be accepted")
	}
	cfg.APIKeys = nil
	if got := cfg.AuthKeySet(); len(got) != 0 {
		t.Fatalf("expected empty set, got %v", got)
	}
}

func TestMaxConcurrentDefaultsToModelCount(t *testing.T) {
	cfg := Default()
	cfg.APIKeys = []string{"sk-test"}
	if cfg.MaxConcurrent != 0 {
		t.Fatalf("zero value should mean auto, got %d", cfg.MaxConcurrent)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	if want := len(cfg.Models); cfg.MaxConcurrent != want {
		t.Fatalf("resolved max_concurrent_requests = %d, want %d (one per model)",
			cfg.MaxConcurrent, want)
	}

	// An explicit value survives validation unchanged.
	explicit := Default()
	explicit.APIKeys = []string{"sk-test"}
	explicit.MaxConcurrent = 1
	if err := explicit.Validate(); err != nil {
		t.Fatal(err)
	}
	if explicit.MaxConcurrent != 1 {
		t.Fatalf("explicit max_concurrent_requests = %d, want 1", explicit.MaxConcurrent)
	}
}

func TestValidateRejectsDuplicates(t *testing.T) {
	cfg := Default()
	cfg.APIKeys = []string{"sk-test"}
	cfg.Models = []RegistryModel{{ID: "a", File: "a.gguf"}, {ID: "a", File: "b.gguf"}}
	if err := cfg.Validate(); err == nil {
		t.Fatal("expected duplicate id validation error")
	}
}

func TestSlugify(t *testing.T) {
	cases := map[string]string{
		"My Model-v2.Q4_K_M": "my-model-v2.q4-k-m",
		"Qwen2.5 Coder":      "qwen2.5-coder",
	}
	for in, want := range cases {
		if got := slugify(in); got != want {
			t.Errorf("slugify(%q) = %q, want %q", in, got, want)
		}
	}
}

// TestApplyModelFlagsDerivesID verifies that --model alone yields a one-entry
// registry whose id is slugified from the file base name (without extension)
// and whose name keeps the original base name.
func TestApplyModelFlagsDerivesID(t *testing.T) {
	cfg := Default()
	if err := cfg.ApplyModelFlags("/x/Ternary-Bonsai-2-27B-PQ2_0.gguf", "", 0); err != nil {
		t.Fatal(err)
	}
	if len(cfg.Models) != 1 {
		t.Fatalf("len(models) = %d, want 1: %+v", len(cfg.Models), cfg.Models)
	}
	m := cfg.Models[0]
	if m.ID != "ternary-bonsai-2-27b-pq2-0" {
		t.Fatalf("derived id = %q, want %q", m.ID, "ternary-bonsai-2-27b-pq2-0")
	}
	if m.Name != "Ternary-Bonsai-2-27B-PQ2_0" {
		t.Fatalf("name = %q, want %q", m.Name, "Ternary-Bonsai-2-27B-PQ2_0")
	}
	if m.File != "/x/Ternary-Bonsai-2-27B-PQ2_0.gguf" {
		t.Fatalf("file = %q, want the absolute path unchanged", m.File)
	}
	if m.ContextLength != Default().MaxSeqLen {
		t.Fatalf("context_length = %d, want the inherited max_seq_len %d", m.ContextLength, Default().MaxSeqLen)
	}
}

// TestApplyModelFlagsCtxZeroInheritsMaxSeqLen verifies that --ctx 0 (the
// default) resolves to the configured max_seq_len so the advertised window and
// the manager's effective window agree. An explicit --ctx > 0 is unchanged.
func TestApplyModelFlagsCtxZeroInheritsMaxSeqLen(t *testing.T) {
	cfg := Default()
	cfg.MaxSeqLen = 16384
	if err := cfg.ApplyModelFlags("/x/m.gguf", "", 0); err != nil {
		t.Fatal(err)
	}
	if got := cfg.Models[0].ContextLength; got != 16384 {
		t.Fatalf("context_length = %d, want the configured max_seq_len 16384", got)
	}

	if err := cfg.ApplyModelFlags("/x/m.gguf", "", 2048); err != nil {
		t.Fatal(err)
	}
	if got := cfg.Models[0].ContextLength; got != 2048 {
		t.Fatalf("explicit --ctx 2048 became %d, want 2048", got)
	}
}

// TestApplyModelFlagsExplicitID verifies that --model-id and --ctx are
// forwarded into the single generated registry entry.
func TestApplyModelFlagsExplicitID(t *testing.T) {
	cfg := Default()
	path := "/data/models/gemma/gemma4-coding-Q2_K.gguf"
	if err := cfg.ApplyModelFlags(path, "solo", 4096); err != nil {
		t.Fatal(err)
	}
	if len(cfg.Models) != 1 {
		t.Fatalf("len(models) = %d, want 1: %+v", len(cfg.Models), cfg.Models)
	}
	m := cfg.Models[0]
	if m.ID != "solo" {
		t.Fatalf("id = %q, want %q", m.ID, "solo")
	}
	if m.Name != "gemma4-coding-Q2_K" {
		t.Fatalf("name = %q, want %q", m.Name, "gemma4-coding-Q2_K")
	}
	if m.File != path {
		t.Fatalf("file = %q, want %q", m.File, path)
	}
	if m.ContextLength != 4096 {
		t.Fatalf("context_length = %d, want 4096", m.ContextLength)
	}
}

// TestApplyModelFlagsExplicitIDRescuesEmptyStem verifies that an explicit
// --model-id wins when the file stem yields no id (a bare ".gguf"): only when
// BOTH the stem-derived id and --model-id are empty is that an error. Name may
// legitimately be empty in this case.
func TestApplyModelFlagsExplicitIDRescuesEmptyStem(t *testing.T) {
	cfg := Default()
	if err := cfg.ApplyModelFlags("/data/models/.gguf", "solo", 0); err != nil {
		t.Fatalf("ApplyModelFlags(.gguf, solo) = %v, want nil (explicit id)", err)
	}
	if len(cfg.Models) != 1 {
		t.Fatalf("len(models) = %d, want 1: %+v", len(cfg.Models), cfg.Models)
	}
	m := cfg.Models[0]
	if m.ID != "solo" {
		t.Fatalf("id = %q, want %q", m.ID, "solo")
	}
	if m.Name != "" {
		t.Fatalf("name = %q, want empty (no stem to derive it from)", m.Name)
	}
	if m.File != "/data/models/.gguf" {
		t.Fatalf("file = %q, want the absolute path unchanged", m.File)
	}
	if m.ContextLength != Default().MaxSeqLen {
		t.Fatalf("context_length = %d, want the inherited max_seq_len %d", m.ContextLength, Default().MaxSeqLen)
	}
}

// TestApplyModelFlagsDerivesIDFromStem verifies that only a .gguf extension is
// stripped from the file base name. Dotted names that are not a .gguf file (an
// EXL3 checkpoint directory such as qwen3.8-27B-exl3-1.60bpw, or a plain dotted
// stem) keep their full name: trimming any dot-suffix would silently drop the
// quantization/bit width and advertise the wrong identity. The .gguf suffix is
// matched case-insensitively.
func TestApplyModelFlagsDerivesIDFromStem(t *testing.T) {
	tests := []struct {
		name     string
		path     string
		wantName string
		wantID   string
	}{
		{
			name:     "dotted EXL3 checkpoint directory",
			path:     "/data/models/qwen3.8-27B-exl3-1.60bpw",
			wantName: "qwen3.8-27B-exl3-1.60bpw",
			wantID:   "qwen3.8-27b-exl3-1.60bpw",
		},
		{
			name:     "dotted extensionless stem",
			path:     "/data/models/qwen2.5-coder",
			wantName: "qwen2.5-coder",
			wantID:   "qwen2.5-coder",
		},
		{
			name:     "dotted gguf name",
			path:     "/data/models/qwen3.8-27B-Q4_K_M.gguf",
			wantName: "qwen3.8-27B-Q4_K_M",
			wantID:   "qwen3.8-27b-q4-k-m",
		},
		{
			name:     "uppercase GGUF suffix",
			path:     "/data/models/Model-UPPER.GGUF",
			wantName: "Model-UPPER",
			wantID:   "model-upper",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Default()
			if err := cfg.ApplyModelFlags(tc.path, "", 0); err != nil {
				t.Fatal(err)
			}
			if len(cfg.Models) != 1 {
				t.Fatalf("len(models) = %d, want 1: %+v", len(cfg.Models), cfg.Models)
			}
			m := cfg.Models[0]
			if m.Name != tc.wantName {
				t.Fatalf("name = %q, want %q (only a .gguf suffix may be stripped)", m.Name, tc.wantName)
			}
			if m.ID != tc.wantID {
				t.Fatalf("derived id = %q, want %q", m.ID, tc.wantID)
			}
			if m.File != tc.path {
				t.Fatalf("file = %q, want the absolute path unchanged", m.File)
			}
		})
	}
}

// TestApplyModelFlagsEmptyDerivedID verifies that a path from which no model
// identity can be derived (a bare ".gguf" or a stem that slugifies to nothing)
// fails in ApplyModelFlags with an actionable message instead of surfacing the
// later generic "empty id" validation error.
func TestApplyModelFlagsEmptyDerivedID(t *testing.T) {
	for _, path := range []string{"/data/models/.gguf", "/data/models/---.gguf"} {
		cfg := Default()
		before := len(cfg.Models)
		err := cfg.ApplyModelFlags(path, "", 0)
		if err == nil {
			t.Fatalf("ApplyModelFlags(%q) = nil, want a cannot-derive-id error", path)
		}
		if !strings.Contains(err.Error(), "--model: cannot derive a model id from") {
			t.Fatalf("error = %q, want an actionable cannot-derive-id message", err)
		}
		if !strings.Contains(err.Error(), "pass --model-id") {
			t.Fatalf("error = %q, want it to suggest --model-id", err)
		}
		if len(cfg.Models) != before {
			t.Fatalf("a failed call changed the registry: len = %d, want %d", len(cfg.Models), before)
		}
	}
}

// TestApplyModelFlagsPreloadInteraction verifies the documented interaction with
// preload: because --model replaces the registry, a preload_models entry naming
// a config-file id still fails loudly (an explicit config is never silently
// dropped), while preload:true follows the single flag-provided model.
func TestApplyModelFlagsPreloadInteraction(t *testing.T) {
	t.Run("stale preload_models fail loudly", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "cfg.json")
		body := `{"models":[{"id":"from-file","name":"From File","file":"from-file.gguf"}],` +
			`"preload_models":["from-file"]}`
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		cfg, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}
		cfg.APIKeys = []string{"sk-test"}
		if err := cfg.ApplyModelFlags("/models/solo.gguf", "solo", 0); err != nil {
			t.Fatal(err)
		}
		err = cfg.Validate()
		if err == nil || !strings.Contains(err.Error(), `preload_models: unknown model id "from-file"`) {
			t.Fatalf("Validate() = %v, want a loud unknown preload model id error", err)
		}
	})

	t.Run("preload true follows the single flag model", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "cfg.json")
		body := `{"preload":true,"models":[` +
			`{"id":"alpha","name":"Alpha","file":"alpha.gguf"},` +
			`{"id":"beta","name":"Beta","file":"beta.gguf"}]}`
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		cfg, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}
		cfg.APIKeys = []string{"sk-test"}
		if err := cfg.ApplyModelFlags("/models/solo.gguf", "solo", 4096); err != nil {
			t.Fatal(err)
		}
		if err := cfg.Validate(); err != nil {
			t.Fatalf("Validate() = %v, want nil: preload must follow the single flag model", err)
		}
		if got := cfg.PreloadIDs(); len(got) != 1 || got[0] != "solo" {
			t.Fatalf("PreloadIDs() = %v, want [solo]", got)
		}
	})
}

// TestApplyModelFlagsRelativePathMadeAbsolute verifies that a relative --model
// is resolved against the process working directory (filepath.Abs), never
// against models_dir.
func TestApplyModelFlagsRelativePathMadeAbsolute(t *testing.T) {
	cfg := Default()
	cfg.ModelsDir = "/somewhere/else"
	rel := filepath.Join("scratch", "rel-model.gguf")
	if err := cfg.ApplyModelFlags(rel, "", 0); err != nil {
		t.Fatal(err)
	}
	want, err := filepath.Abs(rel)
	if err != nil {
		t.Fatal(err)
	}
	got := cfg.Models[0].File
	if got != want {
		t.Fatalf("file = %q, want %q (absolute, resolved against the working directory)", got, want)
	}
	if !filepath.IsAbs(got) {
		t.Fatalf("file = %q, want an absolute path", got)
	}
	if strings.HasPrefix(got, cfg.ModelsDir) {
		t.Fatalf("file = %q, must not be resolved against models_dir %q", got, cfg.ModelsDir)
	}
}

// TestApplyModelFlagsErrors covers the flag validation errors: --model-id and
// --ctx are meaningless without --model, and a negative --ctx is invalid.
func TestApplyModelFlagsErrors(t *testing.T) {
	tests := []struct {
		name    string
		model   string
		modelID string
		ctx     int
		wantErr string
	}{
		{name: "model-id without model", modelID: "solo", wantErr: "--model-id/--ctx require --model"},
		{name: "ctx without model", ctx: 4096, wantErr: "--model-id/--ctx require --model"},
		{name: "negative ctx", model: "/x/m.gguf", ctx: -1, wantErr: "--ctx must be >= 0"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Default()
			before := len(cfg.Models)
			err := cfg.ApplyModelFlags(tc.model, tc.modelID, tc.ctx)
			if err == nil {
				t.Fatalf("ApplyModelFlags(%q, %q, %d) = nil, want an error containing %q",
					tc.model, tc.modelID, tc.ctx, tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error = %q, want it to contain %q", err, tc.wantErr)
			}
			if len(cfg.Models) != before {
				t.Fatalf("a failed call changed the registry: len = %d, want %d", len(cfg.Models), before)
			}
		})
	}
}

// TestApplyModelFlagsNoModelIsNoop verifies that no model flag at all leaves the
// configuration untouched.
func TestApplyModelFlagsNoModelIsNoop(t *testing.T) {
	cfg := Default()
	before := append([]RegistryModel(nil), cfg.Models...)
	if err := cfg.ApplyModelFlags("", "", 0); err != nil {
		t.Fatalf("ApplyModelFlags(\"\", \"\", 0) = %v, want nil", err)
	}
	if len(cfg.Models) != len(before) {
		t.Fatalf("len(models) = %d, want %d", len(cfg.Models), len(before))
	}
	for i := range before {
		if cfg.Models[i] != before[i] {
			t.Fatalf("models[%d] = %+v, want the unchanged built-in %+v", i, cfg.Models[i], before[i])
		}
	}
}

// TestApplyModelFlagsReplacesRegistry verifies that --model replaces the whole
// registry with exactly one entry and that fields the flags omit stay zero,
// even when the config file's model carries architecture/quantization/etc.
func TestApplyModelFlagsReplacesRegistry(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	body := `{"listen":"127.0.0.1:9999","models":[` +
		`{"id":"from-file","name":"From File","file":"from-file.gguf","architecture":"qwen2",` +
		`"quantization":"Q4_K_M","context_length":8192,"n_threads":7,"size_bytes":123,` +
		`"description":"file description"}]}`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := cfg.ApplyModelFlags("/models/solo.gguf", "solo", 4096); err != nil {
		t.Fatal(err)
	}
	if len(cfg.Models) != 1 {
		t.Fatalf("len(models) = %d, want exactly 1: %+v", len(cfg.Models), cfg.Models)
	}
	m := cfg.Models[0]
	if m.ID != "solo" || m.Name != "solo" || m.File != "/models/solo.gguf" || m.ContextLength != 4096 {
		t.Fatalf("entry = %+v, want {ID:solo Name:solo File:/models/solo.gguf ContextLength:4096}", m)
	}
	if m.Architecture != "" || m.Quantization != "" || m.NThreads != 0 ||
		m.SizeBytes != 0 || m.Description != "" {
		t.Fatalf("file-model fields leaked into the flag registry: %+v", m)
	}
	// Non-registry configuration is untouched by model flags.
	if cfg.Listen != "127.0.0.1:9999" {
		t.Fatalf("listen = %q, want 127.0.0.1:9999", cfg.Listen)
	}
}

// TestPreloadIDs covers target selection for the startup warm-up: an explicit
// preload_models list wins, preload:true selects the single registered model,
// and neither selector configured yields no targets (lazy behavior).
func TestPreloadIDs(t *testing.T) {
	cfg := Default()
	cfg.Models = []RegistryModel{{ID: "solo", Name: "Solo", File: "solo.gguf"}}
	if got := cfg.PreloadIDs(); got != nil {
		t.Fatalf("PreloadIDs() with preload disabled = %v, want nil", got)
	}

	cfg.Preload = true
	if got := cfg.PreloadIDs(); len(got) != 1 || got[0] != "solo" {
		t.Fatalf("PreloadIDs() with preload:true and one model = %v, want [solo]", got)
	}

	// An explicit list wins over preload:true and may name several models.
	cfg.Models = []RegistryModel{{ID: "a"}, {ID: "b"}}
	cfg.PreloadModels = []string{"b", "a"}
	got := cfg.PreloadIDs()
	if len(got) != 2 || got[0] != "b" || got[1] != "a" {
		t.Fatalf("PreloadIDs() with an explicit list = %v, want [b a]", got)
	}
	// PreloadIDs returns a copy, not the config's backing slice.
	got[0] = "mutated"
	if cfg.PreloadModels[0] != "b" {
		t.Fatalf("PreloadIDs() aliases preload_models: got %v after mutating the result", cfg.PreloadModels)
	}

	// An empty list falls back to the preload selectors; with preload off there
	// are no targets.
	cfg.PreloadModels = []string{}
	cfg.Preload = false
	if got := cfg.PreloadIDs(); got != nil {
		t.Fatalf("PreloadIDs() with an empty list and preload disabled = %v, want nil", got)
	}
}

// TestPreloadIDsDedupes verifies duplicate preload ids collapse to their first
// occurrence, preserving order: one warm-up per model and no duplicate /readyz
// entry.
func TestPreloadIDsDedupes(t *testing.T) {
	cfg := Default()
	cfg.Models = []RegistryModel{{ID: "a"}, {ID: "b"}, {ID: "c"}}
	cfg.PreloadModels = []string{"b", "a", "b", "c", "a"}
	got := cfg.PreloadIDs()
	want := []string{"b", "a", "c"}
	if len(got) != len(want) {
		t.Fatalf("PreloadIDs() = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("PreloadIDs() = %v, want %v", got, want)
		}
	}
	if len(cfg.PreloadModels) != 5 {
		t.Fatalf("PreloadIDs mutated preload_models: %v", cfg.PreloadModels)
	}
}

// TestValidatePreload covers the preload consistency checks: every named model
// must exist, preload:true needs an unambiguous target, and a negative timeout
// is rejected.
func TestValidatePreload(t *testing.T) {
	withKey := func() Config { c := Default(); c.APIKeys = []string{"sk-test"}; return c }
	t.Run("unknown preload_models id", func(t *testing.T) {
		cfg := withKey()
		cfg.Models = []RegistryModel{{ID: "alpha", File: "alpha.gguf"}}
		cfg.PreloadModels = []string{"nope"}
		err := cfg.Validate()
		if err == nil || !strings.Contains(err.Error(), `preload_models: unknown model id "nope"`) {
			t.Fatalf("Validate() = %v, want an unknown model id error", err)
		}
	})

	t.Run("preload several models without a list", func(t *testing.T) {
		cfg := withKey()
		cfg.Models = []RegistryModel{{ID: "alpha", File: "alpha.gguf"}, {ID: "beta", File: "beta.gguf"}}
		cfg.Preload = true
		err := cfg.Validate()
		if err == nil || !strings.Contains(err.Error(), "preload requires a single registered model or preload_models") {
			t.Fatalf("Validate() = %v, want a preload target error", err)
		}
	})

	t.Run("negative timeout", func(t *testing.T) {
		cfg := withKey()
		cfg.Models = []RegistryModel{{ID: "alpha", File: "alpha.gguf"}}
		cfg.PreloadTimeoutSec = -1
		if err := cfg.Validate(); err == nil {
			t.Fatal("Validate() = nil, want a negative preload_timeout_sec error")
		}
	})

	t.Run("valid explicit list for several models", func(t *testing.T) {
		cfg := withKey()
		cfg.Models = []RegistryModel{{ID: "alpha", File: "alpha.gguf"}, {ID: "beta", File: "beta.gguf"}}
		cfg.PreloadModels = []string{"alpha"}
		if err := cfg.Validate(); err != nil {
			t.Fatalf("Validate() = %v, want nil", err)
		}
	})
}

// TestPreloadTimeoutDefaultAndEnv verifies the warm-up budget default and its
// environment overrides, including the preload toggle and target list.
func TestPreloadTimeoutDefaultAndEnv(t *testing.T) {
	cfg := Default()
	if cfg.PreloadTimeoutSec != 300 {
		t.Fatalf("default preload_timeout_sec = %d, want 300", cfg.PreloadTimeoutSec)
	}

	t.Setenv("TINYCODER_PRELOAD_TIMEOUT_SEC", "42")
	t.Setenv("TINYCODER_PRELOAD", "true")
	t.Setenv("TINYCODER_PRELOAD_MODELS", "alpha, beta")
	if err := cfg.ApplyEnv(); err != nil {
		t.Fatal(err)
	}
	if cfg.PreloadTimeoutSec != 42 {
		t.Fatalf("env preload_timeout_sec = %d, want 42", cfg.PreloadTimeoutSec)
	}
	if !cfg.Preload {
		t.Fatal("env TINYCODER_PRELOAD=true did not set Preload")
	}
	if len(cfg.PreloadModels) != 2 || cfg.PreloadModels[0] != "alpha" || cfg.PreloadModels[1] != "beta" {
		t.Fatalf("env TINYCODER_PRELOAD_MODELS = %v, want [alpha beta]", cfg.PreloadModels)
	}
}

// TestExistingConfigWithoutPreloadKeysValidates verifies that a config written
// before the preload keys existed keeps the defaults and still validates.
func TestExistingConfigWithoutPreloadKeysValidates(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	body := `{"listen":":1234","api_keys":["sk-test"],"models":[{"id":"solo","name":"Solo","file":"solo.gguf"}]}`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Preload || cfg.PreloadModels != nil || cfg.PreloadTimeoutSec != 300 {
		t.Fatalf("preload defaults not applied: preload=%v preload_models=%v timeout=%d",
			cfg.Preload, cfg.PreloadModels, cfg.PreloadTimeoutSec)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate() = %v, want nil for a pre-preload config", err)
	}
}

// TestDefaultMaxSeqLenIs256K pins the production context-window default. The
// gateway used to default to 8192, which made every Roo Code condense request
// larger than a normal conversation fail with context_length_exceeded.
func TestDefaultMaxSeqLenIs256K(t *testing.T) {
	if got := Default().MaxSeqLen; got != 262144 {
		t.Fatalf("Default().MaxSeqLen = %d, want 262144 (256K)", got)
	}
}

// TestBuiltinModelsIncludeBenchmarkedModels pins the model registry to the
// checkpoints benchmarked in ../tinycoder-inference. Documented lower benchmark
// maxima (Ornith-1.5-9B and Ternary-Bonsai-2-27B) are kept; the other entries,
// including both Muse-Glimmer formats, use the 256K gateway default (Muse's
// engine auto window is 2,048; an explicit request above that activates its
// two-card split and can grant up to 1M). Nemotron-Cascade-14B-Thinking keeps
// the checkpoint's 32,768-token context_length, and Dory2.0-4B the 256K
// default its GGUF metadata advertises.
func TestBuiltinModelsIncludeBenchmarkedModels(t *testing.T) {
	want := map[string]int{
		"qwen3.6-35b-a3b":               262144,
		"qwen3.8-27b":                   262144,
		"qwen2.5-coder-1.5b":            262144,
		"qwen2.5-coder-1.5b-iq3-xxs":    262144,
		"qwen3.5-4b":                    262144,
		"qwen2.5-coder-7b":              262144,
		"qwen2.5-coder-7b-iq2-s":        262144,
		"gemma4-26b-a4b":                262144,
		"exlv3":                         12288,
		"bonsai-2-27b":                  64256,
		"bonsai-2-27b-ptq1-0":           64256,
		"ornith-1.5-9b":                 196352,
		"ornith-1.5-35b-a3b":            262144,
		"inkling-2-mini":                262144,
		"gigachat3.1-10b-a1.8b-q6-k":    262144,
		"gigachat3.1-10b-a1.8b-q4-k-m":  262144,
		"nemotron-3.5-bolt-e4b":         262144,
		"qwen4-35b-a3b":                 262144,
		"glm-5.3-flash":                 2048,
		"qwen2.5-0.5b":                  262144,
		"muse-glimmer-1.5-30b":          262144,
		"muse-glimmer-1.5-30b-packed":   262144,
		"dory2.0-4b":                    262144,
		"nemotron-cascade-14b-thinking": 32768,
	}

	got := map[string]int{}
	for _, m := range Default().Models {
		got[m.ID] = m.ContextLength
	}
	for id, context := range want {
		contextLength, ok := got[id]
		if !ok {
			t.Errorf("built-in registry is missing benchmarked model %q", id)
			continue
		}
		if contextLength != context {
			t.Errorf("model %q context_length = %d, want %d", id, contextLength, context)
		}
	}
}

// TestExampleConfigMatchesBuiltinRegistry keeps the seed config the deploy
// script installs in sync with the built-in registry and its 256K default.
func TestExampleConfigMatchesBuiltinRegistry(t *testing.T) {
	cfg, err := Load("../../config.example.json")
	if err != nil {
		t.Fatal(err)
	}
	def := Default()
	if cfg.MaxSeqLen != def.MaxSeqLen {
		t.Fatalf("example max_seq_len = %d, want the built-in default %d", cfg.MaxSeqLen, def.MaxSeqLen)
	}
	if !reflect.DeepEqual(cfg.Models, def.Models) {
		t.Fatalf("example models differ from the built-in registry\nexample: %+v\nbuiltin: %+v", cfg.Models, def.Models)
	}
}

func TestMusePromptBudgetDefaultAndOverlay(t *testing.T) {
	if got := Default().MusePromptTokenBudget; got != 8192 {
		t.Fatalf("default muse_prompt_token_budget = %d, want 8192", got)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "cfg.json")
	if err := os.WriteFile(path, []byte(`{"listen":"127.0.0.1:9999"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.MusePromptTokenBudget != 8192 {
		t.Fatalf("absent key should keep the default, got %d", cfg.MusePromptTokenBudget)
	}
	if err := os.WriteFile(path, []byte(`{"muse_prompt_token_budget":0}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err = Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.MusePromptTokenBudget != 0 {
		t.Fatalf("explicit 0 should disable trimming, got %d", cfg.MusePromptTokenBudget)
	}
}

// TestLoadExplicitMissingPathFails verifies an explicitly requested config file
// that does not exist is a startup error instead of silently falling back to
// the defaults.
func TestLoadExplicitMissingPathFails(t *testing.T) {
	path := filepath.Join(t.TempDir(), "does-not-exist.json")
	if _, err := Load(path); err == nil {
		t.Fatal("Load(missing path) = nil error, want a read error")
	}
}

// TestDefaultSecurityPosture verifies the built-in defaults do not expose an
// unauthenticated, wildcard-CORS server on every interface.
func TestDefaultSecurityPosture(t *testing.T) {
	cfg := Default()
	if cfg.Listen != "127.0.0.1:8080" {
		t.Fatalf("default listen = %q, want loopback 127.0.0.1:8080", cfg.Listen)
	}
	if len(cfg.AllowedOrigins) != 0 {
		t.Fatalf("default allowed_origins = %v, want empty (no cross-origin access)", cfg.AllowedOrigins)
	}
	if cfg.AllowUnauthenticated {
		t.Fatal("default allow_unauthenticated = true, want false")
	}
	if err := cfg.Validate(); err == nil {
		t.Fatal("Default().Validate() = nil, want missing api_keys error")
	}
}

func TestValidateRequiresAPIKeysUnlessExplicitlyUnauthenticated(t *testing.T) {
	cfg := Default()
	cfg.APIKeys = []string{"sk-test"}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate() with api key = %v", err)
	}

	cfg = Default()
	cfg.AllowUnauthenticated = true // loopback default listen
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate() unauthenticated loopback = %v", err)
	}

	cfg = Default()
	cfg.AllowUnauthenticated = true
	cfg.Listen = ":8080"
	if err := cfg.Validate(); err == nil {
		t.Fatal("Validate() unauthenticated wildcard listen = nil, want error")
	}
}
