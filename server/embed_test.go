package server

import (
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

// An embedding model starts with little context, and gets more once an input needs it.
func TestEmbedLoadsWhatInputsNeed(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "")
	for name, kv := range map[string]map[string]any{
		"embed":  {"general.architecture": "bert", "bert.pooling_type": uint32(2), "bert.context_length": uint32(8192)},
		"gemma2": {"general.architecture": "gemma-embedding2", "gemma-embedding2.pooling_type": uint32(1), "gemma-embedding2.context_length": uint32(262144)},
	} {
		writeShowManifestVariant(t, name, manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{ModelFormat: manifest.FormatGGUF}, kv)
	}
	text := func(words int) string { return strings.Repeat("word ", words) }
	picture := func(words int) any { return map[string]any{"text": text(words), "image": "aGk="} }
	with := func(option string, n int) map[string]any { return map[string]any{option: n} }

	for _, tt := range []struct {
		name    string
		model   string
		input   any
		options map[string]any
		most    int   // tokens that the runner takes, or 0 for what it was loaded with
		loads   []int // context each time
		want    int   // tokens
		uncut   int   // status with truncate=false
	}{
		{name: "short", model: "embed", input: text(100), loads: []int{4096}, want: 102, uncut: 200},
		{name: "longer", model: "embed", input: text(5000), loads: []int{4096, 8192}, want: 5002, uncut: 200},
		{name: "too long", model: "embed", input: text(10000), loads: []int{4096, 8192}, want: 8192, uncut: 400},
		{name: "too long for num_ctx", model: "embed", input: text(5000), options: with("num_ctx", 512), loads: []int{512}, want: 512, uncut: 400},
		{name: "num_ctx is more than it needs", model: "embed", input: text(100), options: with("num_ctx", 8192), loads: []int{4096}, want: 102, uncut: 200},
		{name: "several", model: "embed", input: []any{text(10), text(5000), text(20), text(6000)}, loads: []int{4096, 8192}, want: 11038, uncut: 200},
		{name: "picture", model: "embed", input: picture(4000), loads: []int{4096, 8192}, want: 4282, uncut: 200},
		{name: "too long with a picture", model: "embed", input: picture(8100), loads: []int{4096, 8192}, want: 8192, uncut: 400},
		{name: "declares more than it was trained with", model: "gemma2", input: text(10000), loads: []int{4096, 8192}, want: 8192, uncut: 400},
		{name: "can't take more", model: "embed", input: text(5000), options: with("num_batch", 1024), most: 1024, loads: []int{4096, 8192}, want: 1024, uncut: 400},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var loads []int
			s := newServerWithMockRunner(t, &mockRunner{})
			s.sched.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				loads = append(loads, req.opts.NumCtx)
				most := req.opts.NumCtx
				if tt.most > 0 {
					most = tt.most
				}
				req.successCh <- &runnerRef{llama: &wordEmbedder{mockRunner: mockRunner{contextLength: req.opts.NumCtx}, limit: most, picture: 280}}
				return false
			}
			w := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: tt.model, Input: tt.input, Options: tt.options})
			var resp api.EmbedResponse
			if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil || w.Code != http.StatusOK {
				t.Fatalf("%d %s", w.Code, w.Body)
			}
			if resp.PromptEvalCount != tt.want {
				t.Errorf("read %d tokens, want %d", resp.PromptEvalCount, tt.want)
			}
			if !slices.Equal(loads, tt.loads) {
				t.Errorf("loaded with %d tokens of context, want %d", loads, tt.loads)
			}

			truncate := false
			w = createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: tt.model, Input: tt.input, Options: tt.options, Truncate: &truncate})
			if w.Code != tt.uncut {
				t.Errorf("with truncate=false: %d %s, want %d", w.Code, w.Body, tt.uncut)
			}

			prompt, ok := tt.input.(string)
			if !ok {
				return
			}
			// The older endpoint never cuts.
			want := http.StatusOK
			if tt.uncut != http.StatusOK {
				want = http.StatusInternalServerError
			}
			w = createRequest(t, s.EmbeddingsHandler, api.EmbeddingRequest{Model: tt.model, Prompt: prompt, Options: tt.options})
			if w.Code != want {
				t.Errorf("/api/embeddings: %d %s, want %d", w.Code, w.Body, want)
			}
		})
	}
}
