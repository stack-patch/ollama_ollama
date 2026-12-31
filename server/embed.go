package server

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/types/errtypes"
)

// embedInput is one input: its text, and the media that go with it.
type embedInput struct {
	text  string
	media [][]byte
}

// embedder embeds the inputs of a request. llama.cpp embedding models are loaded with
// little context, which leaves memory for other models. If an input needs more, the
// embedder loads the model again with that.
type embedder struct {
	server    *Server
	model     *Model
	options   map[string]any
	keepAlive *api.Duration
	truncate  bool // cut inputs that are too long, instead of failing

	runner   llm.LlamaServer
	limit    int // tokens that an input can have at most
	numCtx   int // context that the inputs needed, or 0 if they didn't need more
	loadTime time.Duration
	release  context.CancelFunc
}

// load gets a runner with at least numCtx tokens of context. It lets go of the one it
// has, because a model is only loaded again once nobody uses it.
func (e *embedder) load(ctx context.Context, numCtx int) error {
	e.close()
	ctx, e.release = context.WithCancel(ctx)
	start := time.Now()
	runner, _, opts, err := e.server.scheduleRunnerForModel(ctx, e.model, nil, e.options, e.keepAlive, nil, numCtx)
	if err != nil {
		return err
	}
	e.runner, e.numCtx = runner, numCtx
	e.loadTime += time.Since(start)
	e.limit = embeddingContext(e.model)
	if opts.NumCtx > 0 {
		e.limit = min(e.limit, opts.NumCtx)
	}
	return nil
}

func (e *embedder) close() {
	if e.release != nil {
		e.release()
	}
}

// embed returns the vector of each input as the model made it, and how many tokens the
// inputs have together.
func (e *embedder) embed(ctx context.Context, inputs []embedInput) (vectors [][]float32, tokens int, err error) {
	vectors = make([][]float32, len(inputs))
	for {
		var g errgroup.Group
		var mu sync.Mutex
		var numCtx int
		for i := range inputs {
			if vectors[i] != nil {
				continue
			}
			g.Go(func() error {
				vector, n, needs, err := e.embedOne(ctx, inputs[i])
				mu.Lock()
				defer mu.Unlock()
				vectors[i] = vector
				tokens += n
				numCtx = max(numCtx, needs)
				return err
			})
		}
		if err := g.Wait(); err != nil {
			return nil, 0, err
		}
		if numCtx == 0 {
			return vectors, tokens, nil
		}
		if err := e.load(ctx, numCtx); err != nil {
			status, message := scheduleError(e.model.ShortName, err)
			return nil, 0, api.StatusError{StatusCode: status, ErrorMessage: message}
		}
	}
}

// embedOne returns the vector of an input and how many tokens it has, or how much
// context it needs if the model has to be loaded with more.
func (e *embedder) embedOne(ctx context.Context, input embedInput) (vector []float32, n, needs int, err error) {
	tokens, err := e.runner.Tokenize(ctx, input.text)
	if err != nil {
		return nil, 0, 0, err
	}
	limit := e.limit - e.specialTokens(tokens)
	if limit <= 0 {
		return nil, 0, 0, errors.New("input after truncation exceeds maximum context length")
	}
	if len(tokens) > limit {
		if !e.truncate {
			return nil, 0, 0, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "the input length exceeds the context length"}
		}
		if input.text, err = e.cut(ctx, tokens, limit); err != nil {
			return nil, 0, 0, err
		}
	}

	vector, n, err = e.runner.Embedding(ctx, input.text, input.media)
	for range 3 {
		var tooLong errtypes.PromptTooLongError
		if !errors.As(err, &tooLong) {
			break
		}
		most := tooLong.ContextLength
		if !e.model.IsMLX() && tooLong.PromptTokens > e.numCtx {
			if tooLong.PromptTokens <= e.limit {
				// At least twice as much, so that it rarely has to load again.
				return nil, 0, min(max(tooLong.PromptTokens+1, 2*e.runner.ContextLength()), embeddingContext(e.model)), nil
			}
			most = e.limit
		}
		if !e.truncate {
			break
		}
		// The runner can take less than the model declares, and media have tokens too.
		if tokens, err = e.runner.Tokenize(ctx, input.text); err != nil {
			return nil, 0, 0, err
		}
		keep := len(tokens) - (tooLong.PromptTokens - most)
		if keep <= 0 {
			return nil, 0, 0, tooLong
		}
		if input.text, err = e.cut(ctx, tokens, keep); err != nil {
			return nil, 0, 0, err
		}
		vector, n, err = e.runner.Embedding(ctx, input.text, input.media)
	}
	return vector, n, 0, err
}

// cut returns the text of the first n tokens, without a character cut in half.
func (e *embedder) cut(ctx context.Context, tokens []int, n int) (string, error) {
	text, err := e.runner.Detokenize(ctx, tokens[:n])
	return strings.TrimRight(text, "\ufffd"), err
}

// specialTokens returns how many tokens the model adds to the start and end of a text.
func (e *embedder) specialTokens(tokens []int) (n int) {
	if len(tokens) == 0 {
		return 0
	}
	kv := e.model.metadata
	if tokens[0] != int(kv.Int("tokenizer.ggml.bos_token_id")) && kv.Bool("add_bos_token", true) {
		n++
	}
	if tokens[len(tokens)-1] != int(kv.Int("tokenizer.ggml.eos_token_id")) && kv.Bool("add_eos_token", true) {
		n++
	}
	return n
}

// resize normalizes a vector, and shortens it to the given dimensions unless they are 0.
func (e *embedder) resize(vector []float32, dimensions int) ([]float32, error) {
	// TODO: this first normalization should be done by the model
	vector, err := normalize(vector)
	if err != nil || dimensions <= 0 {
		return vector, err
	}
	if dimensions > len(vector) {
		return nil, fmt.Errorf("dimensions %d exceeds embedding length %d", dimensions, len(vector))
	}
	// If the runner declares a trained matryoshka set, restrict to it.
	if ed, ok := e.runner.(interface{ EmbeddingDimensions() []int }); ok {
		if valid := ed.EmbeddingDimensions(); len(valid) > 0 && !slices.Contains(valid, dimensions) {
			return nil, api.StatusError{
				StatusCode:   http.StatusBadRequest,
				ErrorMessage: fmt.Sprintf("dimensions %d not supported by this model; valid values are %v", dimensions, valid),
			}
		}
	}
	if dimensions < len(vector) {
		return normalize(vector[:dimensions])
	}
	return vector, nil
}

func normalize(vec []float32) ([]float32, error) {
	var sum float32
	for _, v := range vec {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, errors.New("embedding contains NaN or Inf values")
		}
		sum += v * v
	}

	norm := float32(1.0 / max(math.Sqrt(float64(sum)), 1e-12))
	for i := range vec {
		vec[i] *= norm
	}
	return vec, nil
}

// embeddingContext returns how many tokens an input of the model can have at most.
func embeddingContext(m *Model) int {
	if m.IsMLX() {
		return m.Config.ContextLen
	}
	numCtx := int(m.metadata.Int("context_length"))
	if m.metadata.String("general.architecture") == "gemma-embedding2" {
		// The file has the context of Gemma 4, which it's based on, but it was trained
		// with this much. The MLX runner has the same limit.
		numCtx = min(numCtx, 8192)
	}
	return numCtx
}
