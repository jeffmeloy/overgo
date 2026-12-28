package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/controlvector"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// statesGenerator: a fakeGenerator that returns a fixed token list and known
// per-token hidden-state vectors, so the /analyze/states structure computation
// is exercised without a real model.
type statesGenerator struct {
	fakeGenerator
	tokens  []tokenizer.TokenID
	vectors []float32 // token-major, width floats per token
	width   int
}

func (g *statesGenerator) TokenizeText(string, bool, bool) ([]tokenizer.TokenID, error) {
	return g.tokens, nil
}

func (g *statesGenerator) ExtractLayerInputs(_ context.Context, tokenIDs []tokenizer.TokenID, layerIDs []int32) (reference.Value, error) {
	// Return only the (possibly truncated) tokens the handler asked for.
	n := len(tokenIDs)
	return reference.Value{
		Shape: tensor.MustShape(uint64(g.width), uint64(n)),
		Data:  g.vectors[:g.width*n],
	}, nil
}

func threeTokenStates() *statesGenerator {
	// token0 == token1 (distance 0); token2 orthogonal.
	return &statesGenerator{
		tokens: []tokenizer.TokenID{10, 11, 12},
		width:  4,
		vectors: []float32{
			1, 0, 0, 0,
			1, 0, 0, 0,
			0, 0, 0, 1,
		},
	}
}

func TestAnalyzeStatesReportsStructure(t *testing.T) {
	t.Parallel()
	handler := newTestHandler(t, threeTokenStates())
	// Request cosine explicitly for closed-form distances (0 and 1).
	response := serveTestRequest(handler, http.MethodPost, "/analyze/states", `{"prompt":"anything","layer":5,"metric":"cosine","k":2}`)
	requireStatus(t, response, http.StatusOK)
	var result analyzeStatesResponse
	if err := json.Unmarshal(response.Body.Bytes(), &result); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if result.Positions != 3 || result.Width != 4 || result.Layer != 5 || result.Metric != "cosine" {
		t.Fatalf("positions/width/layer/metric = %d/%d/%d/%s", result.Positions, result.Width, result.Layer, result.Metric)
	}
	if result.Distance[0][1] != 0 || result.Distance[0][2] != 1 {
		t.Fatalf("distance = %v", result.Distance)
	}
	if len(result.Neighbors[0]) == 0 || result.Neighbors[0][0] != 1 {
		t.Fatalf("neighbors[0] = %v", result.Neighbors[0])
	}
	if len(result.Layout) != 3 || result.Stress < 0 || result.Stress > 1.0001 || result.LayoutIterations <= 0 {
		t.Fatalf("layout=%d stress=%v iters=%d", len(result.Layout), result.Stress, result.LayoutIterations)
	}
	if len(result.Tokens) != 3 || result.Tokens[0].Text == "" {
		t.Fatalf("tokens = %+v", result.Tokens)
	}
}

// The default metric is the assumption-light one (Spearman rank correlation),
// not a silently-privileged Euclidean/cosine geometry.
func TestAnalyzeStatesDefaultsToSpearman(t *testing.T) {
	t.Parallel()
	handler := newTestHandler(t, threeTokenStates())
	response := serveTestRequest(handler, http.MethodPost, "/analyze/states", `{"prompt":"anything"}`)
	if response.Code != http.StatusOK {
		t.Fatalf("status = %d", response.Code)
	}
	var result analyzeStatesResponse
	if err := json.Unmarshal(response.Body.Bytes(), &result); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if result.Metric != "spearman" {
		t.Fatalf("default metric = %q, want spearman", result.Metric)
	}
}

func TestAnalyzeStatesSurfacesTruncation(t *testing.T) {
	t.Parallel()
	// Five tokens, but only three positions permitted → truncation is reported,
	// not silent.
	gen := &statesGenerator{
		tokens:  []tokenizer.TokenID{1, 2, 3, 4, 5},
		width:   2,
		vectors: []float32{0, 0, 1, 0, 2, 0, 3, 0, 4, 0},
	}
	handler := newTestHandler(t, gen)
	response := serveTestRequest(handler, http.MethodPost, "/analyze/states", `{"prompt":"x","max_positions":3}`)
	requireStatus(t, response, http.StatusOK)
	var result analyzeStatesResponse
	if err := json.Unmarshal(response.Body.Bytes(), &result); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if !result.Truncated || result.Positions != 3 || result.RequestedPositions != 5 || result.MaxPositions != 3 {
		t.Fatalf("truncation not surfaced: %+v", result)
	}
	if len(result.Distance) != 3 {
		t.Fatalf("distance size = %d, want 3", len(result.Distance))
	}
}

// TestAnalyzeStatesRefusals: an unknown metric and a prompt of one token
// are the client's errors; a model without hidden-state capture cannot
// answer at all.
func TestAnalyzeStatesRefusals(t *testing.T) {
	t.Parallel()
	for _, test := range []struct {
		name      string
		generator modelapi.Generator
		body      string
		status    int
	}{
		{"invalid metric", threeTokenStates(), `{"prompt":"x","metric":"banana"}`, http.StatusBadRequest},
		{"no capture", &fakeGenerator{}, `{"prompt":"x"}`, http.StatusNotImplemented},
		{"short prompt", &statesGenerator{tokens: []tokenizer.TokenID{7}, width: 2, vectors: []float32{1, 0}}, `{"prompt":"x"}`, http.StatusBadRequest},
	} {
		response := serveTestRequest(newTestHandler(t, test.generator), http.MethodPost, "/analyze/states", test.body)
		if response.Code != test.status {
			t.Errorf("%s: status = %d, want %d", test.name, response.Code, test.status)
		}
	}
}

type controlFixture struct {
	*recipeInspectorGenerator
	selected *controlvector.Program
}

func (g *controlFixture) SupportsControlVectors() bool { return true }

func (g *controlFixture) ModelProperties() modelapi.ModelProperties {
	p := g.fakeGenerator.ModelProperties()
	p.BlockCount, p.EmbeddingLength = 3, 3
	return p
}

func (g *controlFixture) TokenizeText(s string, _, _ bool) ([]tokenizer.TokenID, error) {
	return []tokenizer.TokenID{1, tokenizer.TokenID(len(s))}, nil
}

func (g *controlFixture) ExtractLayerInputs(ctx context.Context, ids []tokenizer.TokenID, taps []int32) (reference.Value, error) {
	if err := ctx.Err(); err != nil {
		return reference.Value{}, err
	}
	if !slices.Equal(taps, []int32{1, 2}) {
		return reference.Value{}, errors.New("wrong tap range")
	}
	// The first row is independent of the contrast. The two last row
	// directions have opposite signs after removing the shared first axis.
	a := float32(ids[1])
	b := max(a-2, 0)
	return reference.Value{Shape: tensor.MustShape(6, 2), Data: []float32{5, 5, 5, 5, 5, 5, a, b, 0, a, 0, -b}}, nil
}

func (g *controlFixture) Generate(ctx context.Context, s string, opts modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	g.selected = opts.Control
	return g.fakeGenerator.Generate(ctx, s, opts)
}

func controlServer(t *testing.T) (*Handler, *controlFixture) {
	t.Helper()
	g := &controlFixture{recipeInspectorGenerator: responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"A quiet harbour."}})}
	root := t.TempDir()
	store := overgodbtest.Open(t, root)
	_, err := store.Commit(t.Context(), artifact.Batch{Key: "controls/model", Artifacts: []artifact.Descriptor{{ID: g.ModelID()}}})
	testcheck.NoError(t, err)
	return newTestHandlerForRepository(t, store, g, func(c *Config) { c.OvergoDBPath = root }), g
}

func TestControlVectorServeAndExtract(t *testing.T) {
	t.Parallel()
	h, g := controlServer(t)
	const source = `{"name":"tone","first":1,"last":2,"examples":[{"positive":"wide","negative":"a"}],"preserve":[{"positive":"ab","negative":"a"}]}`
	extract := func(body string) string {
		t.Helper()
		resp := serveTestRequest(h, http.MethodPost, "/analyze/control-vector", body)
		requireStatus(t, resp, http.StatusOK)
		var answer struct{ ID string }
		testcheck.NoError(t, json.Unmarshal(resp.Body.Bytes(), &answer))
		return answer.ID
	}
	id := extract(source)
	list := func() string {
		resp := serveTestRequest(h, http.MethodGet, "/analyze/control-vector", "")
		requireStatus(t, resp, http.StatusOK)
		return resp.Body.String()
	}
	if body := list(); !strings.Contains(body, id) || !strings.Contains(body, "tone") || strings.Contains(body, "directions") || strings.Contains(body, "wide") {
		t.Fatal("picker needs only compatible map metadata", body)
	}
	if id == "" || id != extract(source) {
		t.Fatal("source did not reproduce a durable map")
	}
	record, found, err := artifact.ReadContent(t.Context(), h.repository, testcheck.Must(artifact.ParseID(id))(t))
	testcheck.NoError(t, err)
	if !found || bytes.Contains(record.Data, []byte("wide")) {
		t.Fatal("missing map or disclosed private prompt")
	}
	const request = `{"prompt":"hello","n_predict":1,"control_vector":{"id":"ID","mode":"project-pos","strength":0.5}}`
	invoke := func(body string, status int) {
		t.Helper()
		resp := serveTestRequest(h, http.MethodPost, "/completion", body)
		requireStatus(t, resp, status)
	}
	chosen := strings.Replace(request, "ID", id, 1)
	invoke(chosen, http.StatusOK)
	c := g.selected
	m := controlvector.Map{Model: "qwen3", Width: 3, Layers: 3, Mode: "project-pos", Directions: map[int][]float32{1: {0, 1, 0}, 2: {0, 0, -1}}}
	want := testcheck.Must(controlvector.Compile(controlvector.Config{Mode: m.Mode, Strength: 0.5, First: 1, Last: 2, Maps: []controlvector.Map{m}}, m.Model, m.Layers, m.Width))(t)
	if c == nil || c.Signature() != want.Signature() {
		t.Fatalf("wrong control signature %x, want %x", c.Signature(), want.Signature())
	}
	invoke(`{"prompt":"hello","n_predict":1}`, http.StatusOK)
	if g.selected != nil {
		t.Fatal("control leaked to another request")
	}
	resp := serveTestRequest(h, http.MethodPost, "/v1/completions", strings.Replace(chosen, "n_predict", "max_tokens", 1))
	requireStatus(t, resp, http.StatusOK)
	if g.selected.Signature() != c.Signature() {
		t.Fatal("completion protocols resolved different maps")
	}
	enhanced := serveTestRequest(h, http.MethodPost, "/generation/enhance", strings.Replace(chosen, `"n_predict":1,`, "", 1))
	requireStatus(t, enhanced, http.StatusOK)
	var answer struct {
		Original string            `json:"original"`
		Control  *controlSelection `json:"control_vector"`
	}
	testcheck.NoError(t, json.Unmarshal(enhanced.Body.Bytes(), &answer))
	if g.selected.Signature() != c.Signature() || answer.Control == nil || answer.Control.ID != id || answer.Original != "hello" {
		t.Fatal("enhancement lost the original or used a different vector", answer)
	}
	zero := strings.Replace(chosen, "0.5", "0", 1)
	invoke(zero, http.StatusOK)
	if g.selected != nil {
		t.Fatal("zero strength changed the stock graph")
	}
	invoke(strings.Replace(zero, "project-pos", "invalid", 1), http.StatusBadRequest)
	invoke(strings.Replace(request, "ID", "/tmp/local.gguf", 1), http.StatusBadRequest)
	invoke(strings.Replace(request, "ID", testutil.ArtifactID(t, artifact.KindOutput, "missing-vector").String(), 1), http.StatusBadRequest)
	invoke(strings.Replace(chosen, "project-pos", "invalid", 1), http.StatusBadRequest)
	for _, bad := range []string{strings.Replace(source, "wide", "a", 1), strings.Replace(source, `"last":2`, `"last":3`, 1)} {
		requireStatus(t, serveTestRequest(h, http.MethodPost, "/analyze/control-vector", bad), http.StatusBadRequest)
	}
	g.description.Identity.Model = testutil.ArtifactID(t, artifact.KindModel, "different")
	if strings.Contains(list(), id) {
		t.Fatal("another model's vector reached the picker")
	}
	invoke(chosen, http.StatusBadRequest)
}

func TestAnalyzeStatesReportsLayerReadout(t *testing.T) {
	t.Parallel()
	loaded := resolveHermeticGGUFWithPolicy(t, testutil.QuantizedLlamaGGUF(t, 4), recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyHostReference)
	runner := testcheck.Must(inference.OpenWithProgram(t.Context(), &loaded, inference.OpenOptions{}))(t)
	defer runner.Close()
	handler := newTestHandler(t, runner)
	defer handler.Close()
	const body = `{"prompt":"abcdabcd","max_positions":4,"readout":true}`
	post := func(body string) analyzeStatesResponse {
		t.Helper()
		response := serveTestRequest(handler, http.MethodPost, "/analyze/states", body)
		requireStatus(t, response, http.StatusOK)
		var result analyzeStatesResponse
		testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
		return result
	}
	result := post(body)
	plain := post(`{"prompt":"abcdabcd","max_positions":4}`)
	if !result.Truncated || result.Positions != 4 || len(result.Distance) != 4 || plain.Readout != nil || !reflect.DeepEqual(plain.Distance, result.Distance) {
		t.Fatalf("structure or truncation changed: %+v", result)
	}
	// Layer zero hits one of four positions, as does its control. Its
	// readout must be hidden even though the next layer beats its control.
	got := result.Readout
	if got == nil || !slices.Equal(got.Emitted, []tokenizer.TokenID{0, 5, 5, 1}) || !slices.Equal(got.ControlPositions, []int{1, 2, 3, 0}) || got.Visits != 4 || len(got.Layers) != 3 {
		t.Fatalf("targets, control or visits: %+v", got)
	}
	first, last := got.Layers[0], got.Layers[2]
	if first.Layer != 1 || first.Pass != 1 || first.Agreement != 0.75 || first.ControlAgreement != 0.5 || len(first.Tokens) != 4 || first.Tokens[0].Rank != 2 || first.Tokens[0].LogProbability >= 0 ||
		last.Layer != 3 || last.Pass != 1 || last.Agreement != 1 || last.ControlAgreement != 0.25 || len(last.Tokens) != 4 {
		t.Fatalf("visible layers: %+v", got.Layers)
	}
	for i, token := range last.Tokens {
		if token.Rank != 1 || token.Top != got.Emitted[i] || token.LogProbability > 0 {
			t.Fatalf("final position %d: %+v", i, token)
		}
	}
	if flat := post(`{"prompt":"aaaa","readout":true}`).Readout; flat == nil || flat.Visits != 4 || flat.Layers == nil || len(flat.Layers) != 0 {
		t.Fatalf("constant outputs should show no layers: %+v", flat)
	}
	requireStatus(t, serveTestRequest(newTestHandler(t, threeTokenStates()), http.MethodPost, "/analyze/states", body), http.StatusNotImplemented)
}
