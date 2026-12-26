package server

import (
	"context"
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
)

func TestAnalyzeModelReportsMeasuredStatistics(t *testing.T) {
	t.Parallel()
	handler := newTestHandler(t, &fakeGenerator{})
	response := serveTestRequest(handler, http.MethodGet, "/analyze/model", "")
	requireStatus(t, response, http.StatusOK)
	var result analyzeModelResponse
	if err := json.Unmarshal(response.Body.Bytes(), &result); err != nil {
		t.Fatalf("decode: %v body=%s", err, response.Body.String())
	}

	// Facts pass through from ModelProperties unchanged.
	if result.Model.Architecture != "qwen3" || result.Model.Parameters != 4000000000 {
		t.Fatalf("facts = %+v", result.Model)
	}

	// Derived values are exact ratios of the facts (embedding 2560, heads 32,
	// KV heads 8, blocks 36, params 4e9, size 4.2e9) — no fitting, no rounding
	// of a guessed quantity.
	if result.Derived.HeadDim == nil || *result.Derived.HeadDim != 80 {
		t.Fatalf("head_dim = %v, want 80", result.Derived.HeadDim)
	}
	if result.Derived.KVGroupSize == nil || *result.Derived.KVGroupSize != 4 {
		t.Fatalf("kv_group_size = %v, want 4", result.Derived.KVGroupSize)
	}
	if !result.Derived.GroupedQuery {
		t.Fatal("grouped_query = false, want true (32 != 8)")
	}
	if result.Derived.ParamsPerBlock == nil || *result.Derived.ParamsPerBlock != 4000000000/36 {
		t.Fatalf("params_per_block = %v", result.Derived.ParamsPerBlock)
	}
	if result.Derived.AvgBitsPerWeight == nil || *result.Derived.AvgBitsPerWeight != 8.4 {
		t.Fatalf("avg_bits_per_weight = %v, want 8.4", result.Derived.AvgBitsPerWeight)
	}
	if !slices.Contains(result.Capabilities, "rerank") {
		t.Fatalf("capabilities = %v, want rerank present", result.Capabilities)
	}
}

// deriveModelStatistics must omit ratios whose divisor is zero rather than
// fabricate a value — the distribution-free principle forbids guessing.
func TestAnalyzeModelOmitsRatiosWithZeroDivisor(t *testing.T) {
	t.Parallel()
	handler := newTestHandler(t, &zeroDivisorGenerator{})
	response := serveTestRequest(handler, http.MethodGet, "/analyze/model", "")
	requireStatus(t, response, http.StatusOK)
	body := response.Body.String()
	for _, absent := range []string{"head_dim", "kv_group_size", "params_per_block", "avg_bits_per_weight"} {
		if strings.Contains(body, absent) {
			t.Fatalf("expected %q omitted, body=%s", absent, body)
		}
	}
	var result analyzeModelResponse
	if err := json.Unmarshal(response.Body.Bytes(), &result); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if result.Derived.GroupedQuery {
		t.Fatal("grouped_query should be false when KV head count is zero")
	}
}

type templateModel struct {
	modelapi.Generator
	modelapi.ChatTemplate
	modelPropertiesAPI
	runtimePolicyProvider
	tokenizationAPI
}

type textEmbeddings struct{ templateModel }

func (textEmbeddings) EmbedAdvanced(ctx context.Context, text string, options modelapi.EmbeddingOptions) (modelapi.EmbeddingResult, error) {
	return fakeAdvancedEmbedding(ctx, len(text), options)
}

type declinedStates struct{ *statesGenerator }

func (declinedStates) SupportsHiddenStateCapture() bool { return false }

func TestOptionalModelCapabilities(t *testing.T) {
	t.Parallel()
	check := func(model modelapi.Generator, want analyzeCapabilities, capabilities ...string) *Handler {
		t.Helper()
		handler := newTestHandler(t, model)
		response := serveTestRequest(handler, http.MethodGet, "/analyze/model", "")
		requireStatus(t, response, http.StatusOK)
		var result analyzeModelResponse
		testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
		want.Logits, want.Tensors = true, true
		if result.Analysis != want || !slices.Equal(result.Capabilities, capabilities) {
			t.Errorf("%T reports %+v %v, want %+v %v", model, result.Analysis, result.Capabilities, want, capabilities)
		}
		return handler
	}
	full := []string{"completion", "embedding", "rerank"}
	check(newVocabGenerator(), analyzeCapabilities{Vocabulary: true}, full...)
	check(&admittedGenerator{newParkingGenerator()}, analyzeCapabilities{HiddenStates: true, Attention: true}, full...)
	disabled := check(declinedStates{threeTokenStates()}, analyzeCapabilities{}, full...)
	requireStatus(t, serveTestRequest(disabled, http.MethodPost, "/analyze/states", `{"prompt":"hi"}`), http.StatusNotImplemented)

	fake := &fakeGenerator{}
	template := templateModel{fake, fake, fake, fake, fake}
	plain := check(template, analyzeCapabilities{}, "completion")
	list := serveTestRequest(plain, http.MethodGet, "/models", "")
	if !strings.Contains(list.Body.String(), `"capabilities":["completion"]`) {
		t.Errorf("template-only model = %s", list.Body)
	}
	requireStatus(t, serveTestRequest(plain, http.MethodPost, "/apply-template", `{"messages":[{"role":"user","content":"hi"}]}`), http.StatusOK)
	if !fake.chatOptions.AddGenerationPrompt || !fake.chatOptions.EnableThinking {
		t.Errorf("template defaults = %+v", fake.chatOptions)
	}
	requireStatus(t, serveTestRequest(plain, http.MethodPost, "/v1/embeddings", `{"input":"hi"}`), http.StatusNotImplemented)
	text := check(textEmbeddings{template}, analyzeCapabilities{}, "completion", "embedding")
	requireStatus(t, serveTestRequest(text, http.MethodPost, "/embedding", `{"input":"hi","pooling":"none"}`), http.StatusOK)
	requireStatus(t, serveTestRequest(text, http.MethodPost, "/v1/embeddings", `{"input":[1,2]}`), http.StatusNotImplemented)
}

// zeroDivisorGenerator: a model whose head/block/parameter counts are all zero,
// so every derived ratio must be omitted.
type zeroDivisorGenerator struct {
	fakeGenerator
}

func (g *zeroDivisorGenerator) ModelProperties() modelapi.ModelProperties {
	return modelapi.ModelProperties{}
}
