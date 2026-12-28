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
	"overgo/internal/tokenizer"
)

// draftGenerator is a served model with a draft head of three tokens: a
// speculative turn reports two verify spans, one accepting two drafts and
// one accepting all three, and records the options it ran under.
//   - attached => the model was served with a draft, and its greedy turns speculate unless they say
type draftGenerator struct {
	*recipeInspectorGenerator
	ran      []modelapi.GenerateOptions
	attached bool
}

func (*draftGenerator) SpeculativeDraftTokens() int { return 3 }

func (*draftGenerator) SupportsPromptCache() bool { return true }

func (generator *draftGenerator) SpeculatesByDefault() bool { return generator.attached }

func (generator *draftGenerator) Generate(_ context.Context, _ string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	generator.ran = append(generator.ran, options)
	if options.SpeculativeDecode && options.OnDraftSpan != nil {
		options.OnDraftSpan(3, 2)
		options.OnDraftSpan(3, 3)
	}
	ids := slices.Clone(options.PromptTokenIDs)
	for index, word := range []string{"drafted ", "reply"} {
		ids = append(ids, tokenizer.TokenID(100+index))
		if err := options.OnToken(modelapi.TokenEvent{ID: tokenizer.TokenID(100 + index), Piece: word, Index: index}); err != nil {
			return ids, "", err
		}
	}
	return ids, "", nil
}

// TestSpeculativeDecodingDeclaredOption: the capability document offers
// speculative decoding, with its draft span, only when the served model
// declares a draft head and context shifting is off; a speculative turn runs
// greedily on the device, keeping the prompt cache, and reports its drafted
// and accepted tokens; a sampled turn speculates too, its window's rows
// drawn; a request without a draft head is refused with why; a turn that
// does not ask, greedy or sampled, takes the model's default.
func TestSpeculativeDecodingDeclaredOption(t *testing.T) {
	t.Parallel()
	offered := func(handler *Handler) *workspaceSpeculative {
		t.Helper()
		var manifest workspaceManifestResponse
		if err := json.Unmarshal(serveTestRequest(handler, http.MethodGet, "/workspace/manifest", "").Body.Bytes(), &manifest); err != nil || manifest.Model == nil {
			t.Fatalf("manifest = %+v, %v", manifest, err)
		}
		return manifest.Model.Speculative
	}
	turn := func(handler *Handler, temperature string) (int, string) {
		t.Helper()
		response := serveTestRequest(handler, http.MethodPost, "/v1/responses",
			`{"model":"`+testModelID+`","input":"hello","temperature":`+temperature+`,"max_output_tokens":4,"speculative":true}`)
		return response.Code, response.Body.String()
	}

	generator := &draftGenerator{recipeInspectorGenerator: responseRecipeGenerator(t, &fakeGenerator{})}
	handler := newTestHandlerWithRepository(t, generator)
	if declared := offered(handler); declared == nil || declared.DraftTokens != 3 {
		t.Fatalf("offered speculation = %+v", declared)
	}
	// The stored turn's inspection reports its drafted and accepted tokens.
	streamed := serveTestRequest(handler, http.MethodPost, "/v1/responses",
		`{"model":"`+testModelID+`","input":"hello","temperature":0,"max_output_tokens":4,"speculative":true,"stream":true,"store":true}`)
	if streamed.Code != http.StatusOK || !strings.Contains(streamed.Body.String(), `"draft_n":6,"draft_n_accepted":5`) {
		t.Fatalf("speculative turn = %d %s", streamed.Code, streamed.Body.String())
	}
	var inspected struct {
		Timings slotStatusTimings `json:"timings"`
	}
	inspection := serveTestRequest(handler, http.MethodGet, "/interactions/inspect?response=resp_1", "")
	if err := json.Unmarshal(inspection.Body.Bytes(), &inspected); inspection.Code != http.StatusOK || err != nil || inspected.Timings.DraftN != 6 || inspected.Timings.DraftNAccepted != 5 {
		t.Fatalf("inspection = %d %s", inspection.Code, inspection.Body.String())
	}
	ran := generator.ran[len(generator.ran)-1]
	if !ran.SpeculativeDecode || !ran.DeviceGreedy || !ran.CachePrompt || ran.PlainDecode {
		t.Fatalf("speculative options = speculative %v greedy %v cached %v plain %v", ran.SpeculativeDecode, ran.DeviceGreedy, ran.CachePrompt, ran.PlainDecode)
	}
	if code, body := turn(handler, "0.8"); code != http.StatusOK || !generator.ran[len(generator.ran)-1].SpeculativeDecode {
		t.Fatalf("a sampled speculative turn = %d %s", code, body)
	}
	// unasked runs a greedy or sampled turn that does not say whether it speculates, and returns its options.
	unasked := func(handler *Handler, generator *draftGenerator, temperature string) modelapi.GenerateOptions {
		t.Helper()
		response := serveTestRequest(handler, http.MethodPost, "/v1/responses",
			`{"model":"`+testModelID+`","input":"hello","temperature":`+temperature+`,"max_output_tokens":4}`)
		requireStatus(t, response, http.StatusOK)
		return generator.ran[len(generator.ran)-1]
	}
	if declared := offered(handler); declared.Default {
		t.Fatalf("a model's own draft head offered speculation by default: %+v", declared)
	}
	if ran := unasked(handler, generator, "0"); ran.SpeculativeDecode || !ran.PlainDecode {
		t.Fatalf("a greedy turn on a model's own draft head speculated: speculative %v plain %v", ran.SpeculativeDecode, ran.PlainDecode)
	}
	// A model served with a draft speculates a greedy turn that does not say, and decodes plainly one that declines.
	attached := &draftGenerator{recipeInspectorGenerator: responseRecipeGenerator(t, &fakeGenerator{}), attached: true}
	served := newTestHandlerWithRepository(t, attached)
	if declared := offered(served); declared == nil || !declared.Default {
		t.Fatalf("a model served with a draft offered %+v", declared)
	}
	if ran := unasked(served, attached, "0"); !ran.SpeculativeDecode || !ran.DeviceGreedy || ran.PlainDecode {
		t.Fatalf("a greedy turn on a served draft = speculative %v greedy %v plain %v", ran.SpeculativeDecode, ran.DeviceGreedy, ran.PlainDecode)
	}
	if ran := unasked(served, attached, "0.8"); !ran.SpeculativeDecode || ran.PlainDecode {
		t.Fatalf("a sampled turn on a served draft = speculative %v plain %v", ran.SpeculativeDecode, ran.PlainDecode)
	}
	declined := serveTestRequest(served, http.MethodPost, "/v1/responses",
		`{"model":"`+testModelID+`","input":"hello","temperature":0,"max_output_tokens":4,"speculative":false}`)
	if ran := attached.ran[len(attached.ran)-1]; declined.Code != http.StatusOK || ran.SpeculativeDecode || !ran.PlainDecode {
		t.Fatalf("a declining turn on a served draft = %d, speculative %v plain %v", declined.Code, ran.SpeculativeDecode, ran.PlainDecode)
	}

	plain := newTestHandler(t, &fakeGenerator{})
	if declared := offered(plain); declared != nil {
		t.Fatalf("a model without a draft head offered %+v", declared)
	}
	if code, body := turn(plain, "0"); code != http.StatusBadRequest || !strings.Contains(body, "declares a draft head") {
		t.Fatalf("a speculative turn without a draft head = %d %s", code, body)
	}
	shifting := newTestHandler(t, &draftGenerator{recipeInspectorGenerator: responseRecipeGenerator(t, &fakeGenerator{})})
	shifting.config.ContextShift = true
	if declared := offered(shifting); declared != nil {
		t.Fatalf("context shifting offered %+v", declared)
	}
}

type loopGenerator struct{ *draftGenerator }

func (*loopGenerator) LoopProfile() modelapi.LoopProfile {
	return modelapi.LoopProfile{Default: 3, Maximum: 4, Cache: "per_loop"}
}

// TestRequestOptionsResolveInOnePlace checks the actual runner options and
// refusals on each route. Defaults must agree with explicit overrides.
func TestRequestOptionsResolveInOnePlace(t *testing.T) {
	t.Parallel()
	for _, route := range []struct{ path, body string }{
		{"/completion", `{"prompt":"hello","n_predict":2`},
		{"/v1/completions", `{"model":"` + testModelID + `","prompt":"hello","max_tokens":2`},
		{"/v1/messages", `{"model":"` + testModelID + `","messages":[{"role":"user","content":"hello"}],"max_tokens":2`},
	} {
		request := func(t *testing.T, h *Handler, fields, reason string) {
			t.Helper()
			response := serveTestRequest(h, http.MethodPost, route.path, route.body+fields+"}")
			if reason == "" {
				requireStatus(t, response, http.StatusOK)
				return
			}
			if response.Code != http.StatusBadRequest || !strings.Contains(response.Body.String(), reason) {
				t.Fatalf("%s: expected refusal containing %q, got %d %s", route.path, reason, response.Code, response.Body.String())
			}
		}
		t.Run("loop-count"+route.path, func(t *testing.T) {
			g := &loopGenerator{&draftGenerator{recipeInspectorGenerator: responseRecipeGenerator(t, &fakeGenerator{})}}
			h := newTestHandler(t, g)
			request(t, h, `,"loop_count":0`, "positive")
			request(t, h, `,"loop_count":5`, "between 1 and 4")
			request(t, h, `,"loop_cache":"shared"`, "last_loop")
			request(t, newTestHandler(t, &fakeGenerator{}), `,"loop_count":1`, "no recurrent loop")
			for i, fields := range []string{"", `,"loop_count":2,"loop_cache":"last_loop"`, `,"loop_count":4`, `,"loop_cache":"last_loop"`, ""} {
				request(t, h, fields, "")
				if len(g.ran) != i+1 || g.ran[i].LoopCount != []uint32{3, 2, 4, 3, 3}[i] ||
					g.ran[i].LoopCache != []string{"per_loop", "last_loop", "per_loop", "last_loop", "per_loop"}[i] {
					t.Fatalf("incorrect loop schedule at %s turn %d", route.path, i)
				}
			}
		})
		t.Run("speculation"+route.path, func(t *testing.T) {
			g := &draftGenerator{recipeInspectorGenerator: responseRecipeGenerator(t, &fakeGenerator{}), attached: true}
			h := newTestHandler(t, g)
			for i, fields := range []string{"", `,"speculative":false`, `,"speculative":true`} {
				request(t, h, fields, "")
				if len(g.ran) != i+1 || g.ran[i].SpeculativeDecode != (i != 1) || g.ran[i].PlainDecode != (i == 1) {
					t.Fatalf("incorrect speculation at %s turn %d", route.path, i)
				}
			}
			request(t, newTestHandler(t, &fakeGenerator{}), `,"speculative":true`, "draft head")
		})
		t.Run("lora"+route.path, func(t *testing.T) {
			g := &fakeLoRAGenerator{fakeGenerator: &fakeGenerator{pieces: []string{"ok"}}, adapters: []modelapi.LoRAAdapterInfo{{ID: 0, Scale: 1}}}
			h := newTestHandler(t, g)
			request(t, h, `,"lora":[{"id":0,"scale":0.25}]`, "")
			if !g.loraConfigured || !slices.Equal(g.lora, []modelapi.LoRAScale{{ID: 0, Scale: 0.25}}) {
				t.Fatalf("%s: got LoRA %v", route.path, g.lora)
			}
			request(t, h, `,"lora":[{"id":1,"scale":1}]`, "not loaded")
		})
		t.Run("control"+route.path, func(t *testing.T) {
			h, g := controlServer(t)
			response := serveTestRequest(h, http.MethodPost, "/analyze/control-vector", `{"name":"tone","first":1,"last":2,"examples":[{"positive":"wide","negative":"a"}]}`)
			requireStatus(t, response, http.StatusOK)
			var item struct{ ID string }
			testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &item))
			field := `,"control_vector":{"id":"` + item.ID + `","mode":"project-pos","strength":0.5}`
			request(t, h, field, "")
			if g.selected == nil {
				t.Fatal("request control was dropped")
			}
			request(t, newTestHandler(t, &fakeGenerator{}), field, "cannot apply a control vector")
			h.host.draftTokens, h.host.speculatesByDefault = 3, true
			request(t, h, field, "cannot apply a control vector")
			request(t, h, field+`,"speculative":false`, "")
		})
	}
}
