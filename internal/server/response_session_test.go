package server

import (
	"cmp"
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// stoppingRunner: a real runner whose next armed generation blocks after its
// stopAt-th token until the request is cancelled, as a reader's Stop does.
type stoppingRunner struct {
	*inference.Runner
	stopAt  int
	armed   atomic.Bool
	reached chan struct{}
}

func (runner *stoppingRunner) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	if !runner.armed.CompareAndSwap(true, false) {
		return runner.Runner.Generate(ctx, prompt, options)
	}
	delivered, onToken := 0, options.OnToken
	options.OnToken = func(event modelapi.TokenEvent) error {
		if onToken != nil {
			if err := onToken(event); err != nil {
				return err
			}
		}
		if delivered++; delivered == runner.stopAt {
			close(runner.reached)
			<-ctx.Done()
			return context.Cause(ctx)
		}
		return nil
	}
	return runner.Runner.Generate(ctx, prompt, options)
}

// joinedMessagesTemplate is a chat template that joins the messages' text.
const joinedMessagesTemplate = "{% for m in messages %}{{ m.content }}{% endfor %}"

// openSessionRunner serves the hermetic model on the host path with a chat
// template that joins the messages' text, with any adapters loaded.
func openSessionRunner(t *testing.T, contextLength uint32, adapters ...inference.LoRAConfig) *inference.Runner {
	t.Helper()
	return openTemplateRunner(t, contextLength, joinedMessagesTemplate, adapters...)
}

// resolveHermeticGGUFWithPolicy moves a generated GGUF into a fresh test data
// root's models directory, publishes its active serving recipe, and resolves it.
func resolveHermeticGGUFWithPolicy(t *testing.T, src string, placement recipe.Placement, session modelrecipe.DecodeSessionPolicy, residency recipe.ResidencyPolicy) modelrecipe.LoadedProgram {
	t.Helper()
	roots, store := overgodbtest.DataRoot(t)
	path := filepath.Join(roots.Models, filepath.Base(src))
	testcheck.NoError(t, os.Rename(src, path))
	testcheck.NoError(t, servingtest.PublishActiveGGUFWithPolicy(t.Context(), store, path, placement, session, residency))
	return testcheck.Must(modelrecipe.ResolveActiveGGUF(t.Context(), store, path, nil))(t)
}

// openTemplateRunner serves the hermetic model on the host path with the
// chat template and any adapters loaded.
func openTemplateRunner(t *testing.T, contextLength uint32, template string, adapters ...inference.LoRAConfig) *inference.Runner {
	t.Helper()
	path := testutil.HermeticLlamaGGUFWith(t, contextLength,
		testutil.GGUFScalar("tokenizer.chat_template", gguf.ValueTypeString, template))
	loaded := resolveHermeticGGUFWithPolicy(t, path, recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyHostReference)
	runner := testcheck.Must(inference.OpenWithProgram(t.Context(), &loaded, inference.OpenOptions{LoRAAdapters: adapters}))(t)
	t.Cleanup(func() { _ = runner.Close() })
	return runner
}

// TestContinuationRestoresSamplerState: a seeded stochastic turn under a
// grammar it is partway through, stopped after three tokens, keeps its token
// context and sampler state, and continuing it produces the tokens and text
// of the uninterrupted turn while recomputing one token; a continuation that
// asks another sampler, that another model serves, or whose turn kept no
// sampler state, is refused with why.
func TestContinuationRestoresSamplerState(t *testing.T) {
	t.Parallel()
	_, store := overgodbtest.DataRoot(t)
	runner := &stoppingRunner{Runner: openSessionRunner(t, 64), stopAt: 3, reached: make(chan struct{})}
	handler := newTestHandlerForRepository(t, store, runner)
	post := func(target *Handler, body map[string]any) (int, map[string]any) {
		t.Helper()
		body["model"] = testModelID
		data := testcheck.Must(json.Marshal(body))(t)
		response := serveTestRequest(target, http.MethodPost, "/v1/responses", string(data))
		var decoded map[string]any
		_ = json.Unmarshal(response.Body.Bytes(), &decoded)
		return response.Code, decoded
	}
	stored := func(id string) (runrecord.InteractionContext, string) {
		t.Helper()
		interaction, found, err := runrecord.ResolveInteraction(t.Context(), store, id)
		if err != nil || !found || !interaction.Context.Valid() {
			t.Fatalf("interaction %s = %+v found=%v err=%v", id, interaction, found, err)
		}
		tokens := testcheck.Must(runrecord.RequireInteractionContext(t.Context(), store, interaction.Context))(t)
		transcript := testcheck.Must(runrecord.RequireInteractionTranscript(t.Context(), store, interaction.Message))(t)
		return tokens, transcript.Messages[len(transcript.Messages)-1].Content
	}
	// A fresh grammar would begin again with "ab"; only the turn's own state
	// lets the continuation keep drawing c and d.
	turn := map[string]any{"input": "ab", "temperature": 1, "seed": 3, "grammar": `root ::= "a" "b" [cd]+`,
		"ignore_eos": true, "max_output_tokens": 8, "store": true}

	// The uninterrupted turn reaches its output limit and keeps its context.
	code, reference := post(handler, maps.Clone(turn))
	if code != http.StatusOK || reference["status"] != "incomplete" {
		t.Fatalf("reference status=%d %v", code, reference)
	}
	referenceTokens, referenceText := stored(reference["id"].(string))

	// The same turn, stopped after three tokens.
	runner.armed.Store(true)
	streamed := make(chan struct{})
	go func() {
		defer close(streamed)
		stopped := maps.Clone(turn)
		stopped["stream"], stopped["model"] = true, testModelID
		data, _ := json.Marshal(stopped)
		serveTestRequest(handler, http.MethodPost, "/v1/responses", string(data))
	}()
	<-runner.reached
	stoppedID := runningResponse(t, handler)
	if cancelled := serveTestRequest(handler, http.MethodPost, "/interactions/cancel",
		`{"response":"`+stoppedID+`","model":"`+testModelID+`"}`); cancelled.Code != http.StatusOK {
		t.Fatalf("cancel status=%d body=%s", cancelled.Code, cancelled.Body.String())
	}
	<-streamed
	stoppedTokens, stoppedText := stored(stoppedID)
	if len(stoppedTokens.Tokens) != len(referenceTokens.Tokens)-5 || !strings.HasPrefix(referenceText, stoppedText) {
		t.Fatalf("stopped %v %q of reference %v %q", stoppedTokens.Tokens, stoppedText, referenceTokens.Tokens, referenceText)
	}

	// A continuation asking another sampler is refused with both.
	code, refused := post(handler, map[string]any{"previous_response_id": stoppedID, "continue": true, "temperature": 0.7})
	if code != http.StatusConflict || !strings.Contains(refused["error"].(map[string]any)["message"].(string), "sampled with") {
		t.Fatalf("sampler mismatch status=%d %v", code, refused)
	}
	// A server serving another model refuses the session, naming both models.
	other := newTestHandlerForRepository(t, store, openSessionRunner(t, 128))
	code, refused = post(other, map[string]any{"previous_response_id": stoppedID, "continue": true})
	if code != http.StatusConflict || !strings.Contains(refused["error"].(map[string]any)["message"].(string), "was generated by model") {
		t.Fatalf("model mismatch status=%d %v", code, refused)
	}

	// Continued, it is the uninterrupted turn, with one token recomputed.
	code, continued := post(handler, map[string]any{"previous_response_id": stoppedID, "continue": true, "max_output_tokens": 5})
	if code != http.StatusOK {
		t.Fatalf("continue status=%d %v", code, continued)
	}
	usage := continued["usage"].(map[string]any)
	cached := usage["input_tokens_details"].(map[string]any)["cached_tokens"].(float64)
	if input := usage["input_tokens"].(float64); cached != input-1 || int(input) != len(stoppedTokens.Tokens) {
		t.Fatalf("continuation usage %v: re-evaluated its context of %d tokens", usage, len(stoppedTokens.Tokens))
	}
	continuedTokens, continuedText := stored(continued["id"].(string))
	if !slices.Equal(continuedTokens.Tokens, referenceTokens.Tokens) || continuedText != referenceText {
		t.Fatalf("continued %v %q, uninterrupted %v %q", continuedTokens.Tokens, continuedText, referenceTokens.Tokens, referenceText)
	}
	// Continued as the page does, stored and streamed, a page that follows
	// the turn while the server still holds it replays the whole reply, the
	// stopped partial included, as the stored message reads.
	replayed := func(body string) (id, text string) {
		for line := range strings.Lines(body) {
			var event struct {
				Type, Delta string
				Response    struct{ ID string }
			}
			if data, found := strings.CutPrefix(strings.TrimSpace(line), "data: "); found && json.Unmarshal([]byte(data), &event) == nil {
				id = cmp.Or(id, event.Response.ID)
				if event.Type == "response.output_text.delta" {
					text += event.Delta
				}
			}
		}
		return id, text
	}
	streamedContinuation := serveTestRequest(handler, http.MethodPost, "/v1/responses",
		`{"model":"`+testModelID+`","previous_response_id":"`+stoppedID+`","continue":true,"max_output_tokens":5,"stream":true,"store":true}`)
	continuationID, _ := replayed(streamedContinuation.Body.String())
	followed := serveTestRequest(handler, http.MethodGet, "/interactions/follow?model="+testModelID+"&response="+continuationID, "")
	if _, text := replayed(followed.Body.String()); followed.Code != http.StatusOK || text != referenceText {
		t.Fatalf("following the continued turn %s replayed %q (status %d), want the whole reply %q", continuationID, text, followed.Code, referenceText)
	}

	// The same stopped turn kept without its sampler state is refused, not
	// restarted from its parameters.
	var parameters continuationParameters
	if err := json.Unmarshal(stoppedTokens.Sampling, &parameters); err != nil || len(parameters.State) == 0 {
		t.Fatalf("stopped turn kept sampling %s (%v), want its sampler state", stoppedTokens.Sampling, err)
	}
	parameters.State = nil
	stateless := testcheck.Must(json.Marshal(parameters))(t)
	interaction, _, err := runrecord.ResolveInteraction(t.Context(), store, stoppedID)
	testcheck.NoError(t, err)
	transcript := testcheck.Must(runrecord.RequireInteractionTranscript(t.Context(), store, interaction.Message))(t)
	kept := turnRecord{context: &runrecord.InteractionContext{Tokens: stoppedTokens.Tokens, Sampling: stateless, Held: stoppedTokens.Held}}
	testcheck.NoError(t, handler.publishResponseInteraction(t.Context(), "resp_stateless", interaction.Parent,
		responseMessages(transcript.Messages), runrecord.OutcomeCancelled, "", kept))
	code, refused = post(handler, map[string]any{"previous_response_id": "resp_stateless", "continue": true, "max_output_tokens": 5})
	if code != http.StatusConflict || !strings.Contains(refused["error"].(map[string]any)["message"].(string), "cannot resume its sampler") {
		t.Fatalf("stateless continuation status=%d %v", code, refused)
	}
}

// runningResponse names the one response the handler is still generating.
func runningResponse(t *testing.T, handler *Handler) string {
	t.Helper()
	handler.inflight.mu.Lock()
	defer handler.inflight.mu.Unlock()
	for id, turn := range handler.inflight.turns {
		if _, done, _, _, _ := turn.snapshot(); !done {
			return id
		}
	}
	t.Fatal("no response is generating")
	return ""
}
