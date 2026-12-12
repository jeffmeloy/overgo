package server

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"runtime"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/operation"
	"overgo/internal/sequencescore"
	"overgo/internal/tensor/reference"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// admittedGenerator is the parking fake model with every resident operation the server starts besides generation:
// each is a step of the trail, and fails once recorded, since what the test reads is whether and when it ran.
type admittedGenerator struct {
	*parkingGenerator
}

var errAdmittedStep = errors.New("fixture: the resident operation ran")

func (generator *admittedGenerator) ran(name string) error {
	generator.step(name)
	return errAdmittedStep
}

func (*admittedGenerator) AttentionCaptureLayers() []int32 { return []int32{0} }

func (generator *admittedGenerator) ExtractAttention(context.Context, []tokenizer.TokenID, int32) (inference.AttentionCapture, error) {
	return inference.AttentionCapture{}, generator.ran("attention")
}

func (generator *admittedGenerator) ExtractLayerInputs(context.Context, []tokenizer.TokenID, []int32) (reference.Value, error) {
	return reference.Value{}, generator.ran("states")
}

func (*admittedGenerator) LoRAAdapters() []inference.LoRAAdapterInfo { return nil }

func (generator *admittedGenerator) SetLoRAScales(context.Context, []inference.LoRAScale) error {
	return generator.ran("lora")
}

func (generator *admittedGenerator) Embed(context.Context, string) ([]float32, int, error) {
	return nil, 0, generator.ran("embed")
}

func (generator *admittedGenerator) RankPair(context.Context, string, string) (inference.RankResult, error) {
	return inference.RankResult{}, generator.ran("rank")
}

func (generator *admittedGenerator) ScoreContinuations(context.Context, string, []string) ([]sequencescore.Score, error) {
	return nil, generator.ran("evaluate")
}

// admittedEvaluation is an evaluation workspace whose run puts one case to the runtime it is given.
type admittedEvaluation struct {
	*evaluationWorkspaceFixture
}

func (workspace admittedEvaluation) ExecuteEvaluation(ctx context.Context, runtime evaluation.Runtime, _ artifact.ID, _ []artifact.ID, _ operation.Reporter) (operation.Completion, error) {
	_, err := runtime.ScoreContinuations(ctx, "case", []string{"A"})
	return operation.Completion{}, err
}

// continuousParkingGenerator is the admitted fake under continuous generation: what requests run on is the
// ContinuousGenerator it makes, not the model.
type continuousParkingGenerator struct {
	*admittedGenerator
}

func (*continuousParkingGenerator) NewContinuousGenerator(inference.ContinuousGeneratorOptions) (*inference.ContinuousGenerator, error) {
	return &inference.ContinuousGenerator{}, nil
}

// residentOperation is one way the server starts a computation or a change on the served model: answered serves it
// under ctx and answers once it ends, and step is what the model records when it runs.
type residentOperation struct {
	step     string
	answered func(t *testing.T, handler *Handler, ctx context.Context) <-chan string
}

// requested is a resident operation a request starts.
func requested(step, method, path, body string) residentOperation {
	return residentOperation{step: step, answered: func(_ *testing.T, handler *Handler, ctx context.Context) <-chan string {
		answer := make(chan string, 1)
		go func() {
			response := httptest.NewRecorder()
			handler.ServeHTTP(response, httptest.NewRequestWithContext(ctx, method, path, strings.NewReader(body)))
			answer <- http.StatusText(response.Code) + ": " + response.Body.String()
		}()
		return answer
	}}
}

// TestEveryResidentOperationTakesAnAdmission: h.sessions is the one admission and parking owner of the served model.
// With the model parked for a device training run, each resident computation or change the server starts (attention
// and state analysis, adapter scales, embeddings, ranking and an evaluation run) waits for the model's admission and
// runs nothing on it: cancelled while it waits, it never reaches the model. Once the model is restored each reaches it
// through its lease. Under continuous generation (MaxConcurrent > 1) the park acts on what requests run on, the
// ContinuousGenerator, which parks (an empty one here, whose release fails the run), and the model under it is never
// released from beneath the requests' batch.
func TestEveryResidentOperationTakesAnAdmission(t *testing.T) {
	t.Parallel()
	modelID := testutil.ArtifactID(t, artifact.KindModel, "resident admission model")
	plan := testutil.ArtifactID(t, artifact.KindProfile, "resident admission plan")
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "resident admission recipe")
	evaluations := admittedEvaluation{&evaluationWorkspaceFixture{capability: evaluationCapability{
		Model: modelID, Recipe: recipeID, Suite: evaluation.SuiteDescriptor{Plan: plan},
	}}}
	analysis := AnalysisPolicy{TensorSamples: 1, TensorReadBytes: 1, StatePositions: 4, MDSIterations: 1, MDSTolerance: 1}
	configure := func(config *Config) { config.Evaluation, config.Analysis = evaluations, analysis }
	operations := []residentOperation{
		requested("attention", http.MethodPost, "/analyze/attention", `{"prompt":"hi","layer":0}`),
		requested("states", http.MethodPost, "/analyze/states", `{"prompt":"hi","layer":0}`),
		requested("lora", http.MethodPost, "/lora-adapters", `[{"id":0,"scale":1}]`),
		requested("embed", http.MethodPost, "/v1/embeddings", `{"input":"hi"}`),
		requested("rank", http.MethodPost, "/v1/rerank", `{"query":"q","documents":["d"]}`),
		{step: "evaluate", answered: func(t *testing.T, handler *Handler, ctx context.Context) <-chan string {
			submitted := serveTestRequest(handler, http.MethodPost, "/evaluations/run", mustJSON(t, evaluationRunRequest{Model: modelID, Plans: []artifact.ID{plan}}))
			var submission workflowResponse
			if submitted.Code != http.StatusAccepted || json.Unmarshal(submitted.Body.Bytes(), &submission) != nil {
				t.Fatalf("evaluation run: status=%d body=%s, want it accepted", submitted.Code, submitted.Body.String())
			}
			answer := make(chan string, 1)
			go func() {
				<-ctx.Done()
				handler.operations.Cancel(submission.Operation)
			}()
			go func() {
				status := settled(t, handler, submission.Operation)
				answer <- string(status.State) + ": " + status.Failure
			}()
			return answer
		}},
	}

	generator := &admittedGenerator{&parkingGenerator{memoryOwnersGenerator: &memoryOwnersGenerator{fakeGenerator: &fakeGenerator{}, memory: testDeviceMemory()}}}
	fixture := newResidentFitFixture(t, generator, configure)
	handler := fixture.handler
	started, through := make(chan struct{}), make(chan struct{})
	fixture.workspace.during = func(context.Context) error {
		close(started)
		<-through
		return nil
	}
	code, body, run := fixture.post(t, "/training/run", fixture.measured, "")
	if code != http.StatusAccepted {
		t.Fatalf("a 6 GiB run beside 10 GiB free: status=%d body=%s, want it accepted with the served model parked", code, body)
	}
	<-started
	if steps := generator.trail(); !slices.Equal(steps, []string{"release"}) {
		t.Fatalf("the served model took the steps %v before the run, want its release", steps)
	}
	for _, resident := range operations {
		ctx, cancel := context.WithCancel(t.Context())
		answer := resident.answered(t, handler, ctx)
		// The operation shows waiting in the director's snapshot once its goroutine has yielded; the scheduler, not a
		// clock, paces the look, and an answer before it is read at once.
		var early string
		for early == "" && handler.sessions.Snapshot().Waiting == 0 {
			select {
			case early = <-answer:
			default:
				runtime.Gosched()
			}
		}
		cancel()
		if early == "" {
			early = <-answer
		}
		if steps := generator.trail(); len(steps) != 0 {
			t.Errorf("%s with the served model parked took the steps %v (answered %s), want it to wait for the model's admission", resident.step, steps, early)
		}
	}
	close(through)
	if status := settled(t, handler, run); status.State != operation.StateCompleted {
		t.Fatalf("the parked run ended %s (%s), want it completed", status.State, status.Failure)
	}
	if steps := generator.trail(); !slices.Equal(steps, []string{"restore"}) {
		t.Fatalf("after the run the served model took the steps %v, want its restore and nothing that waited", steps)
	}
	for _, resident := range operations {
		answered := <-resident.answered(t, handler, t.Context())
		if steps := generator.trail(); !slices.Equal(steps, []string{resident.step}) {
			t.Errorf("%s on the served model took the steps %v (answered %s), want it to reach the model through its lease", resident.step, steps, answered)
		}
	}

	continuous := &continuousParkingGenerator{&admittedGenerator{&parkingGenerator{memoryOwnersGenerator: &memoryOwnersGenerator{fakeGenerator: &fakeGenerator{}, memory: testDeviceMemory()}}}}
	served := newResidentFitFixture(t, continuous, configure, func(config *Config) { config.MaxConcurrent = 2 })
	code, body, run = served.post(t, "/training/run", served.measured, "")
	if code != http.StatusAccepted {
		t.Fatalf("a run that fits only alone beside continuous generation: status=%d body=%s, want it accepted with the generator parked", code, body)
	}
	if status := settled(t, served.handler, run); status.State != operation.StateFailed || !strings.Contains(status.Failure, "continuous generator") {
		t.Fatalf("the run beside an empty continuous generator ended %s (%s), want it failed by the generator's release", status.State, status.Failure)
	}
	if steps := continuous.trail(); len(steps) != 0 {
		t.Fatalf("a run beside continuous generation took the steps %v on the model under it, want the park to act on the generator", steps)
	}
}
