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
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/inference"
	"overgo/internal/operation"
	"overgo/internal/tokenizer"
)

// parkingGenerator serves the fake model on a device whose memory the test sets, and parks: its release gives the
// device the bytes its owners held, and its restore takes the device back as the model held it. Each release, restore
// and request to the model is a step of its trail.
type parkingGenerator struct {
	*memoryOwnersGenerator
	trailMu sync.Mutex
	steps   []string
	// served is the device as the model held it before its release.
	served inference.DeviceMemory
}

func (generator *parkingGenerator) step(name string) {
	generator.trailMu.Lock()
	generator.steps = append(generator.steps, name)
	generator.trailMu.Unlock()
}

// trail answers the steps since it was last asked.
func (generator *parkingGenerator) trail() []string {
	generator.trailMu.Lock()
	defer generator.trailMu.Unlock()
	steps := generator.steps
	generator.steps = nil
	return steps
}

func (generator *parkingGenerator) ReleaseDevice(ctx context.Context) (func(context.Context) error, error) {
	memory, err := generator.DeviceMemory(ctx)
	if err != nil {
		return nil, err
	}
	generator.step("release")
	generator.trailMu.Lock()
	generator.served = memory
	released := inference.DeviceMemory{TotalBytes: memory.TotalBytes, FreeBytes: memory.FreeBytes}
	generator.trailMu.Unlock()
	for _, owner := range memory.Owners {
		released.FreeBytes += owner.Bytes
	}
	generator.set(released)
	return generator.restoreDevice, nil
}

func (generator *parkingGenerator) restoreDevice(context.Context) error {
	generator.step("restore")
	generator.trailMu.Lock()
	served := generator.served
	generator.trailMu.Unlock()
	generator.set(served)
	return nil
}

func (generator *parkingGenerator) Generate(ctx context.Context, prompt string, options inference.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	generator.step("generate")
	return generator.memoryOwnersGenerator.Generate(ctx, prompt, options)
}

// parkedFor is what /health says the served model is parked for, empty while it serves.
func parkedFor(t *testing.T, handler *Handler) string {
	t.Helper()
	response := serveTestRequest(handler, http.MethodGet, "/health", "")
	var health struct {
		Parked string `json:"parked"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &health); err != nil || response.Code != http.StatusOK {
		t.Fatalf("health: status=%d body=%s (%v)", response.Code, response.Body.String(), err)
	}
	return health.Parked
}

// settled waits for the operation to end and answers its status.
func settled(t *testing.T, handler *Handler, id artifact.ID) operation.Status {
	t.Helper()
	waited := serveTestRequest(handler, http.MethodGet, "/operations/wait?id="+id.String(), "")
	var status operation.Status
	if err := json.Unmarshal(waited.Body.Bytes(), &status); err != nil || waited.Code != http.StatusOK {
		t.Fatalf("wait for %s: status=%d body=%s (%v)", id, waited.Code, waited.Body.String(), err)
	}
	return status
}

// parkedModelRequest is a request to the served model.
const parkedModelRequest = `{"prompt":"hi","n_predict":1}`

// TestARunThatFitsAloneParksTheServedModel: a device training run whose measured peak of 6 GiB needs 10.9 GiB free,
// beside a served model that holds 12 GiB with 10 GiB free, fits only with the model's memory released. Where the
// served model can be parked the run is admitted: the model's memory is released before the run starts, /health says
// what the model is parked for, and a request to the model made meanwhile waits for it, neither refused nor answered,
// and is answered by it once the run has ended and the model is back. A run that fails, or is cancelled, restores the
// model too, and the model serves again after it. A run that fits beside the model
// runs without parking it, and one that fits neither way is refused at once with its numbers and parks nothing.
func TestARunThatFitsAloneParksTheServedModel(t *testing.T) {
	t.Parallel()
	generator := &parkingGenerator{memoryOwnersGenerator: &memoryOwnersGenerator{fakeGenerator: &fakeGenerator{}, memory: testDeviceMemory()}}
	fixture := newResidentFitFixture(t, generator)
	handler := fixture.handler
	roomy := testDeviceMemory()
	roomy.FreeBytes = 20 * gibibyte

	generator.set(roomy)
	fixture.admitted(t, fixture.measured, "", "a 6 GiB run at 20 GiB free beside the served model")
	if steps := generator.trail(); len(steps) != 0 {
		t.Fatalf("a run that fits beside the served model took the steps %v, want the model left serving", steps)
	}

	// The run's first act reports the device it found and waits for the test's verdict on how it ends.
	started := make(chan inference.DeviceMemory, 1)
	verdict := make(chan error)
	fixture.workspace.during = func(ctx context.Context) error {
		memory, err := generator.DeviceMemory(ctx)
		if err != nil {
			return err
		}
		started <- memory
		select {
		case err := <-verdict:
			return err
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	park := func(why string) artifact.ID {
		t.Helper()
		generator.set(testDeviceMemory())
		code, body, id := fixture.post(t, "/training/run", fixture.measured, "")
		if code != http.StatusAccepted {
			t.Fatalf("%s: status=%d body=%s, want the run accepted with the served model parked for it", why, code, body)
		}
		if memory := <-started; memory.FreeBytes < residentFitNeed || len(memory.Owners) != 0 {
			t.Fatalf("%s: the run started with %d bytes free and the served model holding %v, want the model's memory released first and %d free",
				why, memory.FreeBytes, memory.Owners, residentFitNeed)
		}
		if steps := generator.trail(); !slices.Equal(steps, []string{"release"}) {
			t.Fatalf("%s: the served model took the steps %v before the run, want its release", why, steps)
		}
		if parked := parkedFor(t, handler); parked != "training run" {
			t.Fatalf("%s: /health says the served model is parked for %q, want for the training run", why, parked)
		}
		return id
	}
	serves := func(why string) {
		t.Helper()
		if parked := parkedFor(t, handler); parked != "" {
			t.Fatalf("%s: /health says the served model is still parked for %q", why, parked)
		}
		if response := serveTestRequest(handler, http.MethodPost, "/completion", parkedModelRequest); response.Code != http.StatusOK {
			t.Fatalf("%s: a request to the served model: status=%d body=%s, want it answered", why, response.Code, response.Body.String())
		}
		if steps := generator.trail(); !slices.Equal(steps, []string{"generate"}) {
			t.Fatalf("%s: the served model took the steps %v for a request, want it to generate", why, steps)
		}
	}

	id := park("a 6 GiB run beside 10 GiB free")
	answered := make(chan *httptest.ResponseRecorder, 1)
	go func() { answered <- serveTestRequest(handler, http.MethodPost, "/completion", parkedModelRequest) }()
	// The request shows waiting in the director's snapshot once its goroutine has yielded; the scheduler, not a clock,
	// paces the look, and an answer before it fails at once.
	for handler.sessions.Snapshot().Waiting == 0 {
		select {
		case response := <-answered:
			t.Fatalf("a request to the parked model was answered (status=%d body=%s), want it to wait for the model", response.Code, response.Body.String())
		default:
			runtime.Gosched()
		}
	}
	verdict <- nil
	if status := settled(t, handler, id); status.State != operation.StateCompleted {
		t.Fatalf("the parked run ended %s (%s), want it completed", status.State, status.Failure)
	}
	if response := <-answered; response.Code != http.StatusOK {
		t.Fatalf("the request made while the model was parked: status=%d body=%s, want it answered once the model is back", response.Code, response.Body.String())
	}
	if steps := generator.trail(); !slices.Equal(steps, []string{"restore", "generate"}) {
		t.Fatalf("after the run the served model took the steps %v, want its restore and then the waiting request", steps)
	}
	serves("after a parked run")

	id = park("a run that fails")
	verdict <- errors.New("fixture: the run failed")
	if status := settled(t, handler, id); status.State != operation.StateFailed {
		t.Fatalf("the failing run ended %s, want it failed", status.State)
	}
	if steps := generator.trail(); !slices.Equal(steps, []string{"restore"}) {
		t.Fatalf("after the failed run the served model took the steps %v, want its restore", steps)
	}
	serves("after a failed parked run")

	id = park("a run that is cancelled")
	if !handler.operations.Cancel(id) {
		t.Fatalf("the parked run %s could not be cancelled", id)
	}
	if status := settled(t, handler, id); status.State != operation.StateCancelled {
		t.Fatalf("the cancelled run ended %s (%s), want it cancelled", status.State, status.Failure)
	}
	if steps := generator.trail(); !slices.Equal(steps, []string{"restore"}) {
		t.Fatalf("after the cancelled run the served model took the steps %v, want its restore", steps)
	}
	serves("after a cancelled parked run")

	// A device another process fills: 1 GiB free and no served bytes to release.
	generator.set(inference.DeviceMemory{TotalBytes: 24 * gibibyte, FreeBytes: 1 * gibibyte})
	fixture.refused(t, "", 1*gibibyte, "would not fit either", "a 6 GiB run that fits neither way")
	if steps := generator.trail(); len(steps) != 0 {
		t.Fatalf("a run that fits neither way took the steps %v, want the model left serving", steps)
	}
	if strings.Contains(parkedFor(t, handler), "run") {
		t.Fatal("a refused run left the served model parked")
	}
}

// TestARunSubmittedWhileTheModelIsParkedIsRefused: while the served model is parked for a device training run, the
// card cannot be read through it, so a second device run can be weighed against nothing: one with a measured peak and
// one no session measured are each refused at once as runs that cannot be weighed, and neither runs. The parked run
// ends as it would alone, and the model serves after it.
func TestARunSubmittedWhileTheModelIsParkedIsRefused(t *testing.T) {
	t.Parallel()
	generator := &parkingGenerator{memoryOwnersGenerator: &memoryOwnersGenerator{fakeGenerator: &fakeGenerator{}, memory: testDeviceMemory()}}
	fixture := newResidentFitFixture(t, generator)
	handler := fixture.handler
	started := make(chan struct{}, 1)
	verdict := make(chan error)
	fixture.workspace.during = func(ctx context.Context) error {
		started <- struct{}{}
		select {
		case err := <-verdict:
			return err
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	code, body, id := fixture.post(t, "/training/run", fixture.measured, "")
	if code != http.StatusAccepted {
		t.Fatalf("the first run: status=%d body=%s, want it accepted with the served model parked for it", code, body)
	}
	<-started
	if parked := parkedFor(t, handler); parked != "training run" {
		t.Fatalf("/health says the served model is parked for %q, want for the training run", parked)
	}
	for _, second := range []struct {
		recipe artifact.ID
		why    string
	}{{fixture.measured, "a measured run"}, {fixture.unmeasured, "a run no session measured"}} {
		code, body, _ := fixture.post(t, "/training/run", second.recipe, "")
		if code != http.StatusServiceUnavailable || !strings.Contains(body, "insufficient_memory") || !strings.Contains(body, errServedModelOffCard.Error()) {
			t.Fatalf("%s submitted while the model is parked: status=%d body=%s, want a 503 insufficient_memory refusal saying the served model is off the card", second.why, code, body)
		}
	}
	verdict <- nil
	if status := settled(t, handler, id); status.State != operation.StateCompleted {
		t.Fatalf("the parked run ended %s (%s), want it completed", status.State, status.Failure)
	}
	for recipeID, want := range map[artifact.ID]int{fixture.measured: 1, fixture.unmeasured: 0} {
		if got := fixture.workspace.executions(recipeID); got != want {
			t.Fatalf("%d runs of %s executed, want %d: a run submitted while the model was parked ran", got, recipeID, want)
		}
	}
	if steps := generator.trail(); !slices.Equal(steps, []string{"release", "restore"}) {
		t.Fatalf("the served model took the steps %v, want one release and one restore", steps)
	}
	if response := serveTestRequest(handler, http.MethodPost, "/completion", parkedModelRequest); response.Code != http.StatusOK {
		t.Fatalf("a request after the parked run: status=%d body=%s, want it answered", response.Code, response.Body.String())
	}
}
