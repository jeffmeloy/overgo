package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/devicestats"
	"overgo/internal/media"
	"overgo/internal/modelapi"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// residentFitWorkspace lists the capabilities of each workflow kind and
// counts the runs each one's recipe executed; during, where a test sets it
// before it submits a run, is what each run does once its run is recorded,
// and an error of it fails the run.
type residentFitWorkspace struct {
	capabilities map[WorkflowKind][]WorkflowCapability
	repository   artifact.Repository
	mu           sync.Mutex
	runs         map[artifact.ID]int
	during       func(context.Context) error
}

func (workspace *residentFitWorkspace) WorkflowCapabilities(_ context.Context, kind WorkflowKind) ([]WorkflowCapability, error) {
	return workspace.capabilities[kind], nil
}

// ExecuteWorkflow commits a run of its own each time, so every execution
// completes its operation.
func (workspace *residentFitWorkspace) ExecuteWorkflow(
	ctx context.Context,
	_ WorkflowKind,
	capability WorkflowCapability,
	_ json.RawMessage,
	reporter operation.Reporter,
) (operation.Completion, error) {
	workspace.mu.Lock()
	workspace.runs[capability.Recipe]++
	ordinal, during := workspace.runs[capability.Recipe], workspace.during
	workspace.mu.Unlock()
	run, err := artifact.IdentifyBytes(artifact.KindRun, fmt.Appendf(nil, "resident fit run %s %d", capability.Recipe, ordinal))
	if err != nil {
		return operation.Completion{}, err
	}
	if _, err := workspace.repository.Commit(ctx, artifact.Batch{
		Key: "fixture/resident-fit/" + run.String(), Artifacts: []artifact.Descriptor{{ID: run}},
	}); err != nil {
		return operation.Completion{Run: run}, err
	}
	// A run that fails or is cancelled ends with its run recorded, as a workflow's does.
	if during != nil {
		if err := during(ctx); err != nil {
			return operation.Completion{Run: run}, err
		}
	}
	reporter.Publishing()
	return operation.Completion{Run: run}, nil
}

func (workspace *residentFitWorkspace) executions(recipeID artifact.ID) int {
	workspace.mu.Lock()
	defer workspace.mu.Unlock()
	return workspace.runs[recipeID]
}

// unreadableDeviceGenerator serves the fake model on a device whose memory
// its reading cannot read.
type unreadableDeviceGenerator struct{ *fakeGenerator }

// hostHeldGenerator serves the fake model with its weights on the host: its
// runner holds no device worker to read the card through.
type hostHeldGenerator struct{ *fakeGenerator }

func (hostHeldGenerator) DeviceMemory(context.Context) (devicestats.DeviceMemory, error) {
	return devicestats.DeviceMemory{}, devicestats.ErrNoDeviceWorker
}

func (unreadableDeviceGenerator) DeviceMemory(context.Context) (devicestats.DeviceMemory, error) {
	return devicestats.DeviceMemory{}, errors.New("fixture: no device serves the model")
}

const (
	// residentFitPeak is the largest peak a succeeded training session of the
	// measured recipe recorded.
	residentFitPeak = 6 * gibibyte
	// residentFitNeed is that peak under the rule: with 15% over it, and 4 GiB.
	residentFitNeed = residentFitPeak*115/100 + 4*gibibyte
	// residentFitSmallerSessions bounds the smaller sessions the fixture
	// records around the largest: each lands on either side of it as its
	// identity falls, so two sides are covered in a handful.
	residentFitSmallerSessions = 64
)

// residentFitFixture is a handler over a store that holds the records below,
// and the recipes its workspace lists.
type residentFitFixture struct {
	handler   *Handler
	workspace *residentFitWorkspace
	// measured is a device training recipe whose succeeded sessions peaked at
	// 6 GiB once and at 2 GiB on the sessions the store lists before and
	// after that one, and which a stage receipt also depends on. host is a
	// host training recipe with the same 6 GiB record. unmeasured is a device
	// training recipe with no record; failed is one whose only session, of
	// 16 GiB, failed, and cancelled one whose only session, of 16 GiB, was
	// cancelled; served is one whose only record, of 16 GiB, is an inference
	// turn's. exported is an export recipe, not a training one, with a 6 GiB
	// training record.
	measured, host, unmeasured, failed, cancelled, served, exported artifact.ID
	// model and environment are what each of the fixture's records names.
	model, environment artifact.ID
}

// newResidentFitFixture serves generator over the fixture's store, with each of configure setting the handler's config first.
func newResidentFitFixture(t *testing.T, generator modelapi.Generator, configure ...func(*Config)) residentFitFixture {
	t.Helper()
	ctx := t.Context()
	store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
	t.Cleanup(func() { _ = store.Close() })
	id := func(kind artifact.Kind, label string) artifact.ID {
		return testutil.ArtifactID(t, kind, "resident fit "+label)
	}
	fixture := residentFitFixture{
		measured: id(artifact.KindRecipe, "measured recipe"), host: id(artifact.KindRecipe, "host recipe"),
		unmeasured: id(artifact.KindRecipe, "unmeasured recipe"), failed: id(artifact.KindRecipe, "failed recipe"),
		cancelled: id(artifact.KindRecipe, "cancelled recipe"),
		served:    id(artifact.KindRecipe, "served recipe"), exported: id(artifact.KindRecipe, "exported recipe"),
	}
	fixture.model, fixture.environment = id(artifact.KindModel, "model"), id(artifact.KindEvidence, "environment")
	model, environment := fixture.model, fixture.environment
	staged := id(artifact.KindEvidence, "staged operation")
	authorities := []artifact.Descriptor{{ID: model}, {ID: environment}, {ID: staged}}
	workspace := &residentFitWorkspace{repository: store, runs: map[artifact.ID]int{}, capabilities: map[WorkflowKind][]WorkflowCapability{}}
	for _, recipeID := range []artifact.ID{
		fixture.measured, fixture.host, fixture.unmeasured, fixture.failed, fixture.cancelled, fixture.served, fixture.exported,
	} {
		authorities = append(authorities, artifact.Descriptor{ID: recipeID})
		kind := WorkflowTraining
		if recipeID == fixture.exported {
			kind = workflowExport
		}
		workspace.capabilities[kind] = append(workspace.capabilities[kind], WorkflowCapability{
			Task: recipe.TaskTraining, Recipe: recipeID, Host: recipeID == fixture.host,
			Stages: []recipe.Stage{{Node: recipe.Node{ID: "train", Module: "test.train"}}},
		})
	}
	if _, err := store.Commit(ctx, artifact.Batch{Key: "resident-fit/authorities", Artifacts: authorities}); err != nil {
		t.Fatal(err)
	}
	started := int64(0)
	record := func(recipeID artifact.ID, task recipe.Task, outcome runrecord.Outcome, failure string, peak uint64) artifact.ID {
		t.Helper()
		started++
		published := testcheck.Must(runrecord.PublishServingObservation(ctx, store, runrecord.ServingObservation{
			Model: model, Recipe: recipeID, Environment: environment, Task: task, Outcome: outcome, Failure: failure,
			StartedUnixNS: started, MeasuredNS: 1, Resources: runrecord.ServingResources{PeakDeviceBytes: peak},
		}))(t)
		return published.ID
	}
	largest := record(fixture.measured, recipe.TaskTraining, runrecord.OutcomeSucceeded, "", residentFitPeak)
	// Smaller sessions are recorded until the store lists one before the
	// largest and one after it, so neither the first nor the last record
	// read can stand for the largest. A record's place among its recipe's
	// dependents does not move when another is added.
	for before, after, sessions := false, false, 0; !before || !after; sessions++ {
		if sessions == residentFitSmallerSessions {
			t.Fatalf("fixture: %d smaller sessions were all listed on one side of the largest", sessions)
		}
		smaller := record(fixture.measured, recipe.TaskTraining, runrecord.OutcomeSucceeded, "", 2*gibibyte)
		dependents := testcheck.Must(store.Children(ctx, fixture.measured))(t)
		at := func(id artifact.ID) int {
			return slices.IndexFunc(dependents, func(edge artifact.Lineage) bool { return edge.Child == id })
		}
		before, after = before || at(smaller) < at(largest), after || at(smaller) > at(largest)
	}
	record(fixture.host, recipe.TaskTraining, runrecord.OutcomeSucceeded, "", residentFitPeak)
	record(fixture.failed, recipe.TaskTraining, runrecord.OutcomeFailed, "execution_failed", 16*gibibyte)
	record(fixture.cancelled, recipe.TaskTraining, runrecord.OutcomeCancelled, "", 16*gibibyte)
	record(fixture.served, recipe.TaskInference, runrecord.OutcomeSucceeded, "", 16*gibibyte)
	record(fixture.exported, recipe.TaskTraining, runrecord.OutcomeSucceeded, "", residentFitPeak)
	// A record that depends on the measured recipe and is no serving
	// observation: the reader passes it by.
	if _, err := runrecord.PublishStageReceipt(ctx, store, runrecord.StageReceipt{
		Recipe: fixture.measured, Node: "train", Operation: staged, Attempt: 1, State: runrecord.StageAdmitted,
	}, nil, nil); err != nil {
		t.Fatal(err)
	}
	fixture.workspace = workspace
	config := Config{Repository: store, Workflows: workspace}
	for _, set := range configure {
		set(&config)
	}
	fixture.handler = testcheck.Must(New(config, generator))(t)
	t.Cleanup(func() { _ = fixture.handler.Close() })
	return fixture
}

// post submits the recipe to a workflow route, numbered when request is set.
func (fixture residentFitFixture) post(t *testing.T, path string, recipeID artifact.ID, request string) (int, string, artifact.ID) {
	t.Helper()
	response := serveTestRequest(fixture.handler, http.MethodPost, path, mustJSON(t, workflowRequest{
		Task: recipe.TaskTraining, Recipe: recipeID, Input: json.RawMessage(`{}`), Request: request,
	}))
	var submission workflowResponse
	if response.Code == http.StatusAccepted {
		testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &submission))
	}
	return response.Code, response.Body.String(), submission.Operation
}

// admitted requires a run of the recipe, an export of the exported recipe and
// a training run of any other, to be accepted and its operation to complete,
// and returns the operation.
func (fixture residentFitFixture) admitted(t *testing.T, recipeID artifact.ID, request, why string) artifact.ID {
	t.Helper()
	path := "/training/run"
	if recipeID == fixture.exported {
		path = "/export/run"
	}
	code, body, id := fixture.post(t, path, recipeID, request)
	if code != http.StatusAccepted {
		t.Fatalf("%s: status=%d body=%s, want the run accepted", why, code, body)
	}
	if status := settled(t, fixture.handler, id); status.State != operation.StateCompleted {
		t.Fatalf("%s: the run ended %s (%s), want it completed", why, status.State, status.Failure)
	}
	return id
}

// refused requires a training run of the measured recipe to be refused as
// one that does not fit, naming the measured peak, what it needs free and
// what is free, and saying whether it would fit with the served model
// released, and to have run nothing.
func (fixture residentFitFixture) refused(t *testing.T, request string, free uint64, released, why string) {
	t.Helper()
	before := fixture.workspace.executions(fixture.measured)
	code, body, _ := fixture.post(t, "/training/run", fixture.measured, request)
	if code != http.StatusServiceUnavailable || !strings.Contains(body, "insufficient_memory") {
		t.Fatalf("%s: status=%d body=%s, want a 503 insufficient_memory refusal", why, code, body)
	}
	for name, bytes := range map[string]uint64{"measured peak": residentFitPeak, "need": residentFitNeed, "free bytes": free} {
		if !strings.Contains(body, strconv.FormatUint(bytes, 10)) {
			t.Fatalf("%s: the refusal does not name the %s %d: %s", why, name, bytes, body)
		}
	}
	if !strings.Contains(body, "with the served model released it "+released) {
		t.Fatalf("%s: the refusal does not say that with the served model released it %s: %s", why, released, body)
	}
	if got := fixture.workspace.executions(fixture.measured); got != before {
		t.Fatalf("%s: a refused run executed (%d runs, %d before)", why, got, before)
	}
}

// parkingGenerator serves the fake model on a device whose memory the test sets, and parks: its release gives the
// device the bytes its owners held, and its restore takes the device back as the model held it. Each release, restore
// and request to the model is a step of its trail.
type parkingGenerator struct {
	*memoryOwnersGenerator
	trailMu sync.Mutex
	steps   []string
	// served is the device as the model held it before its release.
	served devicestats.DeviceMemory
}

// newParkingGenerator parks a model served on the test device (testDeviceMemory).
func newParkingGenerator() *parkingGenerator {
	return &parkingGenerator{memoryOwnersGenerator: &memoryOwnersGenerator{fakeGenerator: &fakeGenerator{}, memory: testDeviceMemory()}}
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
	released := devicestats.DeviceMemory{TotalBytes: memory.TotalBytes, FreeBytes: memory.FreeBytes}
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

func (generator *parkingGenerator) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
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

// TestResidentFitAdmitsADeviceRunOnlyBesideTheServedModel: a device training
// run is admitted only when its measured peak fits beside the served model. A
// recipe whose succeeded training sessions peaked at 6 GiB at most needs
// 10.9 GiB free: at 10 GiB free the run is refused with those numbers and
// nothing runs, while the command that reproduces it is still answered; at
// 20 GiB free it runs. The refusal says whether the run would fit with the
// served model's 12 GiB released, and that it would not on a device another
// process fills. A numbered submission that started is answered with its
// operation when it is repeated after its own run has taken the memory, and a
// numbered submission that was refused runs under the same number once memory
// is free. On the full device a host run, a run no succeeded training session
// measured (no session, a failed one, a cancelled one, or only an inference
// turn) and a workflow that is no training run are admitted, as is a
// measured run on a server whose model is on no device or never held the card;
// one on a server that cannot read the memory of the device its model holds is
// weighed against nothing, so it is refused saying why, and does not run.
func TestResidentFitAdmitsADeviceRunOnlyBesideTheServedModel(t *testing.T) {
	t.Parallel()
	free := func(bytes uint64) devicestats.DeviceMemory {
		memory := testDeviceMemory()
		memory.FreeBytes = bytes
		return memory
	}
	const fits, neither = "would fit", "would not fit either"
	generator := &memoryOwnersGenerator{fakeGenerator: &fakeGenerator{}, memory: free(10 * gibibyte)}
	fixture := newResidentFitFixture(t, generator)

	fixture.refused(t, "", 10*gibibyte, fits, "a 6 GiB run at 10 GiB free")
	if code, body, _ := fixture.post(t, "/training/command", fixture.measured, ""); code != http.StatusOK {
		t.Fatalf("the command for a run that does not fit: status=%d body=%s, want it answered", code, body)
	}

	// A device another process fills: 1 GiB free, and no served bytes to release.
	generator.set(devicestats.DeviceMemory{TotalBytes: 24 * gibibyte, FreeBytes: 1 * gibibyte})
	fixture.refused(t, "", 1*gibibyte, neither, "a 6 GiB run on a full device")
	fixture.admitted(t, fixture.host, "", "a host run on a full device")
	fixture.admitted(t, fixture.unmeasured, "", "a device run no session measured, on a full device")
	fixture.admitted(t, fixture.failed, "", "a device run whose only session failed, on a full device")
	fixture.admitted(t, fixture.cancelled, "", "a device run whose only session was cancelled, on a full device")
	fixture.admitted(t, fixture.served, "", "a device run whose only record is an inference turn, on a full device")
	fixture.admitted(t, fixture.exported, "", "an export under a recipe with a 6 GiB training record, on a full device")

	generator.set(free(20 * gibibyte))
	fixture.admitted(t, fixture.measured, "", "a 6 GiB run at 20 GiB free")
	if got := fixture.workspace.executions(fixture.measured); got != 1 {
		t.Fatalf("%d runs of the measured recipe after one admitted run, want one", got)
	}

	// A numbered run that started is not judged again against the memory its
	// own run now holds: the repeat names the operation the first started.
	first := fixture.admitted(t, fixture.measured, "fit-retry", "a numbered 6 GiB run at 20 GiB free")
	generator.set(free(1 * gibibyte))
	if again := fixture.admitted(t, fixture.measured, "fit-retry", "its repeat at 1 GiB free"); again != first {
		t.Fatalf("the repeat named operation %s, want the first's %s", again, first)
	}
	if got := fixture.workspace.executions(fixture.measured); got != 2 {
		t.Fatalf("%d runs of the measured recipe after one more numbered run and its repeat, want two", got)
	}

	// A refused numbered run is forgotten, so its number runs once memory is free.
	fixture.refused(t, "fit-refused", 1*gibibyte, fits, "a numbered 6 GiB run at 1 GiB free")
	generator.set(free(20 * gibibyte))
	fixture.admitted(t, fixture.measured, "fit-refused", "the refused number at 20 GiB free")

	// The need is exact: a byte under it is refused, the need itself admitted.
	generator.set(free(residentFitNeed - 1))
	fixture.refused(t, "", residentFitNeed-1, fits, "a 6 GiB run a byte short of its need")
	generator.set(free(residentFitNeed))
	fixture.admitted(t, fixture.measured, "", "a 6 GiB run at exactly its need")

	hostServed := newResidentFitFixture(t, &fakeGenerator{})
	hostServed.admitted(t, hostServed.measured, "", "a 6 GiB run beside a model on no device")
	hostHeld := newResidentFitFixture(t, hostHeldGenerator{&fakeGenerator{}})
	hostHeld.admitted(t, hostHeld.measured, "", "a 6 GiB run beside a model whose weights stay on the host")
	unreadable := newResidentFitFixture(t, unreadableDeviceGenerator{&fakeGenerator{}})
	code, body, _ := unreadable.post(t, "/training/run", unreadable.measured, "")
	if code != http.StatusServiceUnavailable || !strings.Contains(body, "it cannot be weighed: fixture: no device serves the model") {
		t.Fatalf("a 6 GiB run on a server that cannot read its device's memory: status=%d body=%s, want it refused saying why it cannot be weighed", code, body)
	}
	if got := unreadable.workspace.executions(unreadable.measured); got != 0 {
		t.Fatalf("a run that cannot be weighed executed %d times", got)
	}
}

func TestStudioFinishFit(t *testing.T) {
	t.Parallel()
	gen := newParkingGenerator()
	h := &Handler{events: newEventHub()}
	h.sessions = testcheck.Must(capabilityruntime.NewResidentModelSessionDirector("inference", "compiled", 1, newServedModel(gen, gen, false)))(t)
	h.host = newServedHost(gen, gen, h.sessions)
	h.config.OvergoDBPath = "store"
	rendered := 0
	failed := errors.New("encoder failed")
	h.config.FinishClip = func(context.Context, media.ClipEnhancement, int) (media.Encoding, func([]byte) ([]byte, media.Encoding, error), error) {
		return media.Encoding{}, func([]byte) ([]byte, media.Encoding, error) {
			rendered++
			return nil, media.Encoding{}, failed
		}, nil
	}
	studio := newStudio(h, &overgodb.Store{})
	// Use the tracked five-frame 256² to 512² VSR peak. Preparing an
	// export must not reserve the device or rely on an old reading.
	need, _, _ := residentFit(18945480960, devicestats.DeviceMemory{})
	gen.set(devicestats.DeviceMemory{TotalBytes: need, FreeBytes: need})
	_, render, err := studio.FinishClip(t.Context(), media.ClipEnhancement{VideoSR: 2}, 24)
	testcheck.NoError(t, err)
	gen.set(devicestats.DeviceMemory{TotalBytes: need, FreeBytes: need - 1})
	if _, _, err = render(nil); !errors.Is(err, errResidentFit) || rendered != 0 {
		t.Fatalf("insufficient memory ran %d times: %v", rendered, err)
	}
	gen.set(devicestats.DeviceMemory{TotalBytes: need, FreeBytes: need - 1, Owners: []devicestats.DeviceMemoryOwner{{Name: "weights", Bytes: 1}}})
	if _, _, err = render(nil); !errors.Is(err, failed) || rendered != 1 || !slices.Equal(gen.trail(), []string{"release", "restore"}) || h.sessions.Available() != 1 {
		t.Fatalf("parked finish did not restore serving after failure: %v", err)
	}
	gen.set(devicestats.DeviceMemory{TotalBytes: need, FreeBytes: need})
	if _, _, err = render(nil); !errors.Is(err, failed) || rendered != 2 || len(gen.trail()) != 0 {
		t.Fatalf("exact fit should run alongside serving: %v", err)
	}
	h.host.deviceMemory = unreadableDeviceGenerator{}.DeviceMemory
	if _, _, err = render(nil); !errors.Is(err, errResidentFit) || rendered != 2 {
		t.Fatalf("unreadable card: %v", err)
	}
	h.host.deviceMemory = hostHeldGenerator{}.DeviceMemory
	if _, _, err = render(nil); !errors.Is(err, failed) || rendered != 3 {
		t.Fatalf("host-only model: %v", err)
	}
}

// TestResidentFitNeedsThePeakWithItsMarginAndReserveFree: the rule's
// arithmetic on a 24 GiB device with 10 GiB free beside a 12 GiB served
// model. A run needs its measured peak times 115/100, plus 4 GiB, in whole
// bytes: 5 GiB fits beside the model, 6 GiB fits only with the model
// released, 16 GiB fits neither way, and a need equal to what is free, or to
// what the model's release would free, fits where a byte more does not. A
// peak whose margin cannot be counted is refused, where a product that
// wrapped would have fitted.
func TestResidentFitNeedsThePeakWithItsMarginAndReserveFree(t *testing.T) {
	t.Parallel()
	const (
		// countable is the largest peak whose margin a count still holds;
		// one byte more wraps to a product of 109, a need of 4 GiB and a byte.
		countable = math.MaxUint64 / 115
		reserve   = 4 * gibibyte
		// large is what a 16 GiB peak needs, and served the model's bytes.
		large  = 16*gibibyte*115/100 + reserve
		served = 12 * gibibyte
	)
	device := testDeviceMemory()
	exact, short, released, held := device, device, device, device
	exact.FreeBytes, short.FreeBytes = residentFitNeed, residentFitNeed-1
	released.FreeBytes, held.FreeBytes = large-served, large-served-1
	for _, row := range []struct {
		name          string
		required      uint64
		memory        devicestats.DeviceMemory
		need          uint64
		beside, alone bool
	}{
		{"5 GiB beside the served model", 5 * gibibyte, device, 5*gibibyte*115/100 + reserve, true, true},
		{"6 GiB only with the model released", residentFitPeak, device, residentFitNeed, false, true},
		{"16 GiB neither way", 16 * gibibyte, device, large, false, false},
		{"a need equal to what is free", residentFitPeak, exact, residentFitNeed, true, true},
		{"a need a byte over what is free", residentFitPeak, short, residentFitNeed, false, true},
		{"a need equal to what the model's release would free", 16 * gibibyte, released, large, false, true},
		{"a need a byte over what the model's release would free", 16 * gibibyte, held, large, false, false},
		{"a peak of nothing needs the reserve alone", 0, device, reserve, true, true},
		{"the largest countable peak", countable, device, countable*115/100 + reserve, false, false},
		{"a peak a byte past counting", countable + 1, device, math.MaxUint64, false, false},
		{"the largest peak", math.MaxUint64, device, math.MaxUint64, false, false},
	} {
		need, beside, alone := residentFit(row.required, row.memory)
		if need != row.need || beside != row.beside || alone != row.alone {
			t.Errorf("%s: need %d, beside %t, alone %t; want need %d, beside %t, alone %t",
				row.name, need, beside, alone, row.need, row.beside, row.alone)
		}
	}
}

// TestARunThatFitsAloneParksTheServedModel: a device training run whose measured peak of 6 GiB needs 10.9 GiB free,
// beside a served model that holds 12 GiB with 10 GiB free, fits only with the model's memory released. Where the
// served model can be parked the run is admitted: the model's memory is released before the run starts, /health says
// what the model is parked for, and a request to the model made meanwhile waits for it, neither refused nor answered,
// and is answered by it once the run has ended and the model is back. A run that fails, or is cancelled, restores the
// model too, and the model serves again after it. A run that fits beside the model
// runs without parking it, and one that fits neither way is refused at once with its numbers and parks nothing.
func TestARunThatFitsAloneParksTheServedModel(t *testing.T) {
	t.Parallel()
	generator := newParkingGenerator()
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
	started := make(chan devicestats.DeviceMemory, 1)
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
	// The director signals no change when a request joins its waiters, so the scheduler, not an event or a clock, paces
	// the look at its snapshot, and an answer before it fails at once.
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
	generator.set(devicestats.DeviceMemory{TotalBytes: 24 * gibibyte, FreeBytes: 1 * gibibyte})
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
	generator := newParkingGenerator()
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

func TestResidentFitUsesMeasuredHeadroom(t *testing.T) {
	t.Parallel()
	for _, row := range []struct {
		name   string
		peak   uint64
		memory devicestats.DeviceMemory
	}{
		{"peak exceeds multiplication range", math.MaxUint64, devicestats.DeviceMemory{TotalBytes: math.MaxUint64, FreeBytes: math.MaxUint64}},
		{"free exceeds device", residentFitPeak, devicestats.DeviceMemory{TotalBytes: residentFitNeed - 1, FreeBytes: residentFitNeed}},
		{"owners exceed physical memory", residentFitPeak, devicestats.DeviceMemory{TotalBytes: residentFitNeed - 1, FreeBytes: residentFitNeed - 1, Owners: []devicestats.DeviceMemoryOwner{{Bytes: 1}}}},
		{"owner sum wraps", residentFitPeak, devicestats.DeviceMemory{TotalBytes: math.MaxUint64, FreeBytes: 1, Owners: []devicestats.DeviceMemoryOwner{{Bytes: math.MaxUint64}, {Bytes: residentFitNeed}}}},
	} {
		if need, beside, alone := residentFit(row.peak, row.memory); beside || alone {
			t.Errorf("%s: need %d, admitted beside %t or alone %t", row.name, need, beside, alone)
		}
	}
}
