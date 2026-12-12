//go:build modeltest

package server

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/inference"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
)

// parkedRunRequest is a greedy request to the served model, answered the same each time it is asked.
const parkedRunRequest = `{"prompt":"The quick brown fox jumps over the","n_predict":16,"temperature":0}`

// occupyTheCard is the parked run's work on the card: on a device context of its own it takes bytes, the run's
// measured peak, fills them and gives them back, and says how many of the process's card bytes it held meanwhile.
func occupyTheCard(ctx context.Context, bytes uint64) (held uint64, err error) {
	worker, err := device.New(0)
	if err != nil {
		return 0, err
	}
	defer func() { err = errors.Join(err, worker.Close()) }()
	err = worker.Do(ctx, func(state *device.State) error {
		pointer, err := state.Driver.MemAlloc(bytes)
		if err != nil {
			return err
		}
		filled := state.Driver.MemsetD32Async(pointer, math.MaxUint32, bytes/4, state.Stream)
		if filled == nil {
			filled = state.Driver.StreamSynchronize(state.Stream)
		}
		held = driver.ProcessCurrentBytes()
		return errors.Join(filled, state.Driver.MemFree(pointer))
	})
	return held, err
}

// TestAParkedRunTrainsOnTheCardAndTheModelServesAgain: the store's smallest registered qwen2 GGUF, served by a real
// Runner through the handler, answers a greedy request. A device training run whose measured peak fits only with the
// served model's card memory released (the peak is recorded from this card's own reading, so the need falls between
// what is free and what would be free with the model's bytes released) is submitted through the handler and parks the
// model: as the run starts, /health says what the model is parked for and the process holds on the card what it held
// before the model was loaded; a second run submitted meanwhile is refused as one that cannot be weighed, and does not
// run; the run takes its measured peak on the card, fills it and gives it back, and ends; the model is restored and
// answers the same request as it did before the park, token for token. The run's card work is an allocation, not a
// trainer's step: the device trainer is linked only by the commands that train (internal/landing TestReachInvariants),
// and the server hands a device training run to the training command's own process.
func TestAParkedRunTrainsOnTheCardAndTheModelServesAgain(t *testing.T) {
	// Serial: it reads the process's card bytes, which a test beside it would move.
	beforeLoad := driver.ProcessCurrentBytes()
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(
		t, modeltest.GGUF(t, "qwen2"), recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyDeviceNative,
	))(t)
	runner := testcheck.Must(inference.OpenWithProgram(t.Context(), &loaded, inference.OpenOptions{DeviceOrdinal: 0}))(t)
	// Registered first, so it runs after the fixture's handler has closed what it generates on.
	t.Cleanup(func() {
		if err := runner.Close(); err != nil {
			t.Error(err)
		}
	})
	fixture := newResidentFitFixture(t, runner, func(config *Config) {
		config.RuntimePolicy = runner.RuntimePolicy()
	})
	handler := fixture.handler

	answer := func(why string) string {
		t.Helper()
		response := serveTestRequest(handler, http.MethodPost, "/completion", parkedRunRequest)
		var completion struct {
			Content string `json:"content"`
		}
		if err := json.Unmarshal(response.Body.Bytes(), &completion); err != nil || response.Code != http.StatusOK || completion.Content == "" {
			t.Fatalf("%s: status=%d body=%s (%v), want the request answered", why, response.Code, response.Body.String(), err)
		}
		return completion.Content
	}
	before := answer("before the park")

	// The run's measured peak puts its need halfway between the card's free bytes and those plus the served model's.
	memory := testcheck.Must(runner.DeviceMemory(t.Context()))(t)
	var held uint64
	for _, owner := range memory.Owners {
		held += owner.Bytes
	}
	need := memory.FreeBytes + held/2
	if held == 0 || need <= fitReserveBytes {
		t.Fatalf("the served model holds %d bytes on a card with %d free: no need falls between them past the reserve", held, memory.FreeBytes)
	}
	peak := (need - fitReserveBytes) * fitPercent / fitMarginPercent
	// The fixture's unmeasured recipe is measured here, at that peak.
	testcheck.Must(runrecord.PublishServingObservation(t.Context(), fixture.handler.repository, runrecord.ServingObservation{
		Model: fixture.model, Recipe: fixture.unmeasured, Environment: fixture.environment,
		Task: recipe.TaskTraining, Outcome: runrecord.OutcomeSucceeded,
		StartedUnixNS: time.Now().UnixNano(), MeasuredNS: 1, Resources: runrecord.ServingResources{PeakDeviceBytes: peak},
	}))(t)

	// The first run reports what it found on the card, waits for the test's look, and takes its peak on the card; a run after it fails.
	type found struct {
		bytes  uint64
		parked string
	}
	started := make(chan found, 1)
	proceed := make(chan struct{})
	var runs atomic.Int32
	var occupied uint64
	fixture.workspace.during = func(ctx context.Context) error {
		if runs.Add(1) != 1 {
			return errors.New("fixture: a second run started while the first was parked")
		}
		started <- found{driver.ProcessCurrentBytes(), handler.sessions.Snapshot().Parked}
		select {
		case <-proceed:
		case <-ctx.Done():
			return ctx.Err()
		}
		var err error
		occupied, err = occupyTheCard(ctx, peak)
		return err
	}
	code, body, id := fixture.post(t, "/training/run", fixture.unmeasured, "")
	if code != http.StatusAccepted {
		t.Fatalf("the run: status=%d body=%s, want it accepted with the served model parked for it", code, body)
	}
	at := <-started
	if at.parked != "training run" || parkedFor(t, handler) != "training run" {
		t.Fatalf("as the run started the served model was parked for %q, want for the training run", at.parked)
	}
	if at.bytes != beforeLoad {
		t.Fatalf("as the run started the process held %d bytes on the card, %d before the model was loaded: the model did not leave the card", at.bytes, beforeLoad)
	}
	second, secondBody, _ := fixture.post(t, "/training/run", fixture.measured, "")
	if second != http.StatusServiceUnavailable || !strings.Contains(secondBody, errServedModelOffCard.Error()) {
		t.Fatalf("a second run submitted while the model is parked: status=%d body=%s, want it refused as one that cannot be weighed", second, secondBody)
	}
	close(proceed)
	if status := settled(t, handler, id); status.State != operation.StateCompleted {
		t.Fatalf("the parked run ended %s (%s), want it completed", status.State, status.Failure)
	}
	if got := runs.Load(); got != 1 {
		t.Fatalf("%d runs executed, want the parked one alone", got)
	}
	if occupied < beforeLoad+peak {
		t.Fatalf("the parked run held %d of the process's card bytes, want its peak of %d over the %d held before the model was loaded", occupied, peak, beforeLoad)
	}
	if parked := parkedFor(t, handler); parked != "" {
		t.Fatalf("after the run /health says the served model is parked for %q", parked)
	}
	if after := answer("after the park"); after != before {
		t.Fatalf("after the park the model answered %q, before it %q", after, before)
	}
	t.Logf("served %d bytes beside %d free; the run's peak %d needs %d; card bytes %d before the load, %d as the run started, %d at its peak; answered %q",
		held, memory.FreeBytes, peak, need, beforeLoad, at.bytes, occupied, before)
}
