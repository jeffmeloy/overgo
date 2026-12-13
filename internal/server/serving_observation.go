package server

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log"
	"maps"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/devicestats"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingattempt"
)

func openServingRepository(config Config) (*overgodb.Store, runrecord.Environment, error) {
	repository := config.Repository
	if repository == nil {
		return nil, runrecord.Environment{}, nil
	}
	environment, err := servingattempt.Environment(context.Background(), repository, config.Environment)
	return repository, environment, err
}

func (h *Handler) servingIdentity(task recipe.Task) (artifact.ID, artifact.ID, bool) {
	if h == nil || h.repository == nil || !h.environment.ID.Valid() {
		return artifact.ID{}, artifact.ID{}, false
	}
	if h.host.recipeRuntimeDescription == nil {
		return artifact.ID{}, artifact.ID{}, false
	}
	description, err := h.host.recipeRuntimeDescription(task)
	if err != nil || description.Identity.Model.Kind() != artifact.KindModel || description.Identity.Recipe.Kind() != artifact.KindRecipe {
		return artifact.ID{}, artifact.ID{}, false
	}
	return description.Identity.Model, description.Identity.Recipe, true
}

func (h *Handler) publishServing(ctx context.Context, observation runrecord.ServingObservation) artifact.ID {
	if h == nil || h.repository == nil {
		return artifact.ID{}
	}
	h.servingEvents.mu.Lock()
	defer h.servingEvents.mu.Unlock()
	// An attempt of its recipe measured before this one whose record was lost is named in this one, the record a close
	// reads, and in no attempt of another recipe, whose cells it says nothing of.
	pending := h.servingEvents.lost[observation.Recipe]
	for _, earlier := range pending {
		observation.Lost = append(observation.Lost, earlier.named())
	}
	published, why := h.recordServing(ctx, observation)
	if why != "" {
		if h.servingEvents.lost == nil {
			h.servingEvents.lost = map[artifact.ID][]lostAttempt{}
		}
		h.servingEvents.lost[observation.Recipe] = append(pending, lostAttempt{observation: observation, why: why})
		return artifact.ID{}
	}
	delete(h.servingEvents.lost, observation.Recipe)
	if !published.ID.Valid() {
		return artifact.ID{}
	}
	h.servingEvents.cursor++
	h.events.publish("runtime.serving", runtimeServingEvent{
		Cursor: h.servingEvents.cursor, PublishFail: h.observationErrors.Load(),
		Activity: &servingActivity{ID: published.ID, ServingObservation: published},
	})
	return published.ID
}

// recordServing records observation as the attempt it was, under the environment named as it is recorded, once its work
// has run: a handler made over a host-only startup model names no libraries as it is made, and the card model a
// workspace serves later loads on libraries its attempts name (libraries-everywhere/named-after-load). It says why, in
// words that follow "whose", where the record was lost, which it counts (PublishFail) and logs.
func (h *Handler) recordServing(ctx context.Context, observation runrecord.ServingObservation) (runrecord.ServingObservation, string) {
	ctx = context.WithoutCancel(ctx)
	environment, err := servingattempt.Environment(ctx, h.repository, h.environment)
	if err != nil {
		h.observationErrors.Add(1)
		log.Printf("server: the environment of a %s attempt: %v", observation.Task, err)
		return runrecord.ServingObservation{}, "environment could not be named: " + err.Error()
	}
	observation.Environment = environment.ID
	if h.host.realizedResidency != nil {
		observation.RealizedResidency = h.host.realizedResidency()
	}
	if h.host.runtimePolicy != nil && h.host.runtimePolicy().ID.Valid() {
		if err := modelrecipe.BindServingPolicy(ctx, h.repository, &observation, h.host.runtimePolicy()); err != nil {
			h.observationErrors.Add(1)
			log.Printf("server: bind the serving policy of a %s attempt: %v", observation.Task, err)
			observation.Lost = append(observation.Lost, "its serving policy, which could not be bound: "+err.Error())
		}
	}
	published, err := servingattempt.Record(ctx, h.repository, observation)
	if err != nil {
		h.observationErrors.Add(1)
		log.Printf("server: record a %s attempt: %v", observation.Task, err)
		return runrecord.ServingObservation{}, "record failed: " + err.Error()
	}
	return published, ""
}

// recordLost records, as the handler closes, each recipe's attempts whose record was lost and that no later attempt of
// the recipe named (servingEvents.lost): the newest as the attempt it was, holding none of its samples or its peak, as an
// attempt that lost a sample holds none, and naming why it keeps none of its readings and each lost before it. It is
// the newest record of its recipe, as no later attempt of it was recorded, so its recipe's cells and failure share read
// it as their newest attempt, which lost its record. One whose record is lost again is counted and logged: the handler
// ends.
func (h *Handler) recordLost(ctx context.Context) {
	h.servingEvents.mu.Lock()
	defer h.servingEvents.mu.Unlock()
	for _, recipeID := range slices.SortedFunc(maps.Keys(h.servingEvents.lost), artifact.CompareID) {
		pending := h.servingEvents.lost[recipeID]
		newest := pending[len(pending)-1]
		kept := newest.observation
		kept.Hardware, kept.Resources.PeakDeviceBytes, kept.Lost = nil, 0, nil
		if kept.Outcome != runrecord.OutcomeFailed {
			kept.Failure = ""
		}
		for _, earlier := range pending[:len(pending)-1] {
			kept.Lost = append(kept.Lost, earlier.named())
		}
		kept.Lost = append(kept.Lost, "its readings, since its "+newest.why)
		h.recordServing(ctx, kept)
	}
	h.servingEvents.lost = nil
}

// errOperationStoreUnavailable refuses an operation on a server with no store: nothing would hold the run its
// completion names.
var errOperationStoreUnavailable = errors.New("server: an operation needs the store that holds its run and outputs")

// executeObservedOperation is the one way the server runs an operation: execute's completion must name a run and
// outputs the store holds (operation.ExecuteHeld), or the operation fails, and a served model's attempt is observed
// with that outcome.
func (h *Handler) executeObservedOperation(
	ctx context.Context,
	reporter operation.Reporter,
	task recipe.Task,
	recipeID artifact.ID,
	modelID artifact.ID,
	execute operation.Executor,
) (operation.Completion, error) {
	if h.repository == nil {
		return operation.Completion{}, errOperationStoreUnavailable
	}
	if err := h.repository.Refresh(ctx); err != nil {
		return failWorkflow(ctx, h.repository, recipeID, nil, "operation_prepare_failed", err)
	}
	started := time.Now()
	clock := processmeasure.NewStopwatch()
	completion, err := operation.ExecuteHeld(ctx, h.repository, func(ctx context.Context) (operation.Completion, error) {
		return execute(ctx, reporter)
	})
	if modelID.Kind() != artifact.KindModel || recipeID.Kind() != artifact.KindRecipe {
		return completion, err
	}
	wall, wallErr := clock.Elapsed()
	if wallErr != nil {
		return completion, errors.Join(err, wallErr)
	}
	outcome, failure := executionOutcome(err)
	observation := runrecord.ServingObservation{
		Model: modelID, Recipe: recipeID, Operation: reporter.OperationID(),
		Task: task, Outcome: outcome, Failure: failure,
		StartedUnixNS: started.UnixNano(), MeasuredNS: wall,
	}
	if completion.Run.Kind() == artifact.KindRun {
		observation.Run = completion.Run
	}
	reporter.Attempt(h.publishServing(ctx, observation))
	return completion, err
}

func executionOutcome(err error) (runrecord.Outcome, string) {
	switch {
	case err == nil:
		return runrecord.OutcomeSucceeded, ""
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		return runrecord.OutcomeCancelled, ""
	default:
		return runrecord.OutcomeFailed, "execution_failed"
	}
}

func servingPhases(prompt, evaluated, total uint64) []runrecord.PhaseMetric {
	prompt = min(prompt, total)
	var metrics []runrecord.PhaseMetric
	if prompt > 0 {
		metrics = append(metrics, runrecord.PhaseMetric{Phase: runrecord.PhasePrefill, DurationNS: prompt})
	}
	if decode := total - min(cmp.Or(evaluated, prompt), total); decode > 0 {
		metrics = append(metrics, runrecord.PhaseMetric{Phase: runrecord.PhaseDecode, DurationNS: decode})
	}
	return metrics
}

func servingTransferDelta(before, after uint64) uint64 {
	if after < before {
		return 0
	}
	return after - before
}

// servingHardwareCollector samples the served model's device memory through a generation by api, the host view's
// reading (servedHost.deviceMemoryStats), nil where the model reads none, and names each stage the device gave no
// reading of (lost).
type servingHardwareCollector struct {
	clock   processmeasure.Stopwatch
	walls   processmeasure.Walls
	api     deviceMemoryAPI
	samples []runrecord.ServingHardwareSample
	prefill bool
	lost    []string
}

func (collector *servingHardwareCollector) sample(ctx context.Context, stage runrecord.ServingHardwareStage) {
	if collector == nil || collector.api == nil || stage == runrecord.ServingHardwarePrefill && collector.prefill {
		return
	}
	stats, err := collector.api.DeviceMemoryStats(ctx)
	switch {
	case err != nil && ctx.Err() != nil:
		// A cancelled request's stage is not read: the device refuses a read under a cancelled context, and its finish
		// is read under one the cancel does not end (finish).
		return
	case errors.Is(err, devicestats.ErrNoDeviceWorker):
		// A model whose weights stay on the host holds no card: no stage of it has a device reading, and none is lost.
		return
	case err != nil:
		collector.lost = append(collector.lost, fmt.Sprintf("the %s hardware sample, which the device did not give: %v", stage, err))
		return
	}
	if stage == runrecord.ServingHardwarePrefill {
		collector.prefill = true
	}
	collector.samples = append(collector.samples, runrecord.ServingHardwareSample{
		Stage: stage, ElapsedNS: collector.walls.Elapsed(collector.clock),
		DeviceCurrentBytes: stats.CurrentBytes, DevicePeakBytes: stats.PeakBytes,
		DeviceAllocations: stats.Allocations,
	})
}

// finish takes the sample that closes a generation, under a context that a cancel does not end: the device
// refuses a read under a cancelled context, so a cancelled run's release was never observed, though the cancelled
// run is exactly the one whose release a person waits for.
func (collector *servingHardwareCollector) finish(ctx context.Context) {
	collector.sample(context.WithoutCancel(ctx), runrecord.ServingHardwareFinish)
}

// observe writes what the collector read into observation: its samples and their peak, or, where the device gave no
// reading of a stage, neither and each stage it lost named (runrecord.ServingObservation.Lost), so the peak of an
// attempt that lost a sample never reads lower than the one it held.
func (collector *servingHardwareCollector) observe(observation *runrecord.ServingObservation) {
	if len(collector.lost) != 0 {
		observation.Lost = append(observation.Lost, collector.lost...)
		return
	}
	observation.Hardware, observation.Resources.PeakDeviceBytes = collector.samples, collector.peakDeviceBytes()
}

func (collector *servingHardwareCollector) peakDeviceBytes() uint64 {
	var peak uint64
	for _, sample := range collector.samples {
		peak = max(peak, sample.DevicePeakBytes)
	}
	return peak
}
