package server

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/devicestats"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type realizedServingGenerator struct{ *recipeInspectorGenerator }

func (*realizedServingGenerator) RealizedResidency() recipe.RealizedResidency {
	return recipe.RealizedOOMStreamed
}

// TestServingObservationPublication publishes serving attempts through the
// server and reads them back as the activity view lists them: each attempt
// once, newest first, a retried attempt beside its retry, and no observation
// another record committed without an attempt alias (a gate's proof, or one
// sharing an attempt's ordinal). The activity reads its page, not the
// history: attempts behind it add no allocation to a read.
func TestServingObservationPublication(t *testing.T) {
	// Serial: it counts the process's allocations, which a test beside it would add to.
	store := overgodbtest.Open(t, t.TempDir())
	modelID := testutil.ArtifactID(t, artifact.KindModel, "serving-publication-model")
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "serving-publication-recipe")
	runID := testutil.ArtifactID(t, artifact.KindRun, "serving-publication-run")
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key:       "serving/publication/authorities",
		Artifacts: []artifact.Descriptor{{ID: modelID}, {ID: recipeID}, {ID: runID}},
	}); err != nil {
		t.Fatal(err)
	}
	generator := &recipeInspectorGenerator{
		fakeGenerator: &fakeGenerator{},
		description: modelrecipe.RuntimeDescription{
			Task:     recipe.TaskInference,
			Identity: modelrecipe.ProgramIdentity{Model: modelID, Recipe: recipeID},
		},
	}
	handler := testcheck.Must(New(Config{
		ModelID: testModelID, MaxTokens: testMaxTokens,
		DefaultTemperature: testNeutralTemperature, DefaultTopP: testFullTopP,
		Repository: store, Analysis: testAnalysisPolicy,
	}, &realizedServingGenerator{generator}))(t)
	defer handler.Close()
	const prompt = "private-serving-prompt"
	response := serveTestRequest(handler, http.MethodPost, "/v1/completions", `{"prompt":"`+prompt+`","max_tokens":1}`)
	if response.Code != http.StatusOK {
		t.Fatalf("completion status=%d body=%s", response.Code, response.Body.String())
	}

	operationID := testcheck.Must(handler.operations.Submit(t.Context(), operation.Request{
		Task: recipe.TaskInference, Recipe: recipeID,
	}, func(ctx context.Context, reporter operation.Reporter) (operation.Completion, error) {
		return handler.executeObservedOperation(ctx, reporter, recipe.TaskInference, recipeID, modelID,
			func(context.Context, operation.Reporter) (operation.Completion, error) {
				return operation.Completion{Run: runID}, nil
			})
	}))(t)
	status := testcheck.Must(handler.operations.Wait(t.Context(), operationID))(t)
	result := testcheck.Must(store.Query(t.Context(), overgodb.Query{
		Artifact: &modelID, Follow: overgodb.FollowChildren, MaxDepth: 1,
		MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema,
		MaxResults: 8,
		Projection: overgodb.ProjectArtifacts,
	}))(t)
	if len(result.Artifacts) != 2 || handler.observationErrors.Load() != 0 {
		t.Fatalf("observations=%d publication_errors=%d", len(result.Artifacts), handler.observationErrors.Load())
	}
	if len(status.Attempts) != 1 || status.Attempts[0].Kind() != artifact.KindEvidence {
		t.Fatalf("recipe-bound attempts = %v", status.Attempts)
	}
	if authority := handler.runtimeSessionsSnapshot().Authority; authority == nil || authority.RealizedResidency != recipe.RealizedOOMStreamed {
		t.Fatalf("runtime session lost actual residency: %+v", authority)
	}
	for _, descriptor := range result.Artifacts {
		content, found, err := artifact.ReadContent(t.Context(), store, descriptor.ID)
		if err != nil || !found {
			t.Fatalf("observation content=(%v,%v)", found, err)
		}
		if strings.Contains(string(content.Data), prompt) {
			t.Fatal("serving observation captured request text")
		}
		observation, err := runrecord.ParseServingObservation(content.Data)
		if err != nil || observation.RealizedResidency != recipe.RealizedOOMStreamed {
			t.Fatalf("serving residency was not observed: %+v, %v", observation, err)
		}
	}
	served := testcheck.Must(runrecord.RequireServingObservation(t.Context(), store, status.Attempts[0]))(t)
	// An attempt of an operation that failed and its retry, then two
	// observations committed without an attempt alias: one as a gate's
	// proof carries it, one sharing the retry's ordinal.
	retried := testutil.ArtifactID(t, artifact.KindEvidence, "serving-publication-retried-operation")
	failed := testcheck.Must(runrecord.PublishServingObservation(t.Context(), store, runrecord.ServingObservation{
		Model: modelID, Recipe: recipeID, Environment: served.Environment, Operation: retried, Task: recipe.TaskInference,
		Outcome: runrecord.OutcomeFailed, Failure: "execution_failed", StartedUnixNS: served.StartedUnixNS + 1,
	}))(t)
	retry := failed
	retry.ID, retry.Previous, retry.Attempt, retry.Outcome, retry.Failure, retry.StartedUnixNS = artifact.ID{}, failed.ID, failed.Attempt+1, runrecord.OutcomeSucceeded, "", failed.StartedUnixNS+1
	retry = testcheck.Must(runrecord.PublishServingObservation(t.Context(), store, retry))(t)
	proof, foreign := retry, retry
	proof.Operation, proof.Previous, proof.Attempt = artifact.ID{}, artifact.ID{}, 0
	foreign.MeasuredNS++
	for _, unaliased := range []runrecord.ServingObservation{proof, foreign} {
		unaliased = testcheck.Must(runrecord.NewServingObservation(unaliased))(t)
		content := testcheck.Must(unaliased.Content())(t)
		batch := testcheck.Must(artifact.NewDocumentBatch("serving/publication/unaliased/"+unaliased.ID.String(), []artifact.Content{content}, unaliased.Lineage(), nil))(t)
		testcheck.Must(artifact.CommitBatch(t.Context(), store, batch))(t)
	}
	listed := func() []artifact.ID {
		t.Helper()
		activity := testcheck.Must(handler.runtimeActivitySnapshot(t.Context()))(t)
		ids := make([]artifact.ID, len(activity.Activity))
		for index, item := range activity.Activity {
			ids[index] = item.ID
		}
		if activity.Count != len(ids) || activity.Truncated && len(ids) != handler.config.MaxStoredResponses {
			t.Fatalf("activity count %d truncated %v for %d attempts", activity.Count, activity.Truncated, len(ids))
		}
		return ids
	}
	attempts := listed()
	published := []artifact.ID{result.Artifacts[0].ID, result.Artifacts[1].ID}
	if len(attempts) != 4 || attempts[0] != retry.ID || attempts[1] != failed.ID || !slices.Contains(published, attempts[2]) || !slices.Contains(published, attempts[3]) || attempts[2] == attempts[3] {
		t.Fatalf("the activity lists %v, want the retry %s, the attempt it retried %s and the two published %v, each once", attempts, retry.ID, failed.ID, published)
	}
	// Attempts behind the page: a page's worth, then another.
	limit := handler.config.MaxStoredResponses
	behind := func() {
		t.Helper()
		for range limit {
			retry.StartedUnixNS++
			later := retry
			later.ID, later.Operation, later.Previous, later.Attempt = artifact.ID{}, artifact.ID{}, artifact.ID{}, 0
			testcheck.Must(runrecord.PublishServingObservation(t.Context(), store, later))(t)
		}
	}
	// read counts one activity read's allocations. Each starts from a sealed
	// store, as a served store's reads do after its checkpoint, so where the
	// page's bytes lie does not move the count.
	read := func() float64 {
		testcheck.Must(store.Snapshot(t.Context()))(t)
		return testing.AllocsPerRun(1, func() { testcheck.Must(handler.runtimeActivitySnapshot(t.Context()))(t) })
	}
	behind()
	if page := listed(); len(page) != limit {
		t.Fatalf("the activity lists %d attempts, want its bound %d", len(page), limit)
	}
	before := read()
	behind()
	if after := read(); after-before >= float64(limit) {
		t.Fatalf("%d attempts behind the activity's page add %.0f allocations to a read (%.0f to %.0f): it reads more than its page", limit, after-before, before, after)
	}
}

func TestRuntimeActivitySessionLedgerGUI(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	modelID := testutil.ArtifactID(t, artifact.KindModel, "runtime-view-model")
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "runtime-view-recipe")
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key:       "runtime/view/authorities",
		Artifacts: []artifact.Descriptor{{ID: modelID}, {ID: recipeID}},
	}); err != nil {
		t.Fatal(err)
	}
	handler := testcheck.Must(New(Config{
		ModelID: testModelID, MaxTokens: testMaxTokens, Repository: store, MaxStoredResponses: 1,
	}, &recipeInspectorGenerator{
		fakeGenerator: &fakeGenerator{},
		description: modelrecipe.RuntimeDescription{
			Task:     recipe.TaskInference,
			Identity: modelrecipe.ProgramIdentity{Model: modelID, Recipe: recipeID},
		},
	}))(t)
	defer handler.Close()
	completion := serveTestRequest(handler, http.MethodPost, "/v1/completions", `{"prompt":"runtime","max_tokens":1}`)
	if completion.Code != http.StatusOK {
		t.Fatalf("completion status=%d body=%s", completion.Code, completion.Body.String())
	}
	completion = serveTestRequest(handler, http.MethodPost, "/v1/completions", `{"prompt":"runtime-next","max_tokens":1}`)
	if completion.Code != http.StatusOK {
		t.Fatalf("second completion status=%d body=%s", completion.Code, completion.Body.String())
	}
	var sessions runtimeSessionsResponse
	response := serveTestRequest(handler, http.MethodGet, "/runtime/sessions", "")
	testcheck.NoError(t, strictjson.DecodeBytes(response.Body.Bytes(), &sessions))
	if response.Code != http.StatusOK || sessions.Session.Capacity != 1 || len(sessions.Slots) != 1 {
		t.Fatalf("sessions status=%d response=%+v", response.Code, sessions)
	}
	if sessions.Authority == nil || sessions.Authority.Model != modelID || sessions.Authority.Recipe != recipeID {
		t.Fatalf("runtime authority = %+v", sessions.Authority)
	}
	var activity runtimeActivityResponse
	response = serveTestRequest(handler, http.MethodGet, "/runtime/activity", "")
	testcheck.NoError(t, strictjson.DecodeBytes(response.Body.Bytes(), &activity))
	if response.Code != http.StatusOK || activity.Count != 1 || len(activity.Activity) != 1 || !activity.Truncated ||
		activity.Activity[0].Model != modelID || activity.Activity[0].Recipe != recipeID {
		t.Fatalf("activity status=%d response=%+v", response.Code, activity)
	}
}

func TestServingHardwareKeepsTheExpertLedger(t *testing.T) {
	t.Parallel()
	collector := servingHardwareCollector{clock: processmeasure.NewStopwatch(), api: memoryStatsReading(func() (devicestats.MemoryStats, error) {
		return devicestats.MemoryStats{CurrentBytes: 50, PeakBytes: 90, ExpertBytes: 40, PeakWithoutFillingExperts: 20}, nil
	})}
	collector.finish()
	var observation runrecord.ServingObservation
	collector.observe(&observation)
	if len(observation.Hardware) != 1 || observation.Resources.PeakDeviceBytes != 90 ||
		observation.Hardware[0].DeviceExpertBytes != 40 || observation.Hardware[0].DevicePeakWithoutFillingExperts != 20 {
		t.Fatalf("serving ledger = %+v", observation)
	}
}

func TestServingHardwareEvidenceUsesLifecycleBounds(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	modelID := testutil.ArtifactID(t, artifact.KindModel, "hardware-model")
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "hardware-recipe")
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key:       "serving/hardware/authorities",
		Artifacts: []artifact.Descriptor{{ID: modelID}, {ID: recipeID}},
	}); err != nil {
		t.Fatal(err)
	}
	generator := &recipeInspectorGenerator{
		fakeGenerator: &fakeGenerator{started: make(chan struct{}), release: make(chan struct{}), promptDuration: time.Nanosecond},
		description: modelrecipe.RuntimeDescription{
			Task:     recipe.TaskInference,
			Identity: modelrecipe.ProgramIdentity{Model: modelID, Recipe: recipeID},
		},
	}
	handler := testcheck.Must(New(Config{Repository: store}, generator))(t)
	defer handler.Close()
	responses := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		responses <- serveTestRequest(handler, http.MethodPost, "/v1/completions", `{"prompt":"hardware","max_tokens":1}`)
	}()
	<-generator.started
	wait := processmeasure.NewStopwatch()
	waited, err := wait.Elapsed()
	for waited == 0 && err == nil {
		waited, err = wait.Elapsed()
	}
	close(generator.release)
	response := <-responses
	testcheck.NoError(t, err)
	if response.Code != http.StatusOK {
		t.Fatalf("completion status=%d body=%s", response.Code, response.Body.String())
	}
	var observations []runrecord.ServingObservation
	_, err = overgodb.VisitDecodedDocuments(t.Context(), store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvidence, MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema,
		}}, Order: overgodb.DocumentOldestFirst,
	}, runrecord.ParseServingObservation, func(_ overgodb.DocumentView, observation runrecord.ServingObservation) error {
		observations = append(observations, observation)
		return nil
	})
	if err != nil || len(observations) != 1 {
		t.Fatalf("observations=%d err=%v", len(observations), err)
	}
	observation := observations[0]
	for _, phase := range observation.Phases {
		if phase.Phase == runrecord.PhaseDecode && phase.DurationNS > observation.MeasuredNS-waited {
			t.Errorf("decode %d includes the %d ns wait before prompt evaluation (request %d)", phase.DurationNS, waited, observation.MeasuredNS)
		}
	}
	wantStages := []runrecord.ServingHardwareStage{
		runrecord.ServingHardwareStart,
		runrecord.ServingHardwarePrefill,
		runrecord.ServingHardwareFinish,
	}
	expected := testcheck.Must(generator.DeviceMemoryStats())(t)
	if observation.Resources.PeakDeviceBytes != expected.PeakBytes || len(observation.Hardware) != len(wantStages) {
		t.Fatalf("hardware=%+v resources=%+v", observation.Hardware, observation.Resources)
	}
	for index, sample := range observation.Hardware {
		if sample.Stage != wantStages[index] || sample.DeviceCurrentBytes != expected.CurrentBytes ||
			sample.DevicePeakBytes != expected.PeakBytes || sample.DeviceAllocations != expected.Allocations {
			t.Fatalf("sample[%d]=%+v", index, sample)
		}
	}
	for _, test := range []struct {
		prompt, evaluated, total uint64
		want                     []runrecord.PhaseMetric
	}{
		{0, 0, 0, nil},
		{0, 0, 10, []runrecord.PhaseMetric{{Phase: runrecord.PhaseDecode, DurationNS: 10}}},
		{5, 0, 10, []runrecord.PhaseMetric{{Phase: runrecord.PhasePrefill, DurationNS: 5}, {Phase: runrecord.PhaseDecode, DurationNS: 5}}},
		{5, 8, 10, []runrecord.PhaseMetric{{Phase: runrecord.PhasePrefill, DurationNS: 5}, {Phase: runrecord.PhaseDecode, DurationNS: 2}}},
		{12, 15, 10, []runrecord.PhaseMetric{{Phase: runrecord.PhasePrefill, DurationNS: 10}}},
	} {
		if got := servingPhases(test.prompt, test.evaluated, test.total); !slices.Equal(got, test.want) {
			t.Errorf("phases(%d, %d, %d) = %+v, want %+v", test.prompt, test.evaluated, test.total, got, test.want)
		}
	}

}

type countingRecorder struct {
	*httptest.ResponseRecorder
	flushes chan struct{}
}

func (recorder *countingRecorder) Flush() {
	recorder.ResponseRecorder.Flush()
	select {
	case recorder.flushes <- struct{}{}:
	default:
	}
}

// losingMemory is a served model whose device answers its first memory reading and its first transfer counters, and
// refuses every one after each, under a request that is still live.
type losingMemory struct {
	*recipeInspectorGenerator
	readings   atomic.Int32
	executions atomic.Int32
}

func (memory *losingMemory) DeviceMemoryStats() (devicestats.MemoryStats, error) {
	if memory.readings.Add(1) > 1 {
		return devicestats.MemoryStats{}, errors.New("the device did not answer")
	}
	return memory.recipeInspectorGenerator.DeviceMemoryStats()
}

// DeviceExecutionStats answers the counters before an attempt and no reading after it.
func (memory *losingMemory) DeviceExecutionStats() (devicestats.ExecutionStats, error) {
	if memory.executions.Add(1) > 1 {
		return devicestats.ExecutionStats{}, errors.New("the device's counters did not answer")
	}
	return memory.recipeInspectorGenerator.DeviceExecutionStats()
}

// TestAServingObservationNamesWhatItLost holds a serving observation to everything its record lost
// (linux-evidence/serving-observation): a hardware sample the device gave no reading of was dropped, so the published
// peak device memory could read lower than the attempt held with no reason given; and an attempt whose record failed
// was counted (PublishFail) but kept nowhere a close reads. A completion whose device answers only its start sample
// is recorded with no sample and no peak, naming its prefill and finish samples as lost; and after an attempt whose
// record is refused, the next recorded attempt names it. A device whose transfer counters answer before an attempt and
// not after it leaves the attempt's transfers unmeasured, and the record names them as lost rather than a zero.
func TestAServingObservationNamesWhatItLost(t *testing.T) {
	t.Parallel()
	// served is a handler over a store of its own, serving model, and the raw records of the observations its store holds.
	served := func(name string, model func(*recipeInspectorGenerator) modelapi.Generator) (*Handler, func() []string) {
		t.Helper()
		store := overgodbtest.Open(t, t.TempDir())
		modelID := testutil.ArtifactID(t, artifact.KindModel, name+" model")
		recipeID := testutil.ArtifactID(t, artifact.KindRecipe, name+" recipe")
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "serving/lost/" + name, Artifacts: []artifact.Descriptor{{ID: modelID}, {ID: recipeID}}}))(t)
		inspector := &recipeInspectorGenerator{
			fakeGenerator: &fakeGenerator{promptDuration: time.Nanosecond},
			description:   modelrecipe.RuntimeDescription{Task: recipe.TaskInference, Identity: modelrecipe.ProgramIdentity{Model: modelID, Recipe: recipeID}},
		}
		handler := testcheck.Must(New(Config{Repository: store}, model(inspector)))(t)
		t.Cleanup(func() { testcheck.NoError(t, handler.Close()) })
		return handler, func() []string {
			t.Helper()
			result := testcheck.Must(store.Query(t.Context(), overgodb.Query{
				Artifact: &modelID, Follow: overgodb.FollowChildren, MaxDepth: 1,
				MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema,
				MaxResults: 8, Projection: overgodb.ProjectArtifacts,
			}))(t)
			var records []string
			for _, descriptor := range result.Artifacts {
				content, found, err := artifact.ReadContent(t.Context(), store, descriptor.ID)
				if err != nil || !found {
					t.Fatalf("observation %s reads (%t, %v)", descriptor.ID, found, err)
				}
				records = append(records, string(content.Data))
			}
			return records
		}
	}
	complete := func(handler *Handler) {
		t.Helper()
		if response := serveTestRequest(handler, http.MethodPost, "/v1/completions", `{"prompt":"lost","max_tokens":1}`); response.Code != http.StatusOK {
			t.Fatalf("completion status=%d body=%s", response.Code, response.Body.String())
		}
	}

	losing, records := served("losing", func(inspector *recipeInspectorGenerator) modelapi.Generator {
		return &losingMemory{recipeInspectorGenerator: inspector}
	})
	complete(losing)
	held := records()
	if len(held) != 1 {
		t.Fatalf("the losing model's store holds %d observations, want its one attempt", len(held))
	}
	observation := testcheck.Must(runrecord.ParseServingObservation([]byte(held[0])))(t)
	if len(observation.Hardware) != 0 || observation.Resources.PeakDeviceBytes != 0 ||
		!strings.Contains(held[0], `"lost"`) || !strings.Contains(held[0], "the prefill hardware sample") || !strings.Contains(held[0], "the finish hardware sample") ||
		!strings.Contains(held[0], "its host and device transfers, which the device did not read: the device's counters did not answer") ||
		observation.Resources.HostToDeviceBytes != 0 || observation.Resources.DeviceToHostBytes != 0 {
		t.Errorf("an attempt that lost its prefill and finish samples and its transfers is recorded with samples %+v, peak %d and resources %+v as %s; want none, and each named as lost",
			observation.Hardware, observation.Resources.PeakDeviceBytes, observation.Resources, held[0])
	}

	refusing, records := served("refusing", func(inspector *recipeInspectorGenerator) modelapi.Generator { return inspector })
	refused := runrecord.ServingObservation{
		Model: testutil.ArtifactID(t, artifact.KindModel, "refusing model"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "refusing recipe"), Task: recipe.TaskInference,
		Outcome: runrecord.OutcomeSucceeded, Failure: "a succeeded attempt no record holds a failure of", StartedUnixNS: time.Now().UnixNano(),
	}
	if id := refusing.publishServing(t.Context(), refused); id.Valid() {
		t.Fatalf("an attempt no record can hold was recorded as %s", id)
	}
	complete(refusing)
	held = records()
	if len(held) != 1 || !strings.Contains(held[0], `"lost"`) || !strings.Contains(held[0], "whose record failed") {
		t.Errorf("after an attempt whose record failed, the store holds %q; want the next attempt naming it", held)
	}
}

// TestALostAttemptIsNamedUnderItsOwnRecipe holds a lost serving attempt to its own recipe (serving-lost-recipe): its
// loss had been named in the next attempt the server recorded, whatever recipe that served, so the next recipe read
// unknown while the lost attempt's own recipe read complete, and a loss no later attempt carried was recorded nowhere.
// An attempt of another recipe than the one the handler serves whose record is refused is named in none of the served
// recipe's attempts, and is recorded under its own recipe as the handler closes: an attempt with no sample that names
// why it keeps none of its readings.
func TestALostAttemptIsNamedUnderItsOwnRecipe(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	modelID := testutil.ArtifactID(t, artifact.KindModel, "lost recipe model")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "lost recipe served")
	other := testutil.ArtifactID(t, artifact.KindRecipe, "lost recipe other")
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "serving/lost-recipe", Artifacts: []artifact.Descriptor{{ID: modelID}, {ID: served}, {ID: other}}}))(t)
	inspector := &recipeInspectorGenerator{
		fakeGenerator: &fakeGenerator{promptDuration: time.Nanosecond},
		description:   modelrecipe.RuntimeDescription{Task: recipe.TaskInference, Identity: modelrecipe.ProgramIdentity{Model: modelID, Recipe: served}},
	}
	handler := testcheck.Must(New(Config{Repository: store}, inspector))(t)
	// records are the observations the store holds of the model, by the recipe each served.
	records := func() map[artifact.ID][]runrecord.ServingObservation {
		t.Helper()
		result := testcheck.Must(store.Query(ctx, overgodb.Query{
			Artifact: &modelID, Follow: overgodb.FollowChildren, MaxDepth: 1,
			MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema,
			MaxResults: 8, Projection: overgodb.ProjectArtifacts,
		}))(t)
		byRecipe := map[artifact.ID][]runrecord.ServingObservation{}
		for _, descriptor := range result.Artifacts {
			observation := testcheck.Must(runrecord.RequireServingObservation(ctx, store, descriptor.ID))(t)
			byRecipe[observation.Recipe] = append(byRecipe[observation.Recipe], observation)
		}
		return byRecipe
	}
	// A record no store holds: a sample that holds more than its peak.
	lost := runrecord.ServingObservation{
		Model: modelID, Recipe: other, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: time.Now().UnixNano(), MeasuredNS: 2,
		Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwareFinish, ElapsedNS: 1, DeviceCurrentBytes: 2, DevicePeakBytes: 1}},
	}
	if id := handler.publishServing(ctx, lost); id.Valid() {
		t.Fatalf("an attempt no record can hold was recorded as %s", id)
	}
	if response := serveTestRequest(handler, http.MethodPost, "/v1/completions", `{"prompt":"lost","max_tokens":1}`); response.Code != http.StatusOK {
		t.Fatalf("completion status=%d body=%s", response.Code, response.Body.String())
	}
	held := records()
	if len(held[served]) != 1 || len(held[served][0].Lost) != 0 || len(held[other]) != 0 {
		t.Errorf("after an attempt of another recipe whose record failed, the served recipe holds %+v and the other %+v; want the served attempt naming no loss, and the other nothing yet", held[served], held[other])
	}
	testcheck.NoError(t, handler.Close())
	held = records()
	if len(held[other]) != 1 || len(held[other][0].Hardware) != 0 || held[other][0].Outcome != runrecord.OutcomeSucceeded ||
		!slices.ContainsFunc(held[other][0].Lost, func(why string) bool { return strings.HasPrefix(why, "its readings, since its record failed: ") }) {
		t.Errorf("once the handler closed, the other recipe holds %+v; want one succeeded attempt with no sample, naming that its record failed", held[other])
	}
	if len(held[served]) != 1 {
		t.Errorf("once the handler closed, the served recipe holds %d attempts; want its one", len(held[served]))
	}
}
