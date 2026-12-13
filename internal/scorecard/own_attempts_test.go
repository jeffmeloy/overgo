package scorecard

import (
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestATimedCellReachesItsAttempts holds what OwnAttempts says of a cell's attempts to what a measurement run needs to
// keep measuring it until its cells hold enough (cmd/validate measureYoung, SQA-766): the newest attempt its cells read,
// which each attempt they read replaces, and not the count of its run, which a cycle resumed at a newer commit starts
// from one again. A cell two attempts of which ran at the commit before reads a newer one at the newer commit as one
// attempt of its run, and names that attempt; an attempt set aside as measured beside other work names nothing new, so
// it is taken again, and the cell is judged once its run at the newer commit holds three and its cells five. A training
// session is judged by one of its run and five of its own, and a request at a person's size the same way, beside the
// cell of its model's verified request. An attempt that lost part of its record reads nothing (SQA-820): five such had
// judged a cell, which now holds none of them in its run and is not judged, and a complete attempt after them is one.
func TestATimedCellReachesItsAttempts(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	environment := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "own-attempts-model")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "own-attempts-served")
	session := testutil.ArtifactID(t, artifact.KindRecipe, "own-attempts-session")
	lossy := testutil.ArtifactID(t, artifact.KindRecipe, "own-attempts-lossy")
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "own-attempts/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: served}, {ID: session}, {ID: lossy}}}))(t)
	testcheck.Must(store.Commit(ctx, testcheck.Must(environment.Batch("own-attempts/environment"))(t)))(t)
	before, now := strings.Repeat("b", 40), strings.Repeat("a", 40)
	started, losing := int64(0), false
	// attempt records one attempt of a recipe on a fresh load under this machine's environment, at the code a run ran:
	// a training session's for the session, one at a person's size where sized says so, and one that lost its finish
	// sample while losing says so.
	attempt := func(recipeID artifact.ID, commit string, sized bool) artifact.ID {
		t.Helper()
		started++
		took := uint64(time.Second)
		observation := runrecord.ServingObservation{
			Model: model, Recipe: recipeID, Environment: environment.ID, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: started, MeasuredNS: took, Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: took}},
			CodeCommit: commit, UserSize: sized,
		}
		if recipeID == session {
			observation.Task = recipe.TaskTraining
		}
		if losing {
			observation.Lost = []string{"the finish hardware sample, which the device did not give: refused"}
		}
		return testcheck.Must(runrecord.PublishServingObservation(ctx, store, observation))(t).ID
	}
	// holds checks what OwnAttempts says of a cell now.
	holds := func(step string, recipeID artifact.ID, sized bool, newest artifact.ID, held int, judged bool) {
		t.Helper()
		testcheck.NoError(t, store.Refresh(ctx))
		own := testcheck.Must(OwnAttempts(ctx, store))(t)
		if got := own(recipeID, sized); got.Newest != newest || got.Held != held || got.Judged != judged {
			t.Errorf("%s: OwnAttempts = %s, %d, %t; want newest %s, %d of its run, judged %t", step, got.Newest, got.Held, got.Judged, newest, held, judged)
		}
	}
	attempt(served, before, false)
	last := attempt(served, before, false)
	holds("two attempts at the commit before", served, false, last, 2, false)
	resumed := attempt(served, now, false)
	holds("resumed at a newer commit", served, false, resumed, 1, false)
	contended := attempt(served, now, false)
	testcheck.Must(SetAsideContended(ctx, store, []artifact.ID{contended}, []string{"compile"}))(t)
	holds("an attempt set aside", served, false, resumed, 1, false)
	second := attempt(served, now, false)
	holds("two of the newer commit's run", served, false, second, 2, false)
	last = attempt(served, now, false)
	holds("three of its run and five of its own", served, false, last, 3, true)
	sized := attempt(served, now, true)
	holds("a request at a person's size", served, true, sized, 1, false)
	holds("its verified request beside it", served, false, last, 3, true)
	for range 4 {
		sized = attempt(served, now, true)
	}
	holds("five at a person's size", served, true, sized, 5, true)
	first := attempt(session, before, false)
	holds("a session at the commit before", session, false, first, 1, false)
	for range 3 {
		last = attempt(session, now, false)
	}
	holds("four sessions", session, false, last, 3, false)
	last = attempt(session, now, false)
	holds("five sessions", session, false, last, 4, true)
	losing = true
	for range 5 {
		last = attempt(lossy, now, false)
	}
	holds("five attempts that lost a sample", lossy, false, last, 0, false)
	losing = false
	last = attempt(lossy, now, false)
	holds("a complete attempt after them", lossy, false, last, 1, false)
}

// TestAnAttemptThatTimesNoLoadJoinsItsRun holds a recipe whose attempts time no load apart, as RxBrain's picture
// questions do, to a run and repeats of its own (servingByRecipe, SQA-777): each older attempt that timed none joins the
// newest, so five of a run are five its cells hold, which judge them; the newest had stood alone, so its run held one
// attempt however many it took. Where an older attempt timed its load, that one is the measurement still, and the newer
// ones that timed none, requests a resident session served, join nothing.
func TestAnAttemptThatTimesNoLoadJoinsItsRun(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	environment := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "no-load-model")
	asked := testutil.ArtifactID(t, artifact.KindRecipe, "no-load-asked")
	resident := testutil.ArtifactID(t, artifact.KindRecipe, "no-load-resident")
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "no-load/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: asked}, {ID: resident}}}))(t)
	testcheck.Must(store.Commit(ctx, testcheck.Must(environment.Batch("no-load/environment"))(t)))(t)
	now := strings.Repeat("a", 40)
	started := int64(0)
	// attempt records one attempt of a recipe at the code a run ran, timing its load apart where timed says so.
	attempt := func(recipeID artifact.ID, timed bool) artifact.ID {
		t.Helper()
		started++
		observation := runrecord.ServingObservation{
			Model: model, Recipe: recipeID, Environment: environment.ID, Task: recipe.TaskVQA, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: started, MeasuredNS: uint64(time.Second), CodeCommit: now,
		}
		if timed {
			observation.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Second)}}
		}
		return testcheck.Must(runrecord.PublishServingObservation(ctx, store, observation))(t).ID
	}
	holds := func(step string, recipeID artifact.ID, want Own) {
		t.Helper()
		testcheck.NoError(t, store.Refresh(ctx))
		if got := testcheck.Must(OwnAttempts(ctx, store))(t)(recipeID, false); got != want {
			t.Errorf("%s: OwnAttempts = %+v, want %+v", step, got, want)
		}
	}
	var last artifact.ID
	for range 4 {
		last = attempt(asked, false)
	}
	holds("four attempts that timed no load", asked, Own{Newest: last, Run: now, Held: 4, RunNeeds: recentAttempts, Readings: 4, ReadingsNeed: fewestReadings})
	last = attempt(asked, false)
	holds("five of them", asked, Own{Newest: last, Run: now, Held: 5, RunNeeds: recentAttempts, Readings: 5, ReadingsNeed: fewestReadings, Judged: true})
	measured := attempt(resident, true)
	for range 5 {
		attempt(resident, false)
	}
	holds("requests a resident session served after a measured load", resident, Own{Newest: measured, Run: now, Held: 1, RunNeeds: recentAttempts, Readings: 1, ReadingsNeed: fewestReadings})
}
