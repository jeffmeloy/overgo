package main

import (
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestARunIsComparedWithAnEarlierCommitsRecord holds a run to the record of an earlier commit (SQA-524), the record its
// contracts join and against which it reaches and chooses its cells: with an earlier commit's record and, published
// after it, a partial one of the checked-out commit, as a cycle whose cells failed publishes, a run at that commit is
// compared with the earlier one, as its first attempt was, so the cell that failed is reached and chosen again.
// Compared with its own partial record, a retry had found nothing changed, measured no cell, and dropped a failed first
// reading whose model and task another cell's reading there answered, while its cells phase passed. With only its own
// commit's record, every cell is reached; outside a checkout, the newest record is the one. A record another machine
// published, or one that names none, is no record of this machine's: the first Linux scorecard had reached its cells
// from a Windows one and kept 159 Windows readings (linux-baseline).
func TestARunIsComparedWithAnEarlierCommitsRecord(t *testing.T) {
	t.Parallel()
	root, head := fixtureRepository(t)
	store, at := t.TempDir(), time.Date(2026, time.November, 28, 3, 0, 0, 0, time.UTC)
	overgodbtest.Create(t, store)
	here := testcheck.Must(runrecord.ThisMachine())(t)
	before := strings.Repeat("b", 40)
	testcheck.Must(scorecard.Publish(scorecard.Directory(store), at.Add(-2*time.Hour), scorecard.Record{Commit: before, Machine: runrecord.Machine{Host: "AI", OS: "windows", Arch: "amd64"}}))(t)
	testcheck.Must(scorecard.Publish(scorecard.Directory(store), at.Add(-time.Hour), scorecard.Record{Commit: before}))(t)
	from := testcheck.Must(reachedFrom(t.Context(), root, store))(t)
	if from != nil {
		t.Errorf("beside records of another machine and of none, a run is compared with %+v; want no record, every cell reached", from)
	}
	// A model the list does not choose is measured where this machine holds no reading of it (SQA-696).
	unchosen := Selected{ModelValidation: ModelValidation{Model: testutil.ArtifactID(t, artifact.KindModel, "windows-only"), Kind: recipe.TaskVideoGen, Validation: videoUserSize}}
	if kept := (Plan{Run: []Selected{unchosen}}).Chosen(func(ModelValidation) bool { return false }, from); len(kept.Run) != 1 {
		t.Errorf("a model read only on another machine is left out of a run here: %+v", kept.NotChosen)
	}
	testcheck.Must(scorecard.Publish(scorecard.Directory(store), at, scorecard.Record{Commit: head, Machine: here}))(t)
	if from := testcheck.Must(reachedFrom(t.Context(), root, store))(t); from != nil {
		t.Errorf("with only its own commit's record, a run is compared with %q; want no record, every cell reached", from.Commit)
	}
	testcheck.Must(scorecard.Publish(scorecard.Directory(store), at.Add(time.Hour), scorecard.Record{Commit: before, Machine: here}))(t)
	testcheck.Must(scorecard.Publish(scorecard.Directory(store), at.Add(2*time.Hour), scorecard.Record{Commit: head, Machine: here}))(t)
	if from := testcheck.Must(reachedFrom(t.Context(), root, store))(t); from == nil || from.Commit != before {
		t.Errorf("a retry beside its own partial record is compared with %v; want the earlier commit's record %s", from, before)
	}
	if from := testcheck.Must(reachedFrom(t.Context(), t.TempDir(), store))(t); from == nil || from.Commit != head {
		t.Errorf("outside a checkout a run is compared with %v; want the newest record, of %s", from, head)
	}
}
