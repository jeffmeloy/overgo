package evaluation

import (
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestScoredCommitIsUnknownForAnUnreadableReceipt holds the commit a carried quality names as
// the one that scored it to a chain that can be read all the way: a run that reports a replay
// receipt the store cannot read is not a run that scored its own cases, so the chain through
// it names no commit, where it used to stop at that run and name its own; an intact chain still
// names the first run, and a run that scored its own cases names itself.
func TestScoredCommitIsUnknownForAnUnreadableReceipt(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	platform := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "windows", Arch: "amd64", Device: "cpu", Backend: "host", Driver: "fixture"}))(t)
	batch := testcheck.Must(platform.Batch("scored/environment"))(t)
	if _, err := store.Commit(ctx, batch); err != nil {
		t.Fatal(err)
	}
	recipe, dataset := planID(t, artifact.KindRecipe, "scored commit recipe"), planID(t, artifact.KindDataset, "scored commit dataset")

	// evaluated commits a run at the commit that reports output, a report of its own when it is
	// zero, and the evaluation of it.
	plan := planID(t, artifact.KindProfile, "scored commit plan")
	if _, err := store.Commit(ctx, artifact.Batch{Key: "scored/plan", Artifacts: []artifact.Descriptor{{ID: plan}, {ID: recipe}, {ID: dataset}}}); err != nil {
		t.Fatal(err)
	}
	evaluated := func(commit string, output artifact.ID) artifact.ID {
		t.Helper()
		if !output.Valid() {
			output = planID(t, artifact.KindEvaluation, commit+" own report")
			if _, err := store.Commit(ctx, artifact.Batch{Key: "scored/report/" + commit, Artifacts: []artifact.Descriptor{{ID: output}}}); err != nil {
				t.Fatal(err)
			}
		}
		run, err := runrecord.NewBoundRun(recipe, runrecord.OutcomeSucceeded, []artifact.ID{plan}, []artifact.ID{output}, "", strings.Repeat(commit, 40), platform.ID, 1, nil)
		testcheck.NoError(t, err)
		content := testcheck.Must(run.Content())(t)
		batch := testcheck.Must(artifact.NewDocumentBatch("scored/run/"+commit, []artifact.Content{content}, run.Lineage(), nil))(t)
		if _, err := store.Commit(ctx, batch); err != nil {
			t.Fatal(err)
		}
		record := testcheck.Must(runrecord.NewEvaluation(recipe, run.ID, dataset, []runrecord.Metric{{Name: "accuracy", Value: 0.5, Direction: runrecord.DirectionMaximize}}))(t)
		if batch, err = evaluationRecordBatch("scored/evaluation/"+commit, record); err != nil {
			t.Fatal(err)
		}
		if _, err := store.Commit(ctx, batch); err != nil {
			t.Fatal(err)
		}
		return record.ID
	}
	// A readable receipt carries the record it names, and an unreadable one is a descriptor of the
	// receipt schema whose content the store does not hold.
	readable := func(label string, carried artifact.ID) artifact.ID {
		t.Helper()
		document := testcheck.Must(replayReceiptCodec().NewInitial(ReplayReceipt{
			Version: artifact.InitialDocumentVersion, Plan: plan, Carried: carried,
			Report: planID(t, artifact.KindEvaluation, label+" report"), Replay: planID(t, artifact.KindEvaluation, label+" replay"), Cases: []int{0, 3},
		}))(t)
		batch := testcheck.Must(replayReceiptCodec().Batch("scored/receipt/"+label, document, nil, nil))(t)
		if _, err := store.Commit(ctx, batch); err != nil {
			t.Fatal(err)
		}
		return document.ID
	}
	unreadable := func(label string) artifact.ID {
		t.Helper()
		id := planID(t, artifact.KindEvaluation, label+" unreadable receipt")
		if _, err := store.Commit(ctx, artifact.Batch{Key: "scored/receipt/" + label, Artifacts: []artifact.Descriptor{{ID: id, Schema: ReplayReceiptSchema}}}); err != nil {
			t.Fatal(err)
		}
		return id
	}

	first := evaluated("a", artifact.ID{})
	second := evaluated("b", readable("b", first))
	third := evaluated("c", readable("c", second))
	brokenReceipt := unreadable("d")
	broken := evaluated("d", brokenReceipt)
	beyond := evaluated("e", readable("e", broken))

	for name, test := range map[string]struct {
		carried artifact.ID
		want    string
		unread  bool
	}{
		"a run that scored its own cases":       {first, strings.Repeat("a", 40), false},
		"a chain of two carries":                {third, strings.Repeat("a", 40), false},
		"a run whose receipt cannot be read":    {broken, "", true},
		"a chain through an unreadable receipt": {beyond, "", true},
	} {
		if got, err := scoredCommit(ctx, store, test.carried); got != test.want || (err != nil) != test.unread {
			t.Errorf("%s: scored at %q (%v), want %q, unread %t", name, got, err, test.want, test.unread)
		}
	}
	// The summary of a record whose run reports a receipt that cannot be read names that receipt: its result is carried,
	// from a run no commit names. It once named none, and the reading stood on the carrying run's commit as its own.
	record := testcheck.Must(runrecord.RequireEvaluation(ctx, store, broken))(t)
	if summary := recordExecution(ctx, store, record); summary.Carried != brokenReceipt || summary.ScoredCommit != "" || summary.ExecutionKnown ||
		len(summary.Unknown) != 1 || !strings.HasPrefix(summary.Unknown[0], "its execution: ") {
		t.Errorf("a record whose receipt cannot be read: carried %s scored at %q known %v unknown %q, want carried %s from no known run, saying why",
			summary.Carried, summary.ScoredCommit, summary.ExecutionKnown, summary.Unknown, brokenReceipt)
	}
}
