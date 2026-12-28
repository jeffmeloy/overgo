package main

import (
	"fmt"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestRSIDistillAndRetrievalIsolation distills a small wave and looks lessons up in it. A lesson holds the six fields
// from the records that stand, with its files, author, cost and the worker's own audited revision beside them, and a refused rank leaves none.
// The document is kept in a store under its schema, as a dependent of the reading that proves it, and distilled again
// it is the same document. A lookup cites a lesson that failed the task's own test first and then by shared words,
// and reads only what came before the task. A lesson of a sealed wave that repeats the task's every word moves no
// score. A withdrawn lesson and an expired one are each cited as if never distilled, and the document a lookup was
// pinned to before a withdrawal still reads as it did.
func TestRSIDistillAndRetrievalIsolation(t *testing.T) {
	ctx := t.Context()
	names := []string{"TestALaneYieldsToANewerCommit", "TestAReceiptNamesItsReading", "TestARefusedRank", "TestALaneYieldsBetweenTests", "TestARebuildKeepsEveryAlias"}
	said := []string{"lanes_test.go:10: the lane ran on after a newer commit was due; want it yielded", "receipt_test.go:7: the receipt names no reading", "", "lanes_test.go:31: the lane did not yield between two tests", "store_test.go:5: an alias was lost in the rebuild"}
	var tasks []repairTask
	var ledger []repairLedger
	var reading presenceReading
	panel := panelDocument{Panel: presencePanel, Wave: 1}
	for rank, name := range names {
		base := fmt.Sprint("base", rank)
		tasks = append(tasks, repairTask{Wave: 1, Base: base})
		ledger = append(ledger, repairLedger{Commit: fmt.Sprint("repair", rank), Proposer: "hosted", Cost: repairCost{Attempts: rank + 1}})
		r := panelRepair{Rank: rank, Refused: "no neighbor"}
		if said[rank] != "" {
			r = panelRepair{Rank: rank, Case: &presenceCase{Base: base, Checks: []string{"go test -run " + name}, Paths: []string{name + ".go"}}, Undo: []string{name}}
			reading.Attempts = append(reading.Attempts, presenceAttempt{Base: base, UndoOutput: said[rank] + "\n"})
		}
		panel.Repairs = append(panel.Repairs, r)
	}
	// What stands in for the search's reading in the store: the lessons depend on it.
	proof := testcheck.Must(artifact.JSONContent(presenceEvidence, said))(t)
	run := searchBaseline{Receipt: proof.Descriptor.ID, Audited: []auditedSolve{{Base: "base0", Revision: proof.Descriptor.ID}, {Base: "base1", Revision: proof.Descriptor.ID, Broke: []string{"TestANeighbor"}}}}
	diff := func(base, commit string, paths []string) ([]byte, error) {
		return []byte(base + commit + paths[0]), nil
	}
	d := testcheck.Must(distill(panel, tasks, ledger, reading, run, nil, diff))(t)
	want := repairLesson{
		Base: "base1", Symptom: said[1], Invariant: names[1], Fix: artifact.SHA256Hex([]byte("base1repair1" + names[1] + ".go")),
		Check: artifact.SHA256Hex([]byte("go test -run " + names[1])), Evidence: proof.Descriptor.ID,
		Wave: 1, Rank: 1, Commit: "repair1", Paths: []string{names[1] + ".go"}, Author: "hosted", Cost: repairCost{Attempts: 2},
	}
	if len(d.Lessons) != 4 || !reflect.DeepEqual(d.Lessons[1], want) || d.Lessons[0].Local != proof.Descriptor.ID {
		t.Fatalf("distilled %d lessons, the second %+v", len(d.Lessons), d.Lessons[1])
	}

	task := lessonTask{Wave: 2, Tests: []string{names[3]}, Output: "lanes_test.go:40: the lane ran on after a newer commit; want it yielded between tests"}
	stand := func(names []string) (map[string]bool, error) {
		declared := map[string]bool{}
		for _, name := range names {
			declared[name] = true
		}
		return declared, nil
	}
	index := curation.NewLexicalIndex(repairWords)
	lookup := func(d lessonDocument, task lessonTask, stands func([]string) (map[string]bool, error)) []citation {
		t.Helper()
		return cite(index, testcheck.Must(d.admitted(task, stands))(t), task, lessonCitations)
	}
	cited := lookup(d, task, stand)
	if len(cited) != 4 || cited[0] != (citation{"base3", true, cited[0].Score}) || cited[1].Base != "base0" || cited[1].Score <= cited[2].Score {
		t.Fatalf("the lookup cites %+v; want the lesson of the task's own test, then the one that shares its words", cited)
	}
	if early := lookup(d, lessonTask{Wave: 1, Rank: 3, Tests: task.Tests, Output: task.Output}, stand); len(early) != 2 || early[0].Base != "base0" || early[1].Base != "base1" {
		t.Fatalf("a task at rank 3 is cited %+v; want only the lessons before it", early)
	}
	// Two lessons of the same words: the one whose repair touched the file the task's output names comes first.
	alike := []repairLesson{{Base: "elsewhere", Symptom: "the count is wrong", Paths: []string{"internal/store/alias.go"}}, {Base: "touched", Symptom: "the count is wrong", Paths: []string{"internal/landing/yield.go"}}}
	if got := cite(index, alike, lessonTask{Output: "yield_test.go:7: the count is wrong"}, lessonCitations); len(got) != 2 || got[0].Base != "touched" {
		t.Fatalf("a task whose output names a repaired file is cited %+v; want that repair's lesson first", got)
	}
	ties := []repairLesson{{Base: "z", Symptom: "yield"}, {Base: "a", Symptom: "yield"}}
	if got := cite(index, ties, lessonTask{Output: "yield"}, lessonCitations); len(got) != 2 || got[0].Base != "a" || got[1].Base != "z" || got[0].Score != got[1].Score {
		t.Fatalf("lessons tied on score must be ordered by base: %+v", got)
	}
	if got := cite(index, ties, lessonTask{Output: "absent"}, lessonCitations); got != nil {
		t.Fatalf("a miss cited %+v", got)
	}
	sealed := lessonDocument{Lessons: append(slices.Clone(d.Lessons), repairLesson{Base: "sealed", Symptom: strings.Repeat(task.Output+" ", 3), Invariant: names[3], Wave: 2})}
	if got := lookup(sealed, task, stand); !reflect.DeepEqual(got, cited) {
		t.Fatalf("a sealed wave's lesson moved the citations to %+v", got)
	}

	// Rank 0 as if it had never been distilled: refused in the panel.
	without := panel
	without.Repairs = slices.Clone(panel.Repairs)
	without.Repairs[0] = panelRepair{Refused: "no neighbor"}
	never := lookup(testcheck.Must(distill(without, tasks, ledger, reading, run, nil, diff))(t), task, stand)
	taken := testcheck.Must(distill(panel, tasks, ledger, reading, run, map[string]string{"base0": "its repair was reverted"}, diff))(t)
	expired := func(names []string) (map[string]bool, error) {
		declared, err := stand(names)
		delete(declared, "TestALaneYieldsToANewerCommit")
		return declared, err
	}
	if withdrawn, lapsed := lookup(taken, task, stand), lookup(d, task, expired); len(never) != 3 || !reflect.DeepEqual(withdrawn, never) || !reflect.DeepEqual(lapsed, never) {
		t.Fatalf("without rank 0 the lookup cites %+v; withdrawn it cites %+v and expired %+v", never, withdrawn, lapsed)
	}
	if _, err := distill(panel, tasks, ledger, reading, run, map[string]string{"base2": "refused"}, diff); err == nil {
		t.Fatal("a withdrawal of a rank that left no lesson was accepted")
	}

	path, alias := filepath.Join(t.TempDir(), "store"), "evaluation.repair-lessons.test"
	store := testcheck.Must(overgodb.Create(path))(t)
	testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{Key: "reading", Contents: []artifact.Content{proof}}))(t)
	testcheck.NoError(t, store.Close())
	first := testcheck.Must(artifact.JSONContent(lessonEvidence, d))(t)
	again := testcheck.Must(artifact.JSONContent(lessonEvidence, testcheck.Must(distill(panel, tasks, ledger, reading, run, nil, diff))(t)))(t)
	second := testcheck.Must(artifact.JSONContent(lessonEvidence, taken))(t)
	testcheck.NoError(t, keepEvidence(ctx, path, "lessons/", again, alias, artifact.ID{}, proof.Descriptor.ID))
	testcheck.NoError(t, keepEvidence(ctx, path, "lessons/", second, alias, first.Descriptor.ID, proof.Descriptor.ID))
	db := overgodbtest.OpenReadOnly(t, path)
	live, _, err := db.ResolveAlias(ctx, alias)
	testcheck.NoError(t, err)
	pinned := testcheck.Must(artifact.RequireJSON[lessonDocument](ctx, db, lessonEvidence, first.Descriptor.ID))(t)
	if again.Descriptor.ID != first.Descriptor.ID || live != second.Descriptor.ID || !reflect.DeepEqual(lookup(pinned, task, stand), cited) {
		t.Fatalf("distilled again the document is %s, the alias names %s after the withdrawal, and the document pinned before it cites %+v", again.Descriptor.ID, live, lookup(pinned, task, stand))
	}
	var kept []artifact.ID
	for _, lineage := range testcheck.Must(db.Children(ctx, proof.Descriptor.ID))(t) {
		kept = append(kept, lineage.Child)
	}
	if !slices.Contains(kept, first.Descriptor.ID) || !slices.Contains(kept, second.Descriptor.ID) {
		t.Fatalf("the reading's dependents are %v; want both documents", kept)
	}
}
