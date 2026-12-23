package main

import (
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// TestTheWorkersScopeIsReadFromTheBase holds the kept scope table to the frozen panel, by its own reading. Every
// scorable repair is read under five scopes, the known repair's files first and each scope read from the base wider
// than the last, so a wider scope holds every repair a narrower one does. The counts say what a scope read from the
// base costs before any worker runs: how many known fixes fit inside it. The run beside them is the qualified
// worker's, assigned the files of the check's packages, on each repair that scope holds and each the search credited.
// It counts a solve only where its audit left the patch standing.
func TestTheWorkersScopeIsReadFromTheBase(t *testing.T) {
	const scopes = "; the scorable repairs alone, each read at its base under five scopes: the production files the known repair changes, then the production and embedded files of the packages its checks test, of those and the module's packages they import, of those and what these import, and of every package of the module the checks reach; a scope holds a repair when every file the repair changes is in it, and shows it when the qualified worker's first request, built as its source builds it, excerpts a file or a line the repair changes"
	const ran = "; then the qualified worker once, in rank order, on each repair the check's packages hold and each the search credited, assigned the files of the check's packages as the base lists them"
	reaches := []string{"the known repair's files", "the check's packages", "one import away", "two imports away", "every import"}
	var table struct {
		Panel, Rule string
		Search      artifact.ID
		Repairs     []struct {
			Rank     int
			Exposure string
			Credited bool
			Scopes   []struct {
				Reach          string
				Files, Listing int
				Holds, Change  bool
			}
		}
		Run *searchBaseline
	}
	testcheck.NoError(t, jsonfile.DecodeStrict("repair_scope.json", &table))
	panel := testcheck.Must(frozenPanel())(t)
	if table.Panel != presencePanel || table.Rule != panel.Rule+scopes || table.Search == (artifact.ID{}) {
		t.Fatalf("the scopes were not read of the frozen panel as its search scored it: %q", table.Rule)
	}
	var scorable []int
	for _, r := range panel.Repairs {
		if r.Case != nil {
			scorable = append(scorable, r.Rank)
		}
	}
	holds, due := make([]int, len(reaches)), 0
	for i, r := range table.Repairs {
		if i >= len(scorable) || r.Rank != scorable[i] || r.Exposure != panel.Repairs[r.Rank].Exposure || len(r.Scopes) != len(reaches) {
			t.Fatalf("the table's repair %d is rank %d under %d scopes", i, r.Rank, len(r.Scopes))
		}
		for at, scope := range r.Scopes {
			wider := at < 2 || scope.Files >= r.Scopes[at-1].Files && (scope.Holds || !r.Scopes[at-1].Holds)
			if scope.Reach != reaches[at] || scope.Files <= 0 || at == 0 && !scope.Holds || !wider {
				t.Fatalf("rank %d under %s assigns %d files and holds its repair: %t", r.Rank, scope.Reach, scope.Files, scope.Holds)
			}
			if scope.Holds {
				holds[at]++
			}
		}
		if r.Scopes[1].Holds || r.Credited {
			due++
		}
	}
	if len(table.Repairs) != len(scorable) || !slices.Equal(holds, []int{73, 33, 51, 51, 51}) {
		t.Fatalf("%d repairs are read, and the scopes hold %v of them", len(table.Repairs), holds)
	}
	run := table.Run
	if run == nil {
		t.Fatal("no run under a scope read from the base is kept")
	}
	if p := run.Protocol; p.Panel != presencePanel || p.Rule != table.Rule+ran || p.Search.DigestHex() != freshWorker || p.Information != panel.Shows || p.Wall != panel.Budget {
		t.Fatalf("the run is worker %s at level %q for %v a task", p.Search, p.Information, p.Wall)
	}
	if run.Attempts != due || run.Reused != 0 || run.Receipt == (artifact.ID{}) || len(run.Audited) != run.Solved {
		t.Fatalf("the run counts %d attempts of %d due, and %d of its %d solves are audited", run.Attempts, due, len(run.Audited), run.Solved)
	}
}
