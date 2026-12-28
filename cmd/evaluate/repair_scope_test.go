package main

import (
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/curation"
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

// TestTheWorkersScopeNamesFilesBeyondItsPackages holds the named scope to its rule on a small tree, and the kept table
// to the frozen panel and to the scope table before it. The files the failing test's own source names are added to a
// listing in rank order while they fit in as many listing bytes again: a test that did not fail lends no word, a file
// already listed is not listed or charged again, a test file is never listed, and a tree without the failing test is
// refused. In the table every scorable repair is read under the check's packages, exactly as the scope table read it,
// and then under the named scope, which lists no more than twice the bytes and holds every repair the packages hold.
// The counts are what the scope buys before any worker runs.
func TestTheWorkersScopeNamesFilesBeyondItsPackages(t *testing.T) {
	tree := t.TempDir()
	for name, text := range map[string]string{
		"internal/lane/lane.go":        "package lane\n\n// Run runs a lane until a newer commit yields it.\nfunc Run() {}\n",
		"internal/lane/longer_name.go": "package lane\n\nfunc Stop() {}\n",
		"internal/lane/lane_test.go":   "package lane\n\nfunc TestALaneYieldsToANewerCommit(t *testing.T) {\n\tif !scheduler.Yield(newerCommit) {\n\t\tt.Fatal(\"the lane ran on\")\n\t}\n}\n\nfunc TestABalanceIsKept(t *testing.T) { ledger.Balance() }\n",
		"internal/scheduler/yield.go":  "package scheduler\n\n// Yield stops a lane when a newer commit is due.\nfunc Yield(commit string) bool { return commit != \"\" }\n",
		"internal/scheduler/commit.go": "package scheduler\n\n// newer orders one commit after another.\nfunc newer(commit string) bool { return true }\n",
		"internal/scheduler/x_test.go": "package scheduler\n\nfunc TestYield(t *testing.T) { Yield(\"a newer commit\") }\n",
		"internal/ledger/b.go":         "package ledger\n\nfunc Balance() {}\n",
		"cmd/tool/notes.txt":           "a lane yields to a newer commit",
	} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(tree, filepath.Dir(name)), 0o700))
		testcheck.NoError(t, os.WriteFile(filepath.Join(tree, name), []byte(text), 0o600))
	}
	listed := []string{"internal/lane/lane.go", "internal/lane/longer_name.go"}
	index := curation.NewLexicalIndex(repairWords)
	reach := testcheck.Must(namedReach(index, tree, listed, []string{"TestALaneYieldsToANewerCommit"}))(t)
	if want := append(slices.Clone(listed), "internal/scheduler/yield.go"); !slices.Equal(reach, want) {
		t.Fatalf("the named scope lists %v; want %v, the one named file that fits", reach, want)
	}
	if other := testcheck.Must(namedReach(index, tree, listed, []string{"TestABalanceIsKept"}))(t); !slices.Equal(other, append(slices.Clone(listed), "internal/ledger/b.go")) {
		t.Fatalf("another failing test names %v", other)
	}
	if _, err := namedReach(index, tree, listed, []string{"TestNoSuchTest"}); err == nil {
		t.Fatal("a tree without the failing test was given a scope")
	}

	// With room for one file, tied scores pick the earlier path. Once both
	// files disappear no posting from the old tree may widen the scope.
	for _, name := range []string{"z", "a"} {
		testcheck.NoError(t, os.WriteFile(filepath.Join(tree, "cmd/tool", name+".go"), []byte("package tool\nfunc Nebula() {}\n"), 0600))
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(tree, "cmd/tool/x_test.go"), []byte("package tool\nfunc TestNebula() {}\n"), 0600))
	one := listed[:1]
	if got := testcheck.Must(namedReach(index, tree, one, []string{"TestNebula"}))(t); !slices.Equal(got, []string{"cmd/tool/a.go", one[0]}) {
		t.Fatalf("tied paths: %v", got)
	}
	for _, name := range []string{"z", "a"} {
		testcheck.NoError(t, os.Remove(filepath.Join(tree, "cmd/tool", name+".go")))
	}
	if got := testcheck.Must(namedReach(index, tree, one, []string{"TestNebula"}))(t); !slices.Equal(got, one) {
		t.Fatalf("a miss widened the scope: %v", got)
	}

	type reading struct {
		Reach          string
		Files, Listing int
		Holds, Change  bool
	}
	type table struct {
		Panel, Rule string
		Search      artifact.ID
		Repairs     []struct {
			Rank     int
			Exposure string
			Credited bool
			Scopes   []reading
		}
		Run *searchBaseline
	}
	var named, before table
	testcheck.NoError(t, jsonfile.DecodeStrict("repair_reach.json", &named))
	testcheck.NoError(t, jsonfile.DecodeStrict("repair_scope.json", &before))
	if named.Panel != presencePanel || !strings.HasPrefix(named.Rule, testcheck.Must(frozenPanel())(t).Rule+"; the scorable repairs alone, each read at its base under two scopes") || named.Search != before.Search || len(named.Repairs) != len(before.Repairs) {
		t.Fatalf("the named scope was not read of the panel the scope table read: %d repairs under %q", len(named.Repairs), named.Rule)
	}
	holds, credited, unspent := 0, 0, 0
	for i, r := range named.Repairs {
		was := before.Repairs[i]
		// The named table runs no sandbox, so it reads no first excerpt.
		was.Scopes[1].Change = false
		if r.Rank != was.Rank || r.Exposure != was.Exposure || r.Credited != was.Credited || len(r.Scopes) != 2 || r.Scopes[0] != was.Scopes[1] {
			t.Fatalf("rank %d is not read under the check's packages as the scope table read rank %d", r.Rank, was.Rank)
		}
		packages, scope := r.Scopes[0], r.Scopes[1]
		if scope.Reach != "the check's packages and the files its failing tests name" || scope.Files < packages.Files || scope.Listing > 2*packages.Listing || packages.Holds && !scope.Holds {
			t.Fatalf("rank %d under the named scope lists %d files in %d bytes and holds its repair: %t", r.Rank, scope.Files, scope.Listing, scope.Holds)
		}
		if scope.Holds {
			holds++
			if r.Credited {
				credited++
			}
			if r.Exposure != "spent" {
				unspent++
			}
		}
	}
	if holds != 47 || credited != 14 || unspent != 31 {
		t.Fatalf("the named scope holds %d repairs, %d of those the search credited and %d of the unspent", holds, credited, unspent)
	}
}

// TestTheWorkerRequalifiesUnderTheNamedScope holds the run the named table keeps to the frozen panel and reads it
// against the run under the check's packages, repair by repair. Both are the qualified worker's, alike in everything
// but the files each task lists, so a repair both runs scored is a pair, and the pairs that differ say what the wider
// listing bought and what it cost: two unpaired counts on 29 repairs differ by two or three solves by chance alone.
// The pairs are read apart by what the scopes hold (both, the named scope alone, neither) and by whether the worker
// had been shown the repair, and the repairs only the named run scored are counted beside them. The bar was set
// before the run: the second wave takes the named scope when the unspent pairs gain at least what they lose, over
// all of them and over those both scopes hold. It did not meet it. Where both scopes hold the fix the wider listing
// lost three credits of six and gained none, the fixes it newly holds gained two, and none of the ten repairs it
// alone scores was credited: the second wave is spent under the check's packages.
func TestTheWorkerRequalifiesUnderTheNamedScope(t *testing.T) {
	const ran = "; then the qualified worker once, in rank order, on each repair the named scope holds and each the search credited, assigned the files of that scope as the base lists them"
	var named, before scopeDocument
	testcheck.NoError(t, jsonfile.DecodeStrict("repair_reach.json", &named))
	testcheck.NoError(t, jsonfile.DecodeStrict("repair_scope.json", &before))
	run, was := named.Run, before.Run
	if run == nil || was == nil {
		t.Fatal("no run under the named scope is kept beside the run under the check's packages")
	}
	if p := run.Protocol; p.Rule != named.Rule+ran || !was.Protocol.identical(p) || p.Search.DigestHex() != freshWorker || run.Reused != 0 || len(run.Audited) != run.Solved {
		t.Fatalf("the run is not the qualified worker's own, alike in everything but its cases: worker %s under %q, %d of %d solves audited", p.Search, p.Rule, len(run.Audited), run.Solved)
	}
	rank := map[string]int{}
	for _, r := range testcheck.Must(frozenPanel())(t).Repairs {
		if r.Case != nil {
			rank[r.Case.Base] = r.Rank
		}
	}
	// A run credits a rank where its audit left the solve standing.
	credited := func(run *searchBaseline) map[int]bool {
		ranks := map[int]bool{}
		for _, solve := range run.Audited {
			ranks[rank[solve.Base]] = len(solve.Broke) == 0
		}
		return ranks
	}
	now, then := credited(run), credited(was)
	type flips struct{ Pairs, Gained, Lost, Both int }
	read := map[string]flips{}
	due, alone, aloneCredited := 0, 0, 0
	var paired []int
	for i, r := range named.Repairs {
		held, widened := before.Repairs[i].Scopes[1].Holds, r.Scopes[1].Holds
		if !widened && !r.Credited {
			continue
		}
		due++
		if !held && !r.Credited {
			alone++
			if now[r.Rank] {
				aloneCredited++
			}
			continue
		}
		paired = append(paired, r.Rank)
		holds, shown := "neither scope holds", "unspent"
		if held {
			holds = "both scopes hold"
		} else if widened {
			holds = "the named scope alone holds"
		}
		if r.Exposure == "spent" {
			shown = "spent"
		}
		for _, key := range []string{shown, shown + ", " + holds} {
			f := read[key]
			f.Pairs++
			switch {
			case now[r.Rank] && then[r.Rank]:
				f.Both++
			case now[r.Rank]:
				f.Gained++
			case then[r.Rank]:
				f.Lost++
			}
			read[key] = f
		}
	}
	if run.Attempts != due || was.Attempts != len(paired) {
		t.Fatalf("the named run scored %d repairs of %d due, and %d of them pair with the %d the packages run scored", run.Attempts, due, len(paired), was.Attempts)
	}
	limited := func(run *searchBaseline) (count int) {
		for _, rank := range run.Stages.WallLimitRanks {
			if slices.Contains(paired, rank) {
				count++
			}
		}
		return count
	}
	want := map[string]flips{
		"unspent":                              {Pairs: 29, Gained: 1, Lost: 4, Both: 5},
		"unspent, both scopes hold":            {Pairs: 22, Gained: 0, Lost: 3, Both: 3},
		"unspent, the named scope alone holds": {Pairs: 3, Gained: 1, Lost: 0, Both: 1},
		"unspent, neither scope holds":         {Pairs: 4, Gained: 0, Lost: 1, Both: 1},
		"spent":                                {Pairs: 12, Gained: 1, Lost: 2, Both: 0},
		"spent, both scopes hold":              {Pairs: 11, Gained: 0, Lost: 2, Both: 0},
		"spent, the named scope alone holds":   {Pairs: 1, Gained: 1, Lost: 0, Both: 0},
	}
	if !reflect.DeepEqual(read, want) || alone != 10 || aloneCredited != 0 || limited(was) != 10 || limited(run) != 12 {
		t.Fatalf("the pairs read %+v, the named run alone scored %d repairs and was credited %d, and the pairs met the wall limit %d times then and %d now; want %+v, 10 and none, 10 and 12",
			read, alone, aloneCredited, limited(was), limited(run), want)
	}
	all, both := read["unspent"], read["unspent, both scopes hold"]
	if takes := all.Gained >= all.Lost && both.Gained >= both.Lost; takes {
		t.Fatalf("the named scope meets its bar on the unspent pairs, %+v over all and %+v where both scopes hold, and the second wave is planned under the check's packages", all, both)
	}
}
