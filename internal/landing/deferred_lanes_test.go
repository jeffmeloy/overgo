package landing

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestEveryDeferredLaneRunsInItsRetest verifies that a landing records the lanes it puts off that the cycle's own
// lanes do not run (the cuda lane's packages, not the models lane the cycle runs whole), and that the re-test is given
// them as lanes by the gate's own definitions: the cuda packages one by one with its tag and card setting, as the
// cycle's models lane runs its packages.
func TestEveryDeferredLaneRunsInItsRetest(t *testing.T) {
	t.Parallel()
	named := func(name string) lane {
		return lanes[slices.IndexFunc(lanes, func(candidate lane) bool { return candidate.name == name })]
	}
	l := &landing{}
	l.putOff(named("models"), []string{"./internal/modelonly"})
	l.putOff(named("cuda"), []string{"./internal/b", "./internal/a"})
	l.putOff(named("cuda"), []string{"./internal/a"})
	want := DeferredLanes{"cuda": {"./internal/a", "./internal/b"}}
	if !maps.EqualFunc(l.deferredRuns, want, slices.Equal) {
		t.Fatalf("put off = %v, want %v: the cycle's models lane runs its own, the rest are kept once each", l.deferredRuns, want)
	}

	given := DeferredCycleLanes(l.deferredRuns)
	if len(given) != 1 || given[0].Name != "cuda" {
		t.Fatalf("the re-test is given lanes %v, want cuda alone", given)
	}
	cuda := given[0]
	if len(cuda.Each) != 2 || cuda.Each[0][len(cuda.Each[0])-1] != "./internal/a" || cuda.Each[1][len(cuda.Each[1])-1] != "./internal/b" {
		t.Fatalf("the cuda lane runs %q, want ./internal/a and ./internal/b one by one", cuda.Each)
	}
	if !slices.Contains(cuda.Each[0], cudaTag) || !slices.Contains(cuda.Environment, cudaTestEnvironment) || slices.Contains(cuda.Each[0], "-json") {
		t.Fatalf("the cuda lane runs %q under %q, want its tag and the card, listed test by test as the models lane is", cuda.Each[0], cuda.Environment)
	}
	if empty := DeferredCycleLanes(nil); len(empty) != 0 {
		t.Fatalf("nothing put off gave the re-test lanes %v", empty)
	}

	// Of what was put off at a commit, what the run there finished leaves, as the run says: a lane run whole that passed,
	// a package its own lane finished without a failure or a yield (SQA-657: a pass another run rewrote and a test skipped
	// as inapplicable had kept packages owed); a package whose tests passed but whose lane did not finish it stays, as do
	// a package another lane finished (SQA-654) and one finished at another commit; and a real-data package stays until
	// its lane finishes it and leaves once the record names none of it.
	root := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o700))
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: "c", Ended: time.Now()},
		LanePackageKey("cuda", "./internal/a"), plan.PassedTest("overgo/internal/b", "TestB"), LanePackageKey("models", "./internal/e")))
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: "c", Yielded: true, Ended: time.Now()}, LanePackageKey("cuda", "./internal/y")))
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: "other", Ended: time.Now()}, LanePackageKey("cuda", "./internal/f")))
	testcheck.NoError(t, jsonfile.Write(filepath.Join(root, processlock.StateDirectory, processlock.RealDataReaders.Name()), map[string][]string{"./internal/reads": {"TestReads"}}, clioptions.PrivateFileMode))
	carried := DeferredLanes{"cuda": {"./internal/a", "./internal/b", "./internal/e", "./internal/f", "./internal/y"}, RealDataLane: {"./internal/reads", "./internal/stale"}}
	owed := testcheck.Must(carried.Owed(root, "c"))(t)
	if want := (DeferredLanes{"cuda": {"./internal/b", "./internal/e", "./internal/f", "./internal/y"}, RealDataLane: {"./internal/reads"}}); !maps.EqualFunc(owed, want, slices.Equal) {
		t.Fatalf("after the run at the commit, the re-test owes %v, want %v", owed, want)
	}
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: "c", Ended: time.Now()}, LanePackageKey(RealDataLane, "./internal/reads")))
	if owed := testcheck.Must(carried.Owed(root, "c"))(t); slices.Contains(owed[RealDataLane], "./internal/reads") {
		t.Fatalf("with its lane finished, the re-test still owes the real-data package: %v", owed)
	}
}
