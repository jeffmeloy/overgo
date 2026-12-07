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
// lanes do not run (the cuda lane's packages and the device lane's changed paths, not the models lane the cycle runs
// whole), and that the re-test is given them as lanes by the gate's own definitions: the cuda packages one by one with
// its tag and card setting, as the cycle's models lane runs its packages, and the device lane over the paths put off.
func TestEveryDeferredLaneRunsInItsRetest(t *testing.T) {
	t.Parallel()
	named := func(name string) lane {
		return lanes[slices.IndexFunc(lanes, func(candidate lane) bool { return candidate.name == name })]
	}
	l := &landing{}
	l.putOff(named("models"), []string{"./internal/modelonly"})
	l.putOff(named("cuda"), []string{"./internal/b", "./internal/a"})
	l.putOff(named("device"), []string{"kernels/k.cu"})
	l.putOff(named("cuda"), []string{"./internal/a"})
	want := DeferredLanes{"cuda": {"./internal/a", "./internal/b"}, "device": {"kernels/k.cu"}}
	if !maps.EqualFunc(l.deferredRuns, want, slices.Equal) {
		t.Fatalf("put off = %v, want %v: the cycle's models lane runs its own, the rest are kept once each", l.deferredRuns, want)
	}

	changed := filepath.Join(t.TempDir(), "changed.txt")
	byName := map[string]CycleLane{}
	for _, cycle := range testcheck.Must(DeferredCycleLanes(l.deferredRuns, changed))(t) {
		byName[cycle.Name] = cycle
	}
	if len(byName) != 2 {
		t.Fatalf("the re-test is given lanes %v, want cuda and device", slices.Sorted(maps.Keys(byName)))
	}
	cuda := byName["cuda"]
	if len(cuda.Each) != 2 || cuda.Each[0][len(cuda.Each[0])-1] != "./internal/a" || cuda.Each[1][len(cuda.Each[1])-1] != "./internal/b" {
		t.Fatalf("the cuda lane runs %q, want ./internal/a and ./internal/b one by one", cuda.Each)
	}
	if !slices.Contains(cuda.Each[0], cudaTag) || !slices.Contains(cuda.Environment, cudaTestEnvironment) || slices.Contains(cuda.Each[0], "-json") {
		t.Fatalf("the cuda lane runs %q under %q, want its tag and the card, listed test by test as the models lane is", cuda.Each[0], cuda.Environment)
	}
	device := byName["device"]
	if !slices.Contains(device.Arguments, changed) || string(testcheck.Must(os.ReadFile(changed))(t)) != "kernels/k.cu" {
		t.Fatalf("the device lane runs %q, want its command over the paths put off in %s", device.Arguments, changed)
	}
	// The device lane's tests use the card, so the re-test holds the card's turn for it (SQA-650).
	if !OnCard(device.Environment) {
		t.Fatalf("the device lane runs under %q, want the card's turn held", device.Environment)
	}
	if empty := testcheck.Must(DeferredCycleLanes(nil, changed))(t); len(empty) != 0 {
		t.Fatalf("nothing put off gave the re-test lanes %v", empty)
	}

	// Of what was put off at a commit, what the run there passed leaves: a lane run whole that passed, a package every
	// test of which its own lane listed passed (SQA-651); a package with a failure stays, a package another lane passed a
	// test of stays (SQA-654), and a real-data package stays until its recorded tests pass and leaves once the record
	// names none of it.
	root := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module overgo\n"), 0o644))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o700))
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: "c", Ended: time.Now()}, plan.LaneTest("device"),
		plan.PassedTest("overgo/internal/a", "TestA"), plan.PassedTest("overgo/internal/e", "TestModelOfE"), plan.PassedTest("overgo/internal/reads", "TestComputes")))
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: "c", Failed: true, Ended: time.Now()}, plan.PassedTest("overgo/internal/b", "TestB")))
	testcheck.NoError(t, plan.RecordLaneInventory(root, "c", "cuda", []plan.LaneTestEntry{
		{Package: "./internal/a", Name: "TestA"}, {Package: "./internal/b", Name: "TestB"}, {Package: "./internal/e", Name: "TestCardOfE"}}))
	testcheck.NoError(t, plan.RecordLaneInventory(root, "c", RealDataLane, []plan.LaneTestEntry{
		{Package: "./internal/reads", Name: "TestReads"}, {Package: "./internal/reads", Name: "TestComputes"}}))
	testcheck.NoError(t, jsonfile.Write(filepath.Join(root, processlock.StateDirectory, realDataRecord), map[string][]string{"./internal/reads": {"TestReads"}}, clioptions.PrivateFileMode))
	carried := DeferredLanes{"cuda": {"./internal/a", "./internal/b", "./internal/e"}, "device": {"kernels/k.cu"}, RealDataLane: {"./internal/reads", "./internal/stale"}}
	owed := testcheck.Must(carried.Owed(root, "c"))(t)
	if want := (DeferredLanes{"cuda": {"./internal/b", "./internal/e"}, RealDataLane: {"./internal/reads"}}); !maps.EqualFunc(owed, want, slices.Equal) {
		t.Fatalf("after the run at the commit, the re-test owes %v, want %v", owed, want)
	}
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: "c", Ended: time.Now()}, plan.PassedTest("overgo/internal/reads", "TestReads")))
	if owed := testcheck.Must(carried.Owed(root, "c"))(t); slices.Contains(owed[RealDataLane], "./internal/reads") {
		t.Fatalf("with its recorded test passed, the re-test still owes the real-data package: %v", owed)
	}
}
