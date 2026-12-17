package main

import (
	"io"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestTheReTestWritesItsRecordsOncePerPackage holds a run's results and reaches to one writing of each record a
// package, where they had been rewritten whole after each test, 11.4 MB a test and 26.6% of the cuda lane's time at
// 1168e7186 (SQA-711): what a test keeps waits until the run flushes, as its package, the lane or the run ends, and then
// stands in the records together.
func TestTheReTestWritesItsRecordsOncePerPackage(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	commitFixture(t, root, "the module")
	kept := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), kept))(t)
	keep, flush, err := resultKeeper(t.Context(), io.Discard, root, trunk, []string{"cuda"}, &laneProgress{})
	testcheck.NoError(t, err)
	reaches := testcheck.Must(reachKeeper(t.Context(), io.Discard, root, trunk, true))(t)
	keep(plan.TestResult{Lane: "cuda", Wall: time.Second}, testKey("./internal/card", "TestOne"), testKey("./internal/card", "TestTwo"))
	reaches.keep("./internal/card", "TestOne", landing.LaneTestRun{Reach: plan.ExecutedReach{Machine: plan.MachineIdentity(), Functions: []string{"internal/card/card.go Value"}}})
	if results := testcheck.Must(plan.ReadTestResults(trunk))(t); len(results) != 0 {
		t.Fatalf("a package's results were written before it ended: %v", results)
	}
	if known := testcheck.Must(plan.ReadTestReach(trunk))(t); len(known) != 0 {
		t.Fatalf("a package's reaches were written before it ended: %v", known)
	}
	flush()
	reaches.flush()
	results := testcheck.Must(plan.ReadTestResults(trunk))(t)
	if len(results) != 2 || results[testKey("./internal/card", "TestTwo")].Wall != time.Second {
		t.Fatalf("the package's results stand as %v; want both tests with their wall", results)
	}
	if known := testcheck.Must(plan.ReadTestReach(trunk))(t); len(known[testKey("./internal/card", "TestOne")].Executed) != 1 {
		t.Fatalf("the package's reach stands as %v; want the test's function", known)
	}
}

// TestAClearedFailureIsKeptAtOnce holds a run that passes a test whose kept result is a failure to keeping that pass
// at once, where other passes wait for their package's end: a run ended before then, by a signal or a kill, had left
// the failure kept, and the next run ordered the lanes by it (SQA-723).
func TestAClearedFailureIsKeptAtOnce(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	commitFixture(t, root, "the module")
	kept := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), kept))(t)
	failing, passing := testKey("./internal/card", "TestOne"), testKey("./internal/card", "TestTwo")
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{failing: {Lane: "cuda", Failed: true, Ended: time.Now()}}))
	keep, _, err := resultKeeper(t.Context(), io.Discard, root, trunk, []string{"cuda"}, &laneProgress{})
	testcheck.NoError(t, err)
	keep(plan.TestResult{Lane: "cuda"}, passing)
	if results := testcheck.Must(plan.ReadTestResults(trunk))(t); results[passing].Lane != "" {
		t.Fatalf("a pass that cleared nothing was written before its package ended: %v", results)
	}
	keep(plan.TestResult{Lane: "cuda"}, failing)
	if results := testcheck.Must(plan.ReadTestResults(trunk))(t); results[failing].Failed {
		t.Fatalf("the pass that cleared a kept failure waits for its package's end: %v", results[failing])
	}
}

// TestAFinishedLaneIsOnDiskAtOnce holds a run's records to what it finished (SQA-748): a lane's verdict is written as
// the lane ends, where it had waited in memory until the next lane's first package ended, the model-journey lane's from
// 08:59 to 10:20 on 2026-12-10; a test whose wall outgrows what writing the records costs is written before the next
// test runs, where 68 internal/latentvideo passes, 30 min of the card, had waited for their package's end; and tests of
// no measurable wall stay batched until their package ends (SQA-711). Read the records as each test takes the machine.
func TestAFinishedLaneIsOnDiskAtOnce(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content, 0o600) }
	write("go.mod", "module lanefixture\n\ngo 1.26\n")
	write("alpha/alpha_test.go", "package alpha\n\nimport \"testing\"\n\nfunc TestQuick(t *testing.T) {}\n")
	// The slow test's wall, a second, outgrows any writing of the fixture's small records.
	write("beta/beta_test.go", "package beta\n\nimport (\n\t\"testing\"\n\t\"time\"\n)\n\n"+
		"func TestFirstSleeps(t *testing.T) { time.Sleep(time.Second) }\n"+
		"func TestSecondIsQuick(t *testing.T) {}\n"+
		"func TestThirdIsQuick(t *testing.T) {}\n")
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	kept := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), kept))(t)
	var before []map[string]plan.TestResult
	var progress []plan.LaneOwed
	lanes := Plan{LanesKept: trunk, Suites: []landing.CycleLane{
		{Name: "first", Command: []string{"test", "-count=1", "-p=1"}, Packages: []string{"./alpha"}},
		{Name: "second", Command: []string{"test", "-count=1", "-p=1"}, Packages: []string{"./beta"}},
	}, SharesMachine: func(_ string, work func() error) error {
		before = append(before, testcheck.Must(plan.ReadTestResults(trunk))(t))
		progress = append(progress, testcheck.Must(plan.ReadLanesOwed(trunk))(t)["second"])
		return work()
	}}
	commitFixture(t, root, "the fixture's packages")
	lanes.Standing = testcheck.Must(reachedStanding(t.Context(), root, trunk))(t)
	testcheck.NoError(t, executeRun(t.Context(), io.Discard, root, "C:/stores/selected", nil, lanes, scopeLanes))
	if len(before) != 4 {
		t.Fatalf("the run took the machine %d times; want once before each of its 4 tests", len(before))
	}
	if _, written := before[1][plan.LaneTest("first")]; !written {
		t.Fatalf("the first lane's verdict was not written before the next lane's first test: %v", before[1])
	}
	if _, written := before[2]["lanefixture/beta TestFirstSleeps"]; !written {
		t.Fatalf("a test of a second's wall was not written before the next test of its package: %v", before[2])
	}
	if start, during := progress[1], progress[2]; start.Owed != 3 || during.Owed != 2 || during.Tests != 3 || !during.Read.After(start.Read) || during.Commit != start.Commit {
		t.Errorf("the test's flush should advance the active lane from three owed to two, got %+v then %+v", start, during)
	}
	if _, written := before[3]["lanefixture/beta TestSecondIsQuick"]; written {
		t.Fatalf("a test of no measurable wall was written before its package ended, unbatched: %v", before[3])
	}
	after := testcheck.Must(plan.ReadTestResults(trunk))(t)
	for _, test := range []string{"lanefixture/beta TestSecondIsQuick", "lanefixture/beta TestThirdIsQuick", plan.LaneTest("second")} {
		if _, written := after[test]; !written {
			t.Fatalf("%s is not written once the run ended: %v", test, after)
		}
	}
}
