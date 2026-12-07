package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestARunnerRunsTheLanesLandingsPutOff verifies that a run a runner starts, given a due record that holds lanes the
// landings put off, runs each as a lane of its own and says so, and that a run no runner started is given none.
func TestARunnerRunsTheLanesLandingsPutOff(t *testing.T) {
	due := filepath.Join(t.TempDir(), "lanes_due.json")
	record := map[string]any{"commit": "c", "rows": []string{"r"}, "deferred": landing.DeferredLanes{"cuda": {"./internal/a"}, "device": {"kernels/k.cu"}}}
	testcheck.NoError(t, jsonfile.Write(due, record, clioptions.PrivateFileMode))
	t.Setenv(plan.LanesDueEnvironment, due)
	var said bytes.Buffer
	var names []string
	for _, suite := range testcheck.Must(deferredSuites(&said))(t) {
		names = append(names, suite.Lane)
	}
	slices.Sort(names)
	if !slices.Equal(names, []string{"cuda", "device"}) || !strings.Contains(said.String(), "lane cuda runs what landings put off: ./internal/a") {
		t.Fatalf("the run was given lanes %q and said %q, want cuda and device, named", names, said.String())
	}
	t.Setenv(plan.LanesDueEnvironment, "")
	if none := testcheck.Must(deferredSuites(&said))(t); len(none) != 0 {
		t.Fatalf("a run no runner started was given lanes %v", none)
	}
}

// TestAYieldResumesTheDeferredSuite verifies that a run given lanes put off leaves out only what a run at its own HEAD
// passed before it yielded, on the data it reads now: a lane run whole that passed there goes, and in a lane run test
// by test a test that passed there is current while one that yielded, one that passed at another commit and one never
// run are not (SQA-650: a yield had restarted every put-off lane whole).
func TestAYieldResumesTheDeferredSuite(t *testing.T) {
	t.Parallel()
	root, head := fixtureRepository(t)
	digest := plan.CurrentDataDigest()
	results := map[string]plan.TestResult{
		testKey("./internal/a", "TestPassedHere"):   {Commit: head, DataDigest: digest},
		testKey("./internal/a", "TestYieldedHere"):  {Commit: head, DataDigest: digest, Yielded: true},
		testKey("./internal/a", "TestPassedBefore"): {Commit: "0123456789ab", DataDigest: digest},
		testKey("", "device"):                       {Commit: head, DataDigest: digest},
	}
	suites := []SelectedSuite{{Lane: "cuda", Each: [][]string{{"./internal/a"}}}, {Lane: "device"}, {Lane: "whole"}}
	var said bytes.Buffer
	left := testcheck.Must(passedHere(t.Context(), &said, root, results, suites))(t)
	var names []string
	for _, suite := range left {
		names = append(names, suite.Lane)
	}
	if !slices.Equal(names, []string{"cuda", "whole"}) || !strings.Contains(said.String(), "lane device, put off, passed at") {
		t.Fatalf("the run keeps lanes %q and says %q, want cuda and whole, the device lane named as passed", names, said.String())
	}
	current := left[0].Current
	for test, want := range map[string]bool{"TestPassedHere": true, "TestYieldedHere": false, "TestPassedBefore": false, "TestNeverRun": false} {
		if got := current("./internal/a", test); got != want {
			t.Errorf("%s is current: %v, want %v", test, got, want)
		}
	}
}

// TestTheRealDataLaneRunsOnlyRecordedTests verifies that the real-data lane a runner is given owes only the tests the
// real-data record beside its due record names, as a landing skipped those alone and ran the rest of their packages
// before its commit: a recorded test is owed until it passes at HEAD, an unrecorded test of a recorded package is not,
// and a package the record no longer names owes nothing (SQA-651: 18 packages an earlier gate put off ran every test).
func TestTheRealDataLaneRunsOnlyRecordedTests(t *testing.T) {
	root, head := fixtureRepository(t)
	state := filepath.Join(t.TempDir(), "trunk", ".overgo-runtime")
	testcheck.NoError(t, os.MkdirAll(state, 0o700))
	testcheck.NoError(t, jsonfile.Write(filepath.Join(state, "real_data_readers.json"), map[string][]string{"./internal/a": {"TestReads", "TestReadsPassed"}}, clioptions.PrivateFileMode))
	t.Setenv(plan.LanesDueEnvironment, filepath.Join(state, "lanes_due.json"))
	results := map[string]plan.TestResult{testKey("./internal/a", "TestReadsPassed"): {Commit: head, DataDigest: plan.CurrentDataDigest()}}
	left := testcheck.Must(passedHere(t.Context(), &bytes.Buffer{}, root, results, []SelectedSuite{{Lane: landing.RealDataLane, Each: [][]string{{"./internal/a"}, {"./internal/stale"}}}}))(t)
	for _, check := range []struct {
		pkg, test string
		current   bool
	}{{"./internal/a", "TestReads", false}, {"./internal/a", "TestReadsPassed", true}, {"./internal/a", "TestComputes", true}, {"./internal/stale", "TestAnything", true}} {
		if got := left[0].Current(check.pkg, check.test); got != check.current {
			t.Errorf("%s %s is current: %v, want %v", check.pkg, check.test, got, check.current)
		}
	}
}

// TestARunKeepsWhatEachLanePackageFinished verifies that a run of a lane run package by package keeps, beside each test's
// result, each package it finished without a failure or a yield (landing.LanePackageKey), which settles that package where
// a landing put it off (SQA-657): a step that passed or declared itself inapplicable finishes, a yielded, failed or
// unrun one does not, and a package whose tests were all left out as current is finished at once; and that a real run
// keeps the key of the package that passed and not of the one that failed.
func TestARunKeepsWhatEachLanePackageFinished(t *testing.T) {
	t.Parallel()
	steps := []laneStep{{pkg: 0, test: "TestA"}, {pkg: 0, test: "TestSkips"}, {pkg: 1, test: "TestB"}, {pkg: 1, test: "TestC"}, {pkg: 3, test: "TestD"}}
	verdicts := []error{nil, errInapplicable, nil, errYielded, errors.New("go test -run ^TestD$ did not run")}
	var got []int
	finishes := newPackageFinishes(steps, map[int]int{2: 3}, func(pkg int) { got = append(got, pkg) })
	for index, step := range steps {
		finishes.ended(step.pkg, verdicts[index])
	}
	if !slices.Equal(got, []int{2, 0}) {
		t.Fatalf("the packages finished read %v, want the one left out as current at once, then the passed and inapplicable one", got)
	}

	root, head := fixtureRepository(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	for pkg, body := range map[string]string{"passes": "", "fails": "\tt.Fatal(\"broken\")\n"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, pkg), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, pkg, pkg+"_test.go"), []byte("package "+pkg+"\n\nimport \"testing\"\n\nfunc TestIt(t *testing.T) {\n"+body+"}\n"), 0o644))
	}
	lanes := Plan{Suites: []SelectedSuite{{Lane: "cuda", Arguments: []string{"test", "-count=1", "./passes", "./fails"},
		Each: [][]string{{"test", "-count=1", "./passes"}, {"test", "-count=1", "./fails"}}}}, LanesKept: t.TempDir()}
	_ = executeRun(t.Context(), &bytes.Buffer{}, root, "C:/stores/selected", nil, lanes, scopeLanes)
	results := plan.ReadTestResults(lanes.LanesKept)
	passed, kept := results[landing.LanePackageKey("cuda", "./passes")]
	if _, failedKept := results[landing.LanePackageKey("cuda", "./fails")]; !kept || passed.Commit != head || passed.Failed || failedKept {
		t.Fatalf("the run kept %+v; want ./passes kept as finished in the lane at %.12s and ./fails not", results, head)
	}
}

// TestAPackageIsKeptFinishedBeforeTheNextStepWaits verifies that a run keeps a package as finished in its lane the moment
// its last step passes, before the next step asks whether to yield or waits on a turn, so a landing that reads what is
// owed while the run waits on the commit-attempt turn sees the package settled (SQA-657: the run kept them only when the
// whole lane run returned, after the landing had read, three partial cuda runs of three).
func TestAPackageIsKeptFinishedBeforeTheNextStepWaits(t *testing.T) {
	t.Parallel()
	root, head := fixtureRepository(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	for _, pkg := range []string{"first", "second"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, pkg), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, pkg, pkg+"_test.go"), []byte("package "+pkg+"\n\nimport \"testing\"\n\nfunc TestIt(t *testing.T) { _ = t.Name() }\n"), 0o644))
	}
	kept := t.TempDir()
	var settledBeforeSecond []string
	asked := 0
	lanes := Plan{Suites: []SelectedSuite{{Lane: "cuda", Arguments: []string{"test", "-count=1", "./first", "./second"},
		Each: [][]string{{"test", "-count=1", "./first"}, {"test", "-count=1", "./second"}}}}, LanesKept: kept,
		Yields: func() (string, bool) {
			if asked++; asked == 2 {
				for key, result := range plan.ReadTestResults(kept) {
					if strings.HasPrefix(key, plan.LaneTest("cuda")+" ") && result.Commit == head && !result.Failed {
						settledBeforeSecond = append(settledBeforeSecond, key)
					}
				}
			}
			return "", false
		}}
	testcheck.NoError(t, executeRun(t.Context(), &bytes.Buffer{}, root, "C:/stores/selected", nil, lanes, scopeLanes))
	if len(settledBeforeSecond) != 1 {
		t.Fatalf("before the second package's step the run had kept %q as finished; want the first package alone", settledBeforeSecond)
	}
}
