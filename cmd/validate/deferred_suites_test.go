package main

import (
	"bytes"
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
