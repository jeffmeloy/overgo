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
