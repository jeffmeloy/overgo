package main

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestTheRunRecordHoldsEachPackagesWall runs a lane over a module of two packages, one at a time as the long lanes run
// theirs. Each package is added to the running phase of the run record as it ends, with the wall go test measured.
func TestTheRunRecordHoldsEachPackagesWall(t *testing.T) {
	root := t.TempDir()
	writeFixture := func(name, content string) { testcheck.WriteTextFile(t, root, name, content, 0o600) }
	writeFixture("go.mod", "module lanefixture\n\ngo 1.26\n")
	writeFixture("small/small_test.go", "package small\n\nimport \"testing\"\n\nfunc TestRuns(t *testing.T) {}\n")
	writeFixture("other/other_test.go", "package other\n\nimport \"testing\"\n\nfunc TestRunsToo(t *testing.T) {}\n")
	record := filepath.Join(t.TempDir(), "measurement_run.json")
	started := time.Now()
	running := plan.MeasurementRun{Commit: "measured", Process: os.Getpid(), Started: started, Phases: []plan.MeasurementPhase{
		{Name: "preflight", Started: started, Ended: started, Passed: true}, {Name: "lanes", Started: started},
	}}
	testcheck.NoError(t, jsonfile.Write(record, running, clioptions.PrivateFileMode))
	t.Setenv(clioptions.MeasurementRunEnvironment, record)

	var output bytes.Buffer
	if _, err := acquire(t.Context(), &output, root, "go", []string{"test", "-count=1", "-p=1", "-timeout=10m", "./small", "./other"}); err != nil {
		t.Fatalf("the lane failed: %v\n%s", err, output.String())
	}
	var kept plan.MeasurementRun
	testcheck.NoError(t, jsonfile.Decode(record, &kept))
	ran := kept.Phases[1].Packages
	if len(kept.Phases[0].Packages) != 0 || len(ran) != 2 || ran[0].Package != "lanefixture/small" || ran[1].Package != "lanefixture/other" {
		t.Fatalf("the run record's phases hold packages %+v and %+v, want the lane's two in the running lanes phase", kept.Phases[0].Packages, ran)
	}
	if ran[0].Wall <= 0 || ran[1].Wall <= 0 {
		t.Fatalf("the packages' walls are %v and %v, want go test's", ran[0].Wall, ran[1].Wall)
	}
}
