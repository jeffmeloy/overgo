package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestALaneStopsAtItsFirstFailingTest verifies SQA-618: a lane records earlier
// passes and the failing test immediately (in both measurement_run.json and
// test_passes.json), stops before running subsequent tests, packages, or lanes,
// and inherits no measurement-run variable inside the lane's own tests.
func TestALaneStopsAtItsFirstFailingTest(t *testing.T) {
	root, head := fixtureRepository(t)
	write := func(name, content string) { testutil.WriteTextFile(t, root, name, content, 0o600) }
	write("go.mod", "module lanefixture\n\ngo 1.26\n")
	write("alpha/alpha_test.go", "package alpha\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\n"+
		"func TestPasses(t *testing.T) {\n\tif os.Getenv(\""+clioptions.MeasurementRunEnvironment+"\") != \"\" {\n\t\tt.Fatal(\"the lane's test was given the run record\")\n\t}\n}\n"+
		"func TestFails(t *testing.T) { t.Fatal(\"the answer is 5, want 4\") }\n")
	write("beta/beta_test.go", "package beta\n\nimport \"testing\"\n\nfunc TestShouldNotRun(t *testing.T) { t.Fatal(\"beta ran after alpha failed\") }\n")
	write("gamma/gamma_test.go", "package gamma\n\nimport \"testing\"\n\nfunc TestLaterLaneShouldNotRun(t *testing.T) { t.Fatal(\"gamma lane ran after models failed\") }\n")
	testcheck.NoError(t, processlock.EnsureStateDirectory(root))
	record := filepath.Join(t.TempDir(), "measurement_run.json")
	started := time.Now()
	running := plan.MeasurementRun{Commit: "measured", Process: os.Getpid(), Started: started, Phases: []plan.MeasurementPhase{
		{Name: "preflight", Started: started, Ended: started, Passed: true}, {Name: "lanes", Started: started},
	}}
	testcheck.NoError(t, jsonfile.Write(record, running, clioptions.PrivateFileMode))
	t.Setenv(clioptions.MeasurementRunEnvironment, record)

	kept := t.TempDir()
	suites := Plan{
		LanesKept: kept,
		Suites: []SelectedSuite{
			{
				Lane:      "models",
				Arguments: []string{"test", "-count=1", "-p=1", "./alpha", "./beta"},
				Each:      [][]string{{"test", "-count=1", "./alpha"}, {"test", "-count=1", "./beta"}},
			},
			{
				Lane:      "later",
				Arguments: []string{"test", "-count=1", "./gamma"},
			},
		},
	}
	var output bytes.Buffer
	err := executeRun(t.Context(), &output, root, "C:/stores/selected", nil, suites, scopeLanes)
	reported := output.String()
	if err == nil || !strings.Contains(err.Error(), "TestFails") {
		t.Fatalf("executeRun = %v; want failure naming TestFails\n%s", err, reported)
	}
	if !strings.Contains(reported, "validate -run: lanefixture/alpha TestFails failed:") || !strings.Contains(reported, "the answer is 5, want 4") {
		t.Fatalf("the failing test was not reported with its output:\n%s", reported)
	}
	if strings.Contains(reported, "TestShouldNotRun") || strings.Contains(reported, "TestLaterLaneShouldNotRun") {
		t.Fatalf("tests after the first failure still ran:\n%s", reported)
	}
	if !strings.Contains(reported, "cycle lane later does not run: stopped at first failing test") {
		t.Fatalf("later lane was not reported stopped on earlier failure:\n%s", reported)
	}
	results := plan.ReadTestResults(kept)
	if pass := results["lanefixture/alpha TestPasses"]; pass.Commit != head || pass.Failed {
		t.Fatalf("earlier pass was not preserved: %+v", results)
	}
	if fail := results["lanefixture/alpha TestFails"]; fail.Commit != head || !fail.Failed {
		t.Fatalf("failing test was not recorded failed: %+v", results)
	}
	var keptRun plan.MeasurementRun
	testcheck.NoError(t, jsonfile.Decode(record, &keptRun))
	if lanes := keptRun.Phases[1]; !slices.Equal(lanes.Failed, []string{"lanefixture/alpha TestFails"}) || len(keptRun.Phases[0].Failed) != 0 {
		t.Fatalf("the run record's phases = %+v, want the failed test in the running lanes phase alone", keptRun.Phases)
	}
	if report := keptRun.Report(); !strings.Contains(report, "lanes running since") || !strings.Contains(report, "failed: lanefixture/alpha TestFails") {
		t.Fatalf("the run reads %q", report)
	}
}

// TestAnEndedTestIsLoggedAsItEnds runs a lane over a package whose test ends its go test process from outside, as a
// tree's bound ends one, so go test reports nothing of it (lanes-ended): the test is reported as failed the moment its
// process ends, with how it ended and its largest process's memory, and recorded in the run, where ten tests the run
// at f46760944 ended at its bound reached the lanes log only in the run's summary, 8h32m after the run began. A
// package that ends is reported with its largest process's memory.
func TestAnEndedTestIsLoggedAsItEnds(t *testing.T) {
	root := t.TempDir()
	write := func(name, content string) { testutil.WriteTextFile(t, root, name, content, 0o600) }
	write("go.mod", "module lanefixture\n\ngo 1.26\n")
	write("ran/ran_test.go", "package ran\n\nimport \"testing\"\n\nfunc TestRuns(t *testing.T) {}\n")
	// The test waits for go test to have said it runs, then ends go test, its parent, and with it the run.
	write("ended/ended_test.go", "package ended\n\nimport (\n\t\"os\"\n\t\"testing\"\n\t\"time\"\n)\n\n"+
		"func TestEndsItsRun(t *testing.T) {\n\ttime.Sleep(2 * time.Second)\n\tparent, err := os.FindProcess(os.Getppid())\n"+
		"\tif err != nil {\n\t\tt.Fatal(err)\n\t}\n\t_ = parent.Kill()\n\ttime.Sleep(time.Minute)\n}\n")
	testcheck.NoError(t, processlock.EnsureStateDirectory(root))
	record := filepath.Join(t.TempDir(), "measurement_run.json")
	started := time.Now()
	testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Commit: "measured", Process: os.Getpid(), Started: started,
		Phases: []plan.MeasurementPhase{{Name: "lanes", Started: started}}}, clioptions.PrivateFileMode))
	t.Setenv(clioptions.MeasurementRunEnvironment, record)

	var output bytes.Buffer
	_, err := acquire(t.Context(), &output, root, "go", []string{"test", "-count=1", "-p=1", "-timeout=0", "./ran", "./ended"})
	reported := output.String()
	if err == nil || !strings.Contains(reported, "fail\tlanefixture/ended\tTestEndsItsRun\t") ||
		!strings.Contains(reported, "validate -run: lanefixture/ended TestEndsItsRun ended without its result, its largest process at ") {
		t.Fatalf("a test whose process ended without its result ended the lane with %v, said as:\n%s", err, reported)
	}
	if !strings.Contains(reported, "pass\tlanefixture/ran\t") || !strings.Contains(reported, " GiB\n") {
		t.Fatalf("the package that ran was not said with its largest process's memory:\n%s", reported)
	}
	var kept plan.MeasurementRun
	testcheck.NoError(t, jsonfile.Decode(record, &kept))
	if !slices.Equal(kept.Phases[0].Failed, []string{"lanefixture/ended TestEndsItsRun"}) {
		t.Fatalf("the run record's lanes phase = %+v, want the ended test failed", kept.Phases[0])
	}
}
