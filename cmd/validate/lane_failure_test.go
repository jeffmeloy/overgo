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
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestALaneStopsAtItsFirstFailingTest verifies SQA-618: a lane records earlier
// passes and the failing test immediately (in both measurement_run.json and
// test_passes.json), stops before running subsequent tests, packages, or lanes,
// and inherits no measurement-run variable inside the lane's own tests.
func TestALaneStopsAtItsFirstFailingTest(t *testing.T) {
	root, head := fixtureRepository(t)
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content, 0o600) }
	write("go.mod", "module lanefixture\n\ngo 1.26\n")
	write("alpha/alpha_test.go", "package alpha\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\n"+
		"func TestEarlierPasses(t *testing.T) {\n\tif os.Getenv(\""+clioptions.MeasurementRunEnvironment+"\") != \"\" {\n\t\tt.Fatal(\"the lane's test was given the run record\")\n\t}\n}\n"+
		"func TestFails(t *testing.T) { t.Fatal(\"the answer is 5, want 4\") }\n")
	write("beta/beta_test.go", "package beta\n\nimport \"testing\"\n\nfunc TestShouldNotRun(t *testing.T) { t.Fatal(\"beta ran after alpha failed\") }\n")
	write("gamma/gamma_test.go", "package gamma\n\nimport \"testing\"\n\nfunc TestLaterLaneShouldNotRun(t *testing.T) { t.Fatal(\"gamma lane ran after models failed\") }\n")
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	record := filepath.Join(t.TempDir(), "measurement_run.json")
	started := time.Now()
	running := plan.MeasurementRun{Commit: "measured", Process: os.Getpid(), Started: started, Phases: []plan.MeasurementPhase{
		{Name: "preflight", Started: started, Ended: started, Passed: true}, {Name: "lanes", Started: started},
	}}
	testcheck.NoError(t, jsonfile.Write(record, running, clioptions.PrivateFileMode))
	// Serial: the process environment names the run record, as the loop names it to validate, and the lane's own tests
	// must not inherit it (testEnvironment); the run reads it from its context, as run reads it once.
	t.Setenv(clioptions.MeasurementRunEnvironment, record)

	kept := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), kept))(t)
	suites := Plan{
		LanesKept: trunk,
		Suites: []landing.CycleLane{
			{
				Name:    "models",
				Command: []string{"test", "-count=1", "-p=1"}, Packages: []string{"./alpha", "./beta"},
			},
			{
				Name:    "later",
				Command: []string{"test", "-count=1"}, Packages: []string{"./gamma"},
			},
		},
	}
	var output bytes.Buffer
	head = commitFixture(t, root, "the fixture's packages")
	err := executeRun(withRecords(t.Context(), runRecords{record: record}), &output, root, "C:/stores/selected", nil, suites, scopeLanes)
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
	results := testcheck.Must(plan.ReadTestResults(trunk))(t)
	if pass := results["lanefixture/alpha TestEarlierPasses"]; pass.Commit != head || pass.Failed {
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

// TestStepsAfterTheFailureAreNotBroken holds a lane that stops at its first failing test to failing on that test
// alone (SQA-747): the steps after it, in its package and the next, did not run and are no failure of their own, where
// each had kept its "did not run" verdict and been joined to the lane's error, 294 such lines at a03e880db3a7, which
// evicted the failing test from the re-test's record. The lane is kept failed, not yielded.
func TestStepsAfterTheFailureAreNotBroken(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content, 0o600) }
	write("go.mod", "module lanefixture\n\ngo 1.26\n")
	write("alpha/alpha_test.go", "package alpha\n\nimport \"testing\"\n\n"+
		"func TestEarlierPasses(t *testing.T) {}\n"+
		"func TestFails(t *testing.T) { t.Fatal(\"the answer is 5, want 4\") }\n"+
		"func TestLaterInItsPackage(t *testing.T) {}\n")
	write("beta/beta_test.go", "package beta\n\nimport \"testing\"\n\nfunc TestInTheNextPackage(t *testing.T) {}\n")
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	kept := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), kept))(t)
	lanes := Plan{LanesKept: trunk, Suites: []landing.CycleLane{
		{Name: "models", Command: []string{"test", "-count=1", "-p=1"}, Packages: []string{"./alpha", "./beta"}},
	}}
	var output bytes.Buffer
	commitFixture(t, root, "the fixture's packages")
	err := executeRun(t.Context(), &output, root, "C:/stores/selected", nil, lanes, scopeLanes)
	reported := output.String()
	if err == nil || !strings.Contains(err.Error(), "TestFails") {
		t.Fatalf("executeRun = %v; want a failure naming TestFails\n%s", err, reported)
	}
	for _, unrun := range []string{"did not run", "TestLaterInItsPackage", "TestInTheNextPackage"} {
		if strings.Contains(err.Error(), unrun) {
			t.Fatalf("the lane's error holds %q, a step it did not run, beside its failure:\n%v", unrun, err)
		}
	}
	if !strings.Contains(reported, "cycle lane models stops at its first failing test TestFails; 2 of its tests after it do not run") {
		t.Fatalf("the lane did not say what its failure left unrun:\n%s", reported)
	}
	results := testcheck.Must(plan.ReadTestResults(trunk))(t)
	if lane := results[plan.LaneTest("models")]; !lane.Failed || lane.Yielded {
		t.Fatalf("the lane is kept as %+v; want it failed, not yielded", lane)
	}
	for _, unrun := range []string{"lanefixture/alpha TestLaterInItsPackage", "lanefixture/beta TestInTheNextPackage"} {
		if result, found := results[unrun]; found {
			t.Fatalf("%s, which did not run, is kept as %+v", unrun, result)
		}
	}
}

// TestAnEndedTestIsLoggedAsItEnds runs a lane over a package whose test ends its go test process from outside, as a
// tree's bound ends one, so go test reports nothing of it (lanes-ended): the test is reported as failed the moment its
// process ends, with how it ended, and recorded in the run, where ten tests the run at f46760944 ended at its bound
// reached the lanes log only in the run's summary, 8h32m after the run began.
func TestAnEndedTestIsLoggedAsItEnds(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content, 0o600) }
	write("go.mod", "module lanefixture\n\ngo 1.26\n")
	write("ran/ran_test.go", "package ran\n\nimport \"testing\"\n\nfunc TestRuns(t *testing.T) {}\n")
	// The test waits for go test to have said it runs, then ends go test, its parent, and with it the run.
	write("ended/ended_test.go", "package ended\n\nimport (\n\t\"os\"\n\t\"testing\"\n\t\"time\"\n)\n\n"+
		"func TestEndsItsRun(t *testing.T) {\n\ttime.Sleep(2 * time.Second)\n\tparent, err := os.FindProcess(os.Getppid())\n"+
		"\tif err != nil {\n\t\tt.Fatal(err)\n\t}\n\t_ = parent.Kill()\n\ttime.Sleep(time.Minute)\n}\n")
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	record := filepath.Join(t.TempDir(), "measurement_run.json")
	started := time.Now()
	testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Commit: "measured", Process: os.Getpid(), Started: started,
		Phases: []plan.MeasurementPhase{{Name: "lanes", Started: started}}}, clioptions.PrivateFileMode))

	var output bytes.Buffer
	_, err := acquire(withRecords(t.Context(), runRecords{record: record}), &output, root, "go", []string{"test", "-count=1", "-p=1", "-timeout=0", "./ran", "./ended"})
	reported := output.String()
	if err == nil || !strings.Contains(reported, "fail\tlanefixture/ended\tTestEndsItsRun\t") ||
		!strings.Contains(reported, "validate -run: lanefixture/ended TestEndsItsRun ended without its result: ") {
		t.Fatalf("a test whose process ended without its result ended the lane with %v, said as:\n%s", err, reported)
	}
	if !strings.Contains(reported, "pass\tlanefixture/ran\t") {
		t.Fatalf("the package that ran was not reported:\n%s", reported)
	}
	var kept plan.MeasurementRun
	testcheck.NoError(t, jsonfile.Decode(record, &kept))
	if !slices.Equal(kept.Phases[0].Failed, []string{"lanefixture/ended TestEndsItsRun"}) {
		t.Fatalf("the run record's lanes phase = %+v, want the ended test failed", kept.Phases[0])
	}
}
