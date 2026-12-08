package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
	"overgo/internal/testskip"
)

// TestALanePackageRunsTestByTest holds a lane run package by package to running each package's tests one at a time
// (lanes-yield): a fixture package of two tests is two steps of the lane, each its own go test process naming one test
// with the lane's flags, so the turn the steps take (Plan.TakesTurns, landing.HoldTestTurnEachIn) passes to a waiting
// commit between the tests. In the run at c79cfc121 one package held the card and the test turn 1 h 26 min, and a
// commit waited 81 min.
func TestALanePackageRunsTestByTest(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "p"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "p", "p_test.go"), []byte(`package p

import (
	"fmt"
	"os"
	"testing"
)

func record(t *testing.T) {
	file, err := os.OpenFile(os.Getenv("LANE_FIXTURE_RECORD"), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	fmt.Fprintln(file, t.Name(), os.Getpid())
}

func TestOne(t *testing.T) { record(t) }

func TestTwo(t *testing.T) { record(t) }
`), 0o644))
	record := filepath.Join(t.TempDir(), "record.txt")
	steps := 0
	lanes := Plan{
		Suites: []landing.CycleLane{{
			Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./p"},
			Environment: []string{"LANE_FIXTURE_RECORD=" + record},
		}},
		TakesTurns: func(_ string, outer func(func() error) error, each []func() error) error {
			steps = len(each)
			for _, step := range each {
				testcheck.NoError(t, outer(step))
			}
			return nil
		},
	}
	var out bytes.Buffer
	testcheck.NoError(t, executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes))
	ran := strings.Fields(string(testcheck.Must(os.ReadFile(record))(t)))
	if steps != 2 || len(ran) != 4 || ran[0] != "TestOne" || ran[2] != "TestTwo" || ran[1] == ran[3] {
		t.Fatalf("the lane took %d steps and its tests ran as %q; want TestOne and TestTwo, each a step and a process of its own\n%s", steps, ran, out.String())
	}
}

// TestALaneRunTestByTestIsJudgedAsItsPackages holds a lane run test by test to the verdict its packages earned run whole
// (lanes-verdict): a package whose test passed beside one declaring itself inapplicable passes, a package whose test
// failed beside such a test fails and is not reported inapplicable, and a package of declared exclusions alone neither
// passes nor fails its lane: beside a package that passed the lane passes, and alone it is inapplicable, which the run
// says and which fails nothing (SQA-673). Judged test by test, the first had been an inapplicable lane, which withheld
// every cell's measurement, and the second an inapplicable lane hiding its failure (SQA-417).
func TestALaneRunTestByTestIsJudgedAsItsPackages(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	elsewhere := fmt.Sprintf("func TestElsewhere(t *testing.T) {\n\tt.Attr(%q, %q)\n\tt.Skip(%q)\n}\n", testskip.Key, testskip.KindInapplicable, testskip.Inapplicable+": a fixture of another lane")
	for pkg, tests := range map[string]string{
		"passes":   "func TestPasses(t *testing.T) {}\n\n" + elsewhere,
		"fails":    "func TestFails(t *testing.T) { t.Fatal(\"broken\") }\n\n" + elsewhere,
		"declared": elsewhere,
	} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, pkg), 0o755))
		source := "package " + pkg + "\n\nimport \"testing\"\n\n" + tests
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, pkg, pkg+"_test.go"), []byte(source), 0o644))
	}
	lane := func(name string, packages ...string) landing.CycleLane {
		return landing.CycleLane{Name: name, Command: []string{"test", "-count=1"}, Packages: packages}
	}
	lanes := Plan{Suites: []landing.CycleLane{
		lane("passing", "./passes"), lane("declared", "./declared"), lane("lent", "./passes", "./declared"), lane("failing", "./fails"),
	}}
	var out bytes.Buffer
	err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
	if err == nil {
		t.Fatalf("the lanes passed; want the failing lane failed\n%s", out.String())
	}
	for lane, want := range map[string]bool{"passing": false, "failing": true, "declared": false, "lent": false} {
		if strings.Contains(err.Error(), "cycle lane "+lane+":") != want {
			t.Errorf("cycle lane %s is reported failed %v, want %v: %v", lane, !want, want, err)
		}
	}
	for lane, want := range map[string]bool{"passing": false, "failing": false, "declared": true, "lent": false} {
		if strings.Contains(out.String(), "cycle lane "+lane+" declared inapplicable here") != want {
			t.Errorf("cycle lane %s is said inapplicable %v, want %v:\n%s", lane, !want, want, out.String())
		}
	}
	if !strings.Contains(err.Error(), "re-acquired 2 cell(s)") || !strings.Contains(err.Error(), "TestFails") {
		t.Errorf("the lanes run = %v; want the passing and the lent lanes acquired and the failing lane's failure named", err)
	}
}

// TestAPackageWhosePassIsKeptPassesBesideItsProbes holds a lane run on kept passes to the passes its packages hold
// (SQA-523): a package whose one test's pass is current, left out, beside an optional probe that declares itself
// inapplicable, passes its lane. Left out, the pass lent the package nothing, the probe's exclusion answered alone, and
// the lane, inapplicable, ended the measurement before its cells, though the package run whole passes.
func TestAPackageWhosePassIsKeptPassesBesideItsProbes(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	elsewhere := fmt.Sprintf("func TestElsewhere(t *testing.T) {\n\tt.Attr(%q, %q)\n\tt.Skip(%q)\n}\n", testskip.Key, testskip.KindInapplicable, testskip.Inapplicable+": a fixture of another lane")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "passes"), 0o755))
	source := "package passes\n\nimport \"testing\"\n\nfunc TestPasses(t *testing.T) {}\n\n" + elsewhere
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "passes", "passes_test.go"), []byte(source), 0o644))
	lanes := Plan{Suites: []landing.CycleLane{{Name: "kept", Command: []string{"test", "-count=1"}, Packages: []string{"./passes"}}},
		Standing: func(_, _, test string) (bool, bool) { return test == "TestPasses", false }}
	var out bytes.Buffer
	if err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes); err != nil {
		t.Fatalf("a package whose test's pass is kept, beside a probe that declares itself inapplicable, failed its lane: %v\n%s", err, out.String())
	}
}

// TestACardRerunThatPassesContinuesTheLaneAndLaterLanes holds executeRun to SQA-621:
// when a step fails on its first shared-card attempt and HoldsCard reruns it on the
// whole card where it passes, the rest of the lane and subsequent lanes still run.
func TestACardRerunThatPassesContinuesTheLaneAndLaterLanes(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "p"), 0o755))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "q"), 0o755))
	marker := filepath.Join(t.TempDir(), "first-attempt-failed")
	record := filepath.Join(t.TempDir(), "ran.txt")
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "p", "p_test.go"), []byte(`package p

import (
	"fmt"
	"os"
	"testing"
)

func logRun(t *testing.T) {
	f, err := os.OpenFile(os.Getenv("LANE_RUN_LOG"), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	fmt.Fprintln(f, t.Name())
}

func TestOne(t *testing.T) {
	t.Parallel()
	logRun(t)
	marker := os.Getenv("LANE_FAIL_ONCE_MARKER")
	if _, err := os.Stat(marker); os.IsNotExist(err) {
		_ = os.WriteFile(marker, []byte("1"), 0o644)
		t.Fatal("simulated shared-card memory refusal")
	}
}

func TestTwo(t *testing.T) { logRun(t) }
`), 0o644))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "q", "q_test.go"), []byte(`package q

import (
	"fmt"
	"os"
	"testing"
)

func TestLaterLane(t *testing.T) {
	t.Parallel()
	f, err := os.OpenFile(os.Getenv("LANE_RUN_LOG"), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	fmt.Fprintln(f, t.Name())
}
`), 0o644))
	env := []string{
		"OVERGO_CUDA_TEST=1",
		"LANE_FAIL_ONCE_MARKER=" + marker,
		"LANE_RUN_LOG=" + record,
	}
	rerunDone := false
	lanes := Plan{
		Suites: []landing.CycleLane{
			{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./p"}, Environment: env},
			{Name: "later", Command: []string{"test", "-count=1"}, Packages: []string{"./q"}, Environment: env},
		},
		// Use a dedicated test turn instead of the live machine-wide overgo-test-turn
		// so concurrent background cycle lanes cannot pause this fixture test.
		TakesTurns: func(purpose string, outer func(func() error) error, steps []func() error) error {
			const turnName = "overgo-test-card-rerun"
			var failed error
			for index, step := range steps {
				var taking, stopped error
				failed = errors.Join(failed, outer(func() error {
					taking, stopped = nil, nil
					release, err := processcontrol.TakeTurn(turnName, fmt.Sprintf("%s, %d of %d", purpose, index+1, len(steps)), io.Discard)
					if taking = err; err != nil {
						return err
					}
					ran := step()
					if errors.Is(ran, landing.ErrNoMoreSteps) {
						stopped, ran = ran, nil
					}
					return errors.Join(ran, processcontrol.YieldTurn(turnName, release))
				}))
				if taking != nil || stopped != nil {
					return failed
				}
			}
			return failed
		},
		HoldsCard: func(_ string, work func() error) error {
			err := work()
			if !rerunDone {
				if _, statErr := os.Stat(marker); statErr == nil {
					rerunDone = true
					return work()
				}
			}
			return err
		},
	}
	var out bytes.Buffer
	if err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes); err != nil {
		t.Fatalf("expected passing card rerun to continue lane and later lanes: %v\n%s", err, out.String())
	}
	got := strings.Fields(string(testcheck.Must(os.ReadFile(record))(t)))
	want := []string{"TestOne", "TestOne", "TestTwo", "TestLaterLane"}
	if !slices.Equal(got, want) {
		t.Fatalf("ran tests = %v, want %v\n%s", got, want, out.String())
	}
}

// TestATaggedLaneListsOnlyItsTaggedTests holds a lane's steps and -lanes-passed-at to the tests the lane lists
// (landing.CycleLane.Tests, the gate's list, SQA-664): a package of a modeltest file, an untagged host test and an
// untagged browser test is one step of the models lane, the modeltest test, which -lanes-passed-at alone asks of it, and
// once that test passes the lane passes at the commit; an untagged lane lists every test its package declares, and the
// real-data lane those of them its record names, a test the record names that the package no longer declares none. The
// re-test had listed every test go test -list names under the tags, so the models lane held 2,150 untagged tests and 165
// browser tests that skip there and record no pass, and -lanes-passed-at could never pass.
func TestATaggedLaneListsOnlyItsTaggedTests(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	write := func(name, text string) { testcheck.WriteTextFile(t, root, name, text) }
	write("go.mod", "module fixture\n\ngo 1.26\n")
	write("p/model_test.go", "//go:build modeltest\n\npackage p\n\nimport \"testing\"\n\nfunc TestModel(t *testing.T) {}\n\nfunc BenchmarkModel(b *testing.B) {}\n")
	write("p/host_test.go", "package p\n\nimport \"testing\"\n\nfunc TestHost(t *testing.T) {}\n\nfunc TestWebUIBrowserPage(t *testing.T) { t.Skip(\"outside its lane\") }\n")
	lane := landing.CycleLane{Name: "models", Command: []string{"test", "-count=1"}, Tags: "modeltest", Packages: []string{"./p"}}
	steps, _, _ := testSteps(root, lane, nil)
	if len(steps) != 1 || steps[0].test != "TestModel" {
		t.Fatalf("the models lane takes steps %+v; want TestModel alone", steps)
	}
	passed := func(_, _, key string) bool { return key == testKey("./p", "TestModel") }
	var said bytes.Buffer
	if err := lanesPassedAt(&said, root, []landing.CycleLane{lane}, "c", passed); err != nil {
		t.Fatalf("with its tagged test passed, the models lane does not pass at the commit: %v\n%s", err, said.String())
	}
	if untagged := testcheck.Must(landing.CycleLane{}.Tests(root, "./p"))(t); !slices.Equal(untagged, []string{"TestHost", "TestWebUIBrowserPage"}) {
		t.Fatalf("the untagged lane lists %v; want every test the package declares, TestHost and TestWebUIBrowserPage", untagged)
	}
	named := landing.CycleLane{Named: map[string][]string{"./p": {"TestHost", "TestRenamedAway"}}}
	if listed := testcheck.Must(named.Tests(root, "./p"))(t); !slices.Equal(listed, []string{"TestHost"}) {
		t.Fatalf("a lane naming TestHost and a test the package no longer declares lists %v; want TestHost alone", listed)
	}
}

// TestAJourneyLaneStepsEachJourney holds a lane that names its tests by prefix to one step a test of that name
// (SQA-665): the model-journey lane's steps run each journey alone, and a package with no journey, cmd/server, takes no
// step, where a package listing no test had run whole.
func TestAJourneyLaneStepsEachJourney(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	write := func(name, text string) { testcheck.WriteTextFile(t, root, name, text) }
	write("go.mod", "module fixture\n\ngo 1.26\n")
	write("server/journey_test.go", "package server\n\nimport \"testing\"\n\nfunc TestModelJourneyOne(t *testing.T) {}\n\nfunc TestModelJourneyTwo(t *testing.T) {}\n\nfunc TestHost(t *testing.T) {}\n")
	write("cmdserver/main_test.go", "package main\n\nimport \"testing\"\n\nfunc TestServes(t *testing.T) {}\n")
	lane := landing.CycleLane{Name: "model-journey", Command: []string{"test", "-count=1"}, Tags: "modeltest,integration", TestPrefix: "TestModelJourney",
		Packages: []string{"./cmdserver", "./server"}}
	steps, _, _ := testSteps(root, lane, nil)
	var ran []string
	for _, step := range steps {
		ran = append(ran, strings.Join(step.arguments, " "))
	}
	want := []string{"test -tags modeltest,integration -count=1 -run ^TestModelJourneyOne$ ./server", "test -tags modeltest,integration -count=1 -run ^TestModelJourneyTwo$ ./server"}
	if !slices.Equal(ran, want) {
		t.Fatalf("the journey lane takes steps %q; want each journey alone and no step of cmdserver", ran)
	}
}

// TestAnInapplicablePackageLeavesItsLanePassing holds a lane to the packages that apply where it runs (SQA-673): beside a
// package that passes, one whose only test declares itself inapplicable leaves the lane passing, acquired as any
// passing lane is, and a lane of such a package alone is said inapplicable and fails nothing, so no red verdict names no failed test.
// Since the lanes list tagged tests alone, ./internal/adaptiveparity on Linux holds only such tests, and it had made the
// cuda lane inapplicable, unrecorded, and the run red.
func TestAnInapplicablePackageLeavesItsLanePassing(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "applies/applies_test.go", "package applies\n\nimport \"testing\"\n\nfunc TestApplies(t *testing.T) {}\n")
	testcheck.WriteTextFile(t, root, "elsewhere/elsewhere_test.go", "package elsewhere\n\nimport \"testing\"\n\n"+
		fmt.Sprintf("func TestElsewhere(t *testing.T) {\n\tt.Attr(%q, %q)\n\tt.Skip(%q)\n}\n", testskip.Key, testskip.KindInapplicable, testskip.Inapplicable+": a card this host lacks"))
	lane := func(name string, packages ...string) landing.CycleLane {
		return landing.CycleLane{Name: name, Command: []string{"test", "-count=1"}, Packages: packages}
	}
	var out bytes.Buffer
	lanes := Plan{Suites: []landing.CycleLane{lane("cuda", "./applies", "./elsewhere"), lane("deferred", "./elsewhere")}}
	if err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes); err != nil {
		t.Fatalf("a run of a passing lane and an inapplicable one failed: %v\n%s", err, out.String())
	}
	if said := out.String(); !strings.Contains(said, "re-acquired 1 cell(s)") || !strings.Contains(said, "cycle lane deferred declared inapplicable here") ||
		strings.Contains(said, "cycle lane cuda declared inapplicable") {
		t.Errorf("the run said\n%s\nwant the lane beside the inapplicable package acquired and the deferred lane alone said inapplicable", said)
	}
}

// TestACurrentPackageAfterTheStepsAnswersItsLane holds a lane to a package whose tests were all left out as current,
// though its place lies past every step's (SQA-676): beside a package whose one step declared itself inapplicable, it
// answers the lane, which passes, where the packages counted only up to the last step's and the lane read inapplicable.
func TestACurrentPackageAfterTheStepsAnswersItsLane(t *testing.T) {
	t.Parallel()
	if err := laneVerdict([]laneStep{{pkg: 0, test: "TestScratchTrainingLeadership"}}, []error{testevidence.ErrInapplicable}, map[int]int{1: 10}, nil); err != nil {
		t.Fatalf("a lane whose second package was current beside an inapplicable first reads %v; want it passing", err)
	}
	if err := laneVerdict([]laneStep{{pkg: 0, test: "TestScratchTrainingLeadership"}}, []error{testevidence.ErrInapplicable}, nil, nil); !errors.Is(err, testevidence.ErrInapplicable) {
		t.Fatalf("a lane of one inapplicable package alone reads %v; want it inapplicable", err)
	}
}

// passingPackages writes at root a module, fixture, of the packages named, each with one passing test, TestRuns.
func passingPackages(t *testing.T, root string, packages ...string) {
	t.Helper()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	for _, pkg := range packages {
		testcheck.WriteTextFile(t, root, pkg+"/"+pkg+"_test.go", "package "+pkg+"\n\nimport \"testing\"\n\nfunc TestRuns(t *testing.T) {}\n")
	}
}
