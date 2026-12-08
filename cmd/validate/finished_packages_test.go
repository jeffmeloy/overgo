package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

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
