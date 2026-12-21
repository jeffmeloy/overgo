package main

import (
	"context"
	"errors"
	"io"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestCycleReportsWhatItCreditedAndEachPhaseWall holds a cycle to saying what it did with
// the interrupted run it continued: a first run names each phase it ran, how it ended and its
// wall; the run that continues it names the phases it credited, the lanes among them, and the
// preflight it ran again, so no phase is skipped or redone in silence.
func TestCycleReportsWhatItCreditedAndEachPhaseWall(t *testing.T) {
	t.Parallel()
	state := filepath.Join(t.TempDir(), processlock.CycleState.Name())
	cycle := func(failing string) string {
		var report strings.Builder
		_ = measurePhases(state, "commit|store|obligations", &report, nil, nil, func(_ []string, arguments ...string) error {
			if strings.Join(arguments, " ") == failing {
				return errors.New("ended")
			}
			return nil
		})
		return report.String()
	}
	wall := regexp.MustCompile(`in [0-9.]+(µs|ms|s|m)`)
	first := cycle("-scorecard -publish")
	for _, want := range []string{"phase preflight passed", "phase lanes passed", "phase cells passed", "phase publication did not pass"} {
		if !strings.Contains(first, want) {
			t.Errorf("the first run's report %q does not say %q", first, want)
		}
	}
	if got := len(wall.FindAllString(first, -1)); got != 4 {
		t.Errorf("the first run's report %q gives %d phase walls, want one for each of four phases", first, got)
	}
	resumed := cycle("")
	for _, want := range []string{"phase preflight passed", "phase lanes credited from the interrupted run", "phase cells credited from the interrupted run", "phase publication passed"} {
		if !strings.Contains(resumed, want) {
			t.Errorf("the resumed run's report %q does not say %q", resumed, want)
		}
	}
	if strings.Contains(resumed, "phase lanes passed") || strings.Contains(resumed, "phase cells passed") || len(wall.FindAllString(resumed, -1)) != 2 {
		t.Errorf("the resumed run's report %q ran a credited phase again or gave other than the preflight's and the publication's walls", resumed)
	}
}

const (
	preflightStep   = "-run -preflight"
	lanesStep       = "-run -lanes -reached"
	cellsStep       = "-run -cells -reached"
	publicationStep = "-scorecard -publish"
	filingStep      = "filed"
	originalCycle   = "commit-a|store|obligations"
)

// cycleTrials reloads one private cycle file on each simulated restart.
// Compare the exact calls, including any repetitions, and the failing phase.
func cycleTrials(t *testing.T, fileFindings bool) func(key, stop string, want ...string) {
	t.Helper()
	state := filepath.Join(t.TempDir(), processlock.CycleState.Name())
	return func(key, stop string, want ...string) {
		t.Helper()
		var ran []string
		record := func(phase string) error {
			ran = append(ran, phase)
			if phase == stop {
				return errors.New("interrupted")
			}
			return nil
		}
		var filed func() error
		if fileFindings {
			filed = func() error { return record(filingStep) }
		}
		err := measurePhases(state, key, io.Discard, filed, nil, func(_ []string, args ...string) error {
			return record(strings.Join(args, " "))
		})
		if !slices.Equal(ran, want) || (err != nil) != (stop != "") || err != nil && stop != filingStep && !strings.Contains(err.Error(), stop) {
			t.Fatalf("%s with stop %q ran %q (%v), want %q", key, stop, ran, err, want)
		}
	}
}

// TestChecksRunBeforeTheCells holds a cycle to running the checks its cells depend on, each
// cell's preflight and then the lanes, before it measures anything. A preflight or lane that
// fails ends the cycle there, with no cell measured, no scorecard published and nothing filed
// (SQA-618). The cycle's error names the check that failed.
func TestChecksRunBeforeTheCells(t *testing.T) {
	t.Parallel()
	cycleTrials(t, true)(originalCycle, preflightStep, preflightStep)
	cycleTrials(t, true)(originalCycle, lanesStep, preflightStep, lanesStep)
	cycleTrials(t, true)(originalCycle, "", preflightStep, lanesStep, cellsStep, publicationStep, filingStep)
}

// TestInterruptedCycleResumesAtItsFirstUnpassedPhase holds a cycle to going on
// from where it stopped for the same key: the cells that passed are not run
// again when a run ended in the publication, nor the lanes, the preflight always
// runs, a cell failure still publishes, and
// another key, another commit, store or obligation, starts over.
func TestInterruptedCycleResumesAtItsFirstUnpassedPhase(t *testing.T) {
	t.Parallel()
	run := cycleTrials(t, false)
	run(originalCycle, publicationStep, preflightStep, lanesStep, cellsStep, publicationStep)
	run(originalCycle, "", preflightStep, publicationStep)
	run(originalCycle, "", preflightStep)
	run("commit-a|other-store|obligations", cellsStep, preflightStep, lanesStep, cellsStep, publicationStep)
	run("commit-a|other-store|activated", "", preflightStep, lanesStep, cellsStep, publicationStep)
	run("commit-b|other-store|activated", "", preflightStep, lanesStep, cellsStep, publicationStep)
}

// TestCycleCreditFollowsTheInputsARunConsumes holds the credit of a cycle to what a run reads: a
// change to the root an inventory was registered from, the committed data a projection run
// reads (grounding, projector), the command a training proof re-runs (recorded), or what validate
// found the files a cell's command is given to be (consumed) changes the obligations the cycle is
// keyed by, as a changed recipe does, so the phases that passed run again; every phase a cycle
// runs is told the file its cells' credit is kept in, beside the cycle's state.
func TestCycleCreditFollowsTheInputsARunConsumes(t *testing.T) {
	t.Parallel()
	digest := func(cell string) string {
		t.Helper()
		value := testcheck.Must(obligationsDigest([]byte(`{"run":[{"model":"m","kind":"training","validation":"training-proof","recipe":"r1"` + cell + `}],"background":[]}`)))(t)
		return value
	}
	base := digest("")
	for field, value := range map[string]string{
		"directory": "d:/models/a", "grounding": "dataset:1", "recorded": "train -route dit -model-dir d:/video-stack", "projector": "d:/mmproj.gguf",
		"consumed": "what the files a command is given were", "withheld": "a file a command is given could not be judged",
	} {
		changed := digest(`,"` + field + `":"` + value + `"`)
		if changed == base {
			t.Errorf("a cell that names a %s left the obligations as they were", field)
		}
		if digest(`,"`+field+`":"`+value+`x"`) == changed {
			t.Errorf("a changed %s left the obligations as they were", field)
		}
	}

	// A cycle whose cells and publication passed runs them again once a file a cell's command is
	// given has changed, and only its preflight while every such file is as it was.
	resumed := filepath.Join(t.TempDir(), processlock.CycleState.Name())
	for _, step := range []struct {
		consumed string
		want     int
	}{{"files as bound", 4}, {"files as bound", 1}, {"a file changed", 4}} {
		ran := 0
		if err := measurePhases(resumed, "commit|store|"+digest(`,"consumed":"`+step.consumed+`"`), io.Discard, nil, nil, func([]string, ...string) error {
			ran++
			return nil
		}); err != nil || ran != step.want {
			t.Errorf("a cycle over %s ran %d phases (%v), want %d", step.consumed, ran, err, step.want)
		}
	}

	state := filepath.Join(t.TempDir(), processlock.CycleState.Name())
	var told [][]string
	testcheck.NoError(t, measurePhases(state, "commit|store|obligations", io.Discard, nil, nil, func(environment []string, _ ...string) error {
		told = append(told, environment)
		return nil
	}))
	want := clioptions.CycleCreditEnvironment + "=" + filepath.Join(filepath.Dir(state), processlock.CycleCredit.Name())
	if len(told) != 4 {
		t.Fatalf("the cycle ran %d phases, want four", len(told))
	}
	for index, environment := range told {
		if !slices.Contains(environment, want) {
			t.Errorf("phase %d was told %q, want the credit file %q among them", index, environment, want)
		}
	}
}

// TestObligationsDigestIgnoresWhatARunChanges holds the key's obligations to
// the cells the plan names and why, not to the cost a run measured or the
// record it replays, which every cell the cycle runs changes.
func TestObligationsDigestIgnoresWhatARunChanges(t *testing.T) {
	t.Parallel()
	digest := func(plan string) string {
		t.Helper()
		value := testcheck.Must(obligationsDigest([]byte(plan)))(t)
		return value
	}
	base := digest(`{"run":[{"model":"m","kind":"inference","validation":"guard","recipe":"r1","cost_ns":5,"replay":"x"}],"background":[]}`)
	if got := digest(`{"run":[{"model":"m","kind":"inference","validation":"guard","recipe":"r1","cost_ns":900,"replay":"y"}],"background":[]}`); got != base {
		t.Error("a run's own cost and replay record changed the obligations")
	}
	for name, plan := range map[string]string{
		"another recipe":  `{"run":[{"model":"m","kind":"inference","validation":"guard","recipe":"r2"}],"background":[]}`,
		"another cell":    `{"run":[{"model":"m","kind":"inference","validation":"guard","recipe":"r1"},{"model":"n","kind":"inference","validation":"guard","recipe":"r1"}],"background":[]}`,
		"another bucket":  `{"run":[],"background":[{"model":"m","kind":"inference","validation":"guard","recipe":"r1"}]}`,
		"another promote": `{"run":[{"model":"m","kind":"inference","validation":"guard","recipe":"r1","promotion":"background: x"}],"background":[]}`,
	} {
		if digest(plan) == base {
			t.Errorf("%s left the obligations as they were", name)
		}
	}
}

// TestTheGapsAreFiledOnceTheScorecardPublishes holds a cycle to filing what its scorecard found as
// soon as the scorecard is published; the hook runs again when an interrupted run's publication is
// credited, and never when the scorecard did not publish.
func TestTheGapsAreFiledOnceTheScorecardPublishes(t *testing.T) {
	t.Parallel()
	cycleTrials(t, true)(originalCycle, "", preflightStep, lanesStep, cellsStep, publicationStep, filingStep)
	run := cycleTrials(t, true)
	run(originalCycle, publicationStep, preflightStep, lanesStep, cellsStep, publicationStep)
	// Restart just before and just after the durable publication. A failed
	// filing must be retried without a second successful publication.
	run(originalCycle, filingStep, preflightStep, publicationStep, filingStep)
	run(originalCycle, "", preflightStep, filingStep)
}

// TestARetryRunsNoLanesItPassed holds a measurement retried at its key to the lanes it passed (SQA-502): lanes that
// failed run again, and once they pass a retry whose publication failed runs the preflight and the publication, not the
// lanes, which had run again for 9 h 14 min in the close of 2026-11-25.
func TestARetryRunsNoLanesItPassed(t *testing.T) {
	t.Parallel()
	run := cycleTrials(t, false)
	run(originalCycle, lanesStep, preflightStep, lanesStep)
	run(originalCycle, publicationStep, preflightStep, lanesStep, cellsStep, publicationStep)
	run(originalCycle, "", preflightStep, publicationStep)
}

// TestAMeasurementRunsOnlyTheLongerTestsItsChangesReach holds a measurement's longer tests to what its changes reach
// (measure-reached): the phase asks validate for the lanes -reached, as a row's close does, so a test whose kept pass is
// current is not run again. Asked whole, they took 7 h 35 min at efa59bd59, most of their tests' passes current there.
func TestAMeasurementRunsOnlyTheLongerTestsItsChangesReach(t *testing.T) {
	t.Parallel()
	var asked [][]string
	_ = measurePhases(filepath.Join(t.TempDir(), processlock.CycleState.Name()), "commit|store|obligations", io.Discard, nil, nil, func(_ []string, arguments ...string) error {
		asked = append(asked, arguments)
		return nil
	})
	if !slices.ContainsFunc(asked, func(arguments []string) bool { return slices.Equal(arguments, []string{"-run", "-lanes", "-reached"}) }) {
		t.Errorf("a measurement asked validate for %q; want its longer tests as -run -lanes -reached", asked)
	}
}

// measurePhases runs measureCyclePhases for tests that exercise the phases' resume and credit with a validate that
// takes no context.
func measurePhases(statePath, key string, report io.Writer, published func() error, run *runRecorder, validate func(environment []string, arguments ...string) error) error {
	return measureCyclePhases(context.Background(), statePath, key, report, published, run, func(_ context.Context, environment []string, arguments ...string) error {
		return validate(environment, arguments...)
	})
}
