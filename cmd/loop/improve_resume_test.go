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

// TestChecksRunBeforeTheCells holds a cycle to running the checks its cells depend on, each
// cell's preflight and then the lanes, before it measures anything. A preflight or lane that
// fails ends the cycle there, with no cell measured, no scorecard published and nothing filed
// (SQA-618). The cycle's error names the check that failed.
func TestChecksRunBeforeTheCells(t *testing.T) {
	t.Parallel()
	const preflight, lanes, cells, publish = "-run -preflight", "-run -lanes -reached", "-run -cells -reached", "-scorecard -publish"
	for failing, want := range map[string][]string{
		preflight: {preflight},
		lanes:     {preflight, lanes},
		"":        {preflight, lanes, cells, publish, "filed"},
	} {
		var ran []string
		err := measurePhases(filepath.Join(t.TempDir(), processlock.CycleState.Name()), "commit|store|obligations", io.Discard, func() error {
			ran = append(ran, "filed")
			return nil
		}, nil, phaseRecorder(&ran, &failing, "refused"))
		if !slices.Equal(ran, want) || (err != nil) != (failing != "") || err != nil && !strings.Contains(err.Error(), failing) {
			t.Errorf("a failing %q: ran %q with error %v, want %q and only a failed check named", failing, ran, err, want)
		}
	}
}

// TestInterruptedCycleResumesAtItsFirstUnpassedPhase holds a cycle to going on
// from where it stopped for the same key: the cells that passed are not run
// again when a run ended in the publication, nor the lanes, the preflight always
// runs, a cell failure still publishes, and
// another key, another commit, store or obligation, starts over.
func TestInterruptedCycleResumesAtItsFirstUnpassedPhase(t *testing.T) {
	t.Parallel()
	state := filepath.Join(t.TempDir(), processlock.CycleState.Name())
	var ran []string
	var failing string
	validate := phaseRecorder(&ran, &failing, "ended")
	cycle := func(key, failPhase string) ([]string, error) {
		ran, failing = nil, failPhase
		err := measurePhases(state, key, io.Discard, nil, nil, validate)
		return ran, err
	}
	const preflight, lanes, cells, publish = "-run -preflight", "-run -lanes -reached", "-run -cells -reached", "-scorecard -publish"
	for _, step := range []struct {
		name, key, fail string
		want            []string
		wantErr         bool
	}{
		{"a cycle that ends in its publication", "commit-a|store|obligations", publish, []string{preflight, lanes, cells, publish}, true},
		{"the next run goes on at the publication", "commit-a|store|obligations", "", []string{preflight, publish}, false},
		{"a passed cycle runs only its preflight", "commit-a|store|obligations", "", []string{preflight}, false},
		{"another store starts over", "commit-a|other-store|obligations", cells, []string{preflight, lanes, cells, publish}, true},
		{"so does an obligation that changed", "commit-a|other-store|activated", "", []string{preflight, lanes, cells, publish}, false},
		{"another commit starts over", "commit-b|other-store|activated", "", []string{preflight, lanes, cells, publish}, false},
	} {
		got, err := cycle(step.key, step.fail)
		if !slices.Equal(got, step.want) || (err != nil) != step.wantErr {
			t.Errorf("%s: ran %q with error %v, want %q (error %t)", step.name, got, err, step.want, step.wantErr)
		}
	}
}

// TestCycleCreditFollowsTheInputsARunConsumes holds the credit of a cycle to what a run reads: a
// change to the root an inventory was registered from, the committed data a training or
// projection run reads (grounding, objective, conditioning, projector), or what validate found
// the files a cell's command is given to be (consumed) changes the obligations the cycle is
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
		"directory": "d:/models/a", "grounding": "dataset:1", "objective": "objective.registered.text-text", "conditioning": "d:/video-stack", "projector": "d:/mmproj.gguf",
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
	var order []string
	failing := ""
	validate := phaseRecorder(&order, &failing, "ended")
	refuse := false
	filed := func() error {
		order = append(order, "filed")
		if refuse {
			return errors.New("not filed")
		}
		return nil
	}
	const preflight, lanes, cells, publish = "-run -preflight", "-run -lanes -reached", "-run -cells -reached", "-scorecard -publish"
	for _, step := range []struct {
		name, key, fail string
		want            []string
	}{
		{"a cycle", "commit-a|store|obligations", "", []string{preflight, lanes, cells, publish, "filed"}},
		{"a scorecard that did not publish", "commit-b|store|obligations", publish, []string{preflight, lanes, cells, publish}},
	} {
		order, failing = nil, step.fail
		_ = measurePhases(filepath.Join(t.TempDir(), processlock.CycleState.Name()), step.key, io.Discard, filed, nil, validate)
		if !slices.Equal(order, step.want) {
			t.Errorf("%s: ran %q, want %q", step.name, order, step.want)
		}
	}
	state := filepath.Join(t.TempDir(), processlock.CycleState.Name())
	failing, order, refuse = "", nil, true
	_ = measurePhases(state, "commit-c|store|obligations", io.Discard, filed, nil, validate)
	order, refuse = nil, false
	_ = measurePhases(state, "commit-c|store|obligations", io.Discard, filed, nil, validate)
	if want := []string{preflight, "filed"}; !slices.Equal(order, want) {
		t.Errorf("the interrupted cycle's credited publication: ran %q, want %q", order, want)
	}
}

// TestARetryRunsNoLanesItPassed holds a measurement retried at its key to the lanes it passed (SQA-502): lanes that
// failed run again, and once they pass a retry whose publication failed runs the preflight and the publication, not the
// lanes, which had run again for 9 h 14 min in the close of 2026-11-25.
func TestARetryRunsNoLanesItPassed(t *testing.T) {
	t.Parallel()
	const preflight, lanes, cells, publish = "-run -preflight", "-run -lanes -reached", "-run -cells -reached", "-scorecard -publish"
	state := filepath.Join(t.TempDir(), processlock.CycleState.Name())
	var ran []string
	failing := lanes
	retry := func() []string {
		ran = nil
		_ = measurePhases(state, "commit|store|obligations", io.Discard, nil, nil, phaseRecorder(&ran, &failing, "ended"))
		return ran
	}
	if got, want := retry(), []string{preflight, lanes}; !slices.Equal(got, want) {
		t.Fatalf("lanes that fail: ran %q, want %q", got, want)
	}
	failing = publish
	if got, want := retry(), []string{preflight, lanes, cells, publish}; !slices.Equal(got, want) {
		t.Fatalf("a retry after the lanes failed: ran %q, want the lanes run again and then %q", got, want)
	}
	failing = ""
	if got, want := retry(), []string{preflight, publish}; !slices.Equal(got, want) {
		t.Errorf("a retry after the publication failed: ran %q, want %q, the lanes credited", got, want)
	}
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

// phaseRecorder runs each validation phase it is asked for into ran, and fails the phase *failing names with message.
func phaseRecorder(ran *[]string, failing *string, message string) func([]string, ...string) error {
	return func(_ []string, arguments ...string) error {
		phase := strings.Join(arguments, " ")
		*ran = append(*ran, phase)
		if phase == *failing {
			return errors.New(message)
		}
		return nil
	}
}

// measurePhases runs measureCyclePhases for tests that exercise the phases' resume and credit with a validate that
// takes no context.
func measurePhases(statePath, key string, report io.Writer, published func() error, run *runRecorder, validate func(environment []string, arguments ...string) error) error {
	return measureCyclePhases(context.Background(), statePath, key, report, published, run, func(_ context.Context, environment []string, arguments ...string) error {
		return validate(environment, arguments...)
	}, onTheHost)
}
