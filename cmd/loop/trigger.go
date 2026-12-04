package main

import (
	"fmt"
	"io"
	"slices"
	"strings"

	"overgo/internal/loop"
	"overgo/internal/plan"
	"overgo/internal/runrecord"
)

// commitAbbreviation is how many hex digits of a commit a decision's reason shows.
const commitAbbreviation = 12

// unmovedSince is why no cycle is due while nothing a cycle measures has changed since the cycle at last, which
// completed, of any outcome: a failing cycle is not started again until what it measures changes.
func unmovedSince(last string) string {
	return "nothing a cycle measures has changed since the cycle at " + last[:min(len(last), commitAbbreviation)]
}

// HandStartDue says whether a cycle started by hand (-improve) is due, by the trigger's terms with the dispatched step
// beside them: failed lane tests on record block any start; otherwise a cycle a run left unfinished continues at its
// own commit, and a new cycle is due only when no cycle has completed, or what a cycle measures moved since the last
// that did and the dispatched step is a measurement row judged by the whole scorecard (judgedByEveryModel). An empty
// plan starts no measurement of its own, and any other dispatched step is judged by its own check or model's cells.
func (w *improvement) HandStartDue(dispatch plan.Dispatch) (bool, string, error) {
	if failed := plan.FailedLaneTests(w.root); len(failed) != 0 {
		return false, "failed lane tests remain on record: " + strings.Join(failed, ", "), nil
	}
	if begun := w.unfinished(); begun != "" {
		return true, "the cycle a run began at " + begun[:min(len(begun), commitAbbreviation)] + " continues", nil
	}
	last, moved, err := w.movedSince()
	if err != nil {
		return false, "", err
	}
	switch {
	case last == "":
		return true, "no cycle has completed, so there is no run to compare with", nil
	case moved == 0:
		return false, unmovedSince(last), nil
	case judgedByEveryModel(dispatch.Verify):
		return true, "the plan holds " + dispatch.Item + "/" + dispatch.Step + ", whose check reads the scorecard of every model, and what a cycle measures moved", nil
	case dispatch.Complete:
		return false, "the plan holds no measurement row: file a measurement row at the priority you want it", nil
	}
	return false, "the plan holds " + dispatch.Item + "/" + dispatch.Step + ", judged by its own check or its own model's cells, not by a run of every model", nil
}

// judgedByEveryModel says a step's check reads the whole scorecard a cycle publishes: one of its commands runs
// cmd/validate -scorecard naming no one gap (-gap, a decline's check, judged by its model's cells) and declaring no
// trade (-declare). A campaign's closing measurement is such a step (moss-close/run), and the run that passes it was
// started outside the session by a launcher of validate's phases, with neither the cycle's credit nor its execution
// identity, so a restart would measure again every cell it had finished (SQA-502).
func judgedByEveryModel(verify string) bool {
	parsed, err := runrecord.ParseVerify(verify)
	if err != nil {
		return false
	}
	return slices.ContainsFunc(parsed.Segments, func(segment runrecord.VerifySegment) bool {
		if len(segment.Fields) < 3 || !slices.Equal(segment.Fields[:3], []string{"go", "run", "./cmd/validate"}) {
			return false
		}
		flags := map[string]bool{}
		for _, field := range segment.Fields[3:] {
			name, _, _ := strings.Cut(strings.TrimLeft(field, "-"), "=")
			flags[name] = strings.HasPrefix(field, "-")
		}
		return flags["scorecard"] && !flags["gap"] && !flags["declare"]
	})
}

// improveRunner is the world a hand-started cycle (-improve) runs on.
type improveRunner interface {
	loop.ImprovementWorld
	HandStartDue(plan.Dispatch) (bool, string, error)
}

// runImproveOnce runs one hand-started improvement cycle when due and, when the
// dispatched step is a measurement row judged by the whole scorecard, lands it
// through land once the cycle publishes (SQA-632).
func runImproveOnce(world improveRunner, readDispatch func() (plan.Dispatch, error), land func(reference string) error, output io.Writer) error {
	dispatch, err := readDispatch()
	if err != nil {
		return err
	}
	due, reason, err := world.HandStartDue(dispatch)
	if err != nil {
		return err
	}
	if !due {
		return fmt.Errorf("loop: no measurement run is due: %s", reason)
	}
	added, err := loop.Improve(world)
	fmt.Fprintf(output, "loop: improvement cycle proposed=%d row(s)\n", added)
	if err != nil {
		return err
	}
	if !dispatch.Complete && judgedByEveryModel(dispatch.Verify) {
		return land(dispatch.Item + "/" + dispatch.Step)
	}
	return nil
}
