package main

import (
	"fmt"
	"io"
	"strings"

	"overgo/internal/loop"
	"overgo/internal/plan"
)

// commitAbbreviation is how many hex digits of a commit a decision's reason shows.
const commitAbbreviation = 12

// coveredBy is why no cycle is due while the newest publication covers every cell a cycle measures, of any outcome: a
// failing cycle is not started again until what it measures changes. The lane tests a re-test would run are said beside
// it: the lanes' runner runs them, and they start no cycle.
func coveredBy(due plan.CycleDue) string {
	return fmt.Sprintf("%s covers every cell a cycle measures: nothing a cycle measures has changed since the cycle at %.12s; %d lane test(s) are due, which the lanes' runner runs", due.Record, due.Commit, len(due.Tests))
}

// uncoveredBy names each cell the newest publication no longer covers, and why, and how many lane tests are due.
func uncoveredBy(due plan.CycleDue) string {
	var lines strings.Builder
	fmt.Fprintf(&lines, "%s no longer covers what a cycle measures, in %d finding(s), and %d lane test(s) are due (go run ./cmd/validate -cycle-due names each):", due.Record, len(due.Cells), len(due.Tests))
	for _, cell := range due.Cells {
		lines.WriteString("\n  " + cell.String())
	}
	return lines.String()
}

// HandStartDue says whether a cycle started by hand (-improve) is due, by the trigger's terms with the dispatched step
// beside them: a cycle a run left unfinished continues, at HEAD, and a new cycle is due only when no cycle
// has completed, or the last publication no longer covers every cell a cycle measures (cycleDue) and the dispatched step
// is a measurement row judged by the whole scorecard (plan.JudgedByEveryModel). Recorded lane reds are read after waiting for the lanes lock
// inside Measure, before taking the card turn or running preflight (SQA-633). An empty plan starts no measurement of
// its own, and any other dispatched step is judged by its own check or model's cells.
func (w *improvement) HandStartDue(dispatch plan.Dispatch) (bool, string, error) {
	unfinished, err := w.unfinished()
	if err != nil {
		return false, "", err
	}
	if unfinished {
		return true, "the cycle a run left unfinished continues, crediting the cells it measured whose inputs are as they were", nil
	}
	uncovered, err := w.due()
	if err != nil {
		return false, "", err
	}
	switch {
	case uncovered.Record == "":
		return true, "no cycle has completed, so there is no run to compare with", nil
	case len(uncovered.Cells) == 0:
		return false, coveredBy(uncovered), nil
	case plan.JudgedByEveryModel(dispatch.Verify):
		return true, "the plan holds " + dispatch.Item + "/" + dispatch.Step + ", whose check reads the scorecard of every model, and " + uncoveredBy(uncovered), nil
	case dispatch.Complete:
		return false, "the plan holds no measurement row: file a measurement row at the priority you want it", nil
	}
	return false, "the plan holds " + dispatch.Item + "/" + dispatch.Step + ", judged by its own check or its own model's cells, not by a run of every model", nil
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
	fmt.Fprintf(output, "loop: a measurement run is due: %s\n", reason)
	added, err := loop.Improve(world)
	fmt.Fprintf(output, "loop: improvement cycle proposed=%d row(s)\n", added)
	if err != nil {
		return err
	}
	if !dispatch.Complete && plan.JudgedByEveryModel(dispatch.Verify) {
		return land(dispatch.Item + "/" + dispatch.Step)
	}
	return nil
}
