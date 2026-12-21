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
	return fmt.Sprintf("%s covers the closing timings recorded at %.12s; %d lane test(s) are due, which the lanes' runner runs", due.Record, due.Commit, len(due.Tests))
}

// uncoveredBy names each cell the newest publication no longer covers, and why, and how many lane tests are due.
func uncoveredBy(due plan.CycleDue) string {
	var lines strings.Builder
	fmt.Fprintf(&lines, "%s needs closing measurements, in %d finding(s), and %d lane test(s) are due (go run ./cmd/validate -cycle-due names each):", due.Record, len(due.Cells), len(due.Tests))
	for _, cell := range due.Cells {
		lines.WriteString("\n  " + cell.String())
	}
	return lines.String()
}

// HandStartDue consults measurement history only for the closing step.
// A scoped request runs through validate and keeps its own result.
func (w *improvement) HandStartDue(dispatch plan.Dispatch) (bool, string, error) {
	if !plan.JudgedByEveryModel(dispatch.Verify) {
		return false, "no closing measurement is dispatched", nil
	}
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
	}
	return true, "the closing step " + dispatch.Item + "/" + dispatch.Step + " needs timings and " + uncoveredBy(uncovered), nil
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
