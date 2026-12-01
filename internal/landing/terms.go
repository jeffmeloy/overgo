package landing

import (
	"fmt"
	"slices"
	"strings"

	"overgo/internal/plan"
)

// The trailers a commit states a row's altered terms with, and a step it removes without landing it.
const (
	changedCheckTrailer = "Changed-Check"
	changedCountTrailer = "Changed-Count"
	changedFilesTrailer = "Changed-Files"
	retiredRowTrailer   = "Retired-Row"
)

// listedFilesLabel formats a step's file list for commit trailers and plan change notes, naming an open list explicitly.
func listedFilesLabel(files []string) string {
	if len(files) == 0 {
		return "none"
	}
	return strings.Join(files, ", ")
}

// termsChanged writes each row's check, count and file list a change alters, old and new, so a weakened check, a raised
// count or a widened file list reads in the commit: a plan-only commit is judged by the plan it carries, and a change
// may raise its own count. A row the change adds or removes has no term to set beside its own.
func termsChanged(before, after plan.Plan) []string {
	var changed []string
	for _, item := range after.Items {
		at := slices.IndexFunc(before.Items, func(held plan.Item) bool { return held.ID == item.ID })
		if at < 0 {
			continue
		}
		held := before.Items[at]
		if held.Budget.Nodes != item.Budget.Nodes {
			changed = append(changed, fmt.Sprintf("%s: %s: %d -> %d: %q", changedCountTrailer, item.ID, held.Budget.Nodes, item.Budget.Nodes, item.Budget.Reason))
		}
		for _, step := range item.Steps {
			index := slices.IndexFunc(held.Steps, func(old plan.Step) bool { return old.ID == step.ID })
			if index >= 0 && held.Steps[index].Verify != step.Verify {
				changed = append(changed, fmt.Sprintf("%s: %s/%s: %q -> %q", changedCheckTrailer, item.ID, step.ID, held.Steps[index].Verify, step.Verify))
			}
			if index >= 0 && !slices.Equal(held.Steps[index].Files, step.Files) {
				changed = append(changed, fmt.Sprintf("%s: %s/%s: %q -> %q", changedFilesTrailer, item.ID, step.ID, listedFilesLabel(held.Steps[index].Files), listedFilesLabel(step.Files)))
			}
		}
	}
	return changed
}

// rowChanges are the steps a change removes from the plan without landing them, as item/step: a removed step is named
// in the commit and in its message, so no deletion passes unseen. A check put in place of a step's is named by its
// trailer (termsChanged), and its step lands under the check the trunk held (SQA-378).
func rowChanges(before, after plan.Plan) (removed []string) {
	for _, held := range before.Items {
		var kept []plan.Step
		if at := slices.IndexFunc(after.Items, func(item plan.Item) bool { return item.ID == held.ID }); at >= 0 {
			kept = after.Items[at].Steps
		}
		for _, step := range held.Steps {
			if !slices.ContainsFunc(kept, func(next plan.Step) bool { return next.ID == step.ID }) {
				removed = append(removed, held.ID+"/"+step.ID)
			}
		}
	}
	return removed
}
