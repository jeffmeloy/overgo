package landing

import (
	"fmt"
	"slices"
	"strings"

	"overgo/internal/plan"
	"overgo/internal/verifycmd"
)

// The trailers a commit states a row's altered terms with, a step it removes without landing it, and the change of the
// campaign's scope its owner approved.
const (
	changedCheckTrailer  = "Changed-Check"
	changedFilesTrailer  = "Changed-Files"
	retiredRowTrailer    = "Retired-Row"
	approvedScopeTrailer = "Approved-Scope"
)

// listedFilesLabel formats a step's file list for commit trailers and plan change notes, naming an open list explicitly.
func listedFilesLabel(files []string) string {
	if len(files) == 0 {
		return "none"
	}
	return strings.Join(files, ", ")
}

// termsChanged writes each row's check and file list a change alters, old and
// new, so a weakened check or widened file list reads in the commit. A row the
// change adds or removes has no term to set beside its own.
func termsChanged(before, after plan.Plan) []string {
	var changed []string
	for _, item := range after.Items {
		at := slices.IndexFunc(before.Items, func(held plan.Item) bool { return held.ID == item.ID })
		if at < 0 {
			continue
		}
		held := before.Items[at]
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

// preserveChecks compares the checks before advancing any step, including a filing that lands none.
// A retirement removes work without earning credit. A surviving step must still prove its own obligations.
func preserveChecks(before, after plan.Plan) error {
	for _, item := range before.Items {
		for _, prior := range item.Steps {
			next, live := plan.ExactStep(after, item.ID, prior.ID)
			row := item.ID + "/" + prior.ID
			if !live && slices.ContainsFunc(after.Retired, func(r plan.Retirement) bool {
				return (r.Row == row || r.Row == item.ID) && strings.TrimSpace(r.Reason) != ""
			}) {
				continue
			}
			if prior.VerificationBatch != nil {
				for _, check := range prior.VerificationBatch.Checkpoints {
					if next.VerificationBatch == nil || !slices.ContainsFunc(next.VerificationBatch.Checkpoints, func(c plan.VerificationCheckpoint) bool { return c.ID == check.ID && c.Verify == check.Verify }) {
						return fmt.Errorf("land: %s %s: restore checkpoint %s or explicitly retire the step", row, weakensACheck, check.ID)
					}
				}
			}
			if prior.Verify == next.Verify || live && answeredCheck(before, after, plan.Ref{Item: item.ID, Step: prior.ID}, next.Verify) {
				continue
			}
			// A step split in its row keeps its check in the parts together. One removed whole is retired by name.
			whole := next.Verify
			if live {
				whole = splitCheck(before, after, item.ID, next)
			}
			if err := carriedCheck(prior.Verify, whole); err != nil {
				return fmt.Errorf("land: %s %s: %w, restore the accepted check or explicitly retire the step without credit", row, weakensACheck, err)
			}
		}
	}
	return nil
}

// splitCheck is the check a step of the row item has in after with the checks of the steps the row gained beside it: the
// whole a step split in its row is held to. One whose parts cannot be read as one plain chain is held to its own.
func splitCheck(before, after plan.Plan, item string, next plan.Step) string {
	checks := []string{next.Verify}
	for _, row := range after.Items {
		for _, step := range row.Steps {
			if _, held := plan.ExactStep(before, item, step.ID); row.ID == item && !held && step.Verify != "" {
				checks = append(checks, step.Verify)
			}
		}
	}
	whole := strings.Join(slices.DeleteFunc(checks, func(check string) bool { return check == "" }), " && ")
	if parsed, err := verifycmd.ParseVerify(whole); err != nil || parsed.Composite {
		return next.Verify
	}
	return whole
}

// answeredCheck requires an answer to a question already blocking this step, with the exact replacement
// command offered and chosen. An unrelated answer or a recommendation conveys no permission.
func answeredCheck(before, after plan.Plan, step plan.Ref, check string) bool {
	for _, d := range before.Decisions {
		if d.Covers(step) && slices.Contains(d.Options, check) && slices.ContainsFunc(after.Answered, func(a plan.Decision) bool {
			return a.ID == d.ID && a.Question == d.Question && a.Answer == check
		}) {
			return true
		}
	}
	return false
}

// carriedCheck allows literal tests to be split or grouped at the same packages and build settings.
// A gap's key identifies its cell and direction. Keep its complete command, including any restoration target.
func carriedCheck(prior, next string) error {
	old, err := verifycmd.ParseVerify(prior)
	if err != nil {
		return err
	}
	var now verifycmd.VerifyCommand
	if next != "" {
		if now, err = verifycmd.ParseVerify(next); err != nil {
			return err
		}
	}
	for _, required := range old.Segments {
		fields := required.Fields
		scorecard := len(fields) >= 3 && slices.Equal(fields[:3], []string{"go", "run", "./cmd/validate"}) && slices.ContainsFunc(fields[3:], func(field string) bool {
			name, _, _ := strings.Cut(strings.TrimLeft(field, "-"), "=")
			return name == "scorecard"
		})
		if required.Kind != verifycmd.SegmentGoTest && !scorecard && required.Target == nil {
			continue
		}
		if old.Composite || now.Composite {
			return fmt.Errorf("cannot establish equivalence of a composite verifier")
		}
		if required.Kind != verifycmd.SegmentGoTest || required.Target == nil || len(required.Target.Names) == 0 {
			if !slices.ContainsFunc(now.Segments, func(s verifycmd.VerifySegment) bool {
				return slices.Equal(required.Env, s.Env) && slices.Equal(fields, s.Fields)
			}) {
				return fmt.Errorf("missing %q", strings.Join(fields, " "))
			}
			continue
		}
		found := map[string]bool{}
		for _, s := range now.Segments {
			if s.Kind != verifycmd.SegmentGoTest || s.Target == nil || s.Short != required.Short || !slices.Equal(s.Env, required.Env) ||
				!slices.Equal(s.Packages, required.Packages) || !slices.Equal(s.Flags, required.Flags) || !slices.Equal(testArguments(s), testArguments(required)) {
				continue
			}
			for _, name := range s.Target.Names {
				found[name] = true
			}
		}
		if err := required.Target.RequireNames(found); err != nil {
			return err
		}
	}
	return nil
}

// testArguments returns the arguments passed to the test binary after Go stops parsing flags.
func testArguments(s verifycmd.VerifySegment) []string {
	if at := slices.Index(s.Fields, "-args"); at >= 0 {
		return s.Fields[at:]
	}
	return nil
}
