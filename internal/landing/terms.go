package landing

import (
	"fmt"
	"io/fs"
	"slices"
	"strings"

	"overgo/internal/plan"
	"overgo/internal/verifycmd"
)

// The trailers a commit states a row's altered terms with, and a step it removes without landing it.
const (
	changedCheckTrailer = "Changed-Check"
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
			if prior.RequiresWin && !next.RequiresWin {
				return fmt.Errorf("land: %s %s: restore requires_win", row, weakensACheck)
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
			if err := carriedCheck(prior.Verify, next.Verify); err != nil {
				return fmt.Errorf("land: %s %s: %w, restore the accepted check or explicitly retire the step without credit", row, weakensACheck, err)
			}
		}
	}
	return nil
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

// carriedCheck allows literal tests to be split, grouped or moved between
// concrete packages. The commit records both commands through termsChanged.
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
		for _, name := range required.Target.Names {
			want := testPackages(old, required, name)
			if got := testPackages(now, required, name); got < want {
				return fmt.Errorf("keep %s in %d distinct package selections with the environment, flags and arguments of %q (found %d)", name, want, required.Source, got)
			}
		}
	}
	return nil
}

// testPackages counts each package only once. Two packages holding TestA
// cannot be replaced with two invocations of the same TestA in one package.
// Multi-package selectors and patterns keep their exact scope.
func testPackages(command verifycmd.VerifyCommand, required verifycmd.VerifySegment, name string) int {
	concrete := func(packages []string) bool {
		if len(packages) != 1 {
			return false
		}
		path, local := strings.CutPrefix(packages[0], "./")
		return local && path != "." && fs.ValidPath(path) && !strings.Contains(path, "...") && !strings.HasSuffix(path, ".go")
	}
	found := map[string]bool{}
	for _, s := range command.Segments {
		if s.Kind != verifycmd.SegmentGoTest || s.Target == nil || !slices.Contains(s.Target.Names, name) ||
			s.Short != required.Short || !slices.Equal(s.Env, required.Env) || !slices.Equal(s.Flags, required.Flags) ||
			!slices.Equal(testArguments(s), testArguments(required)) {
			continue
		}
		if slices.Equal(s.Packages, required.Packages) || concrete(s.Packages) && concrete(required.Packages) {
			found[strings.Join(s.Packages, " ")] = true
		}
	}
	return len(found)
}

// testArguments returns the arguments passed to the test binary after Go stops parsing flags.
func testArguments(s verifycmd.VerifySegment) []string {
	if at := slices.Index(s.Fields, "-args"); at >= 0 {
		return s.Fields[at:]
	}
	return nil
}
