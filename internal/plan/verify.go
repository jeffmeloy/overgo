package plan

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/processlock"
	"overgo/internal/runrecord"
)

// ValidateVerify checks a proposed verifier using the same parser as execution.
// The step's implementation may still need to add the tests it names.
func ValidateVerify(command string) error {
	switch {
	case strings.TrimSpace(command) == "false":
		// A check no work can pass fails at its commit whatever the step did (SQA-482: measured-names-first/do,
		// contended-credit/do, user-size-inapplicable/do and flash-next-projection/do were each filed with it, retired,
		// and landed under another step).
		return errors.New("plan: the check false fails whatever the work does; name the test the change will add (go test ./<package> -run '^<Test>$'), which the commit's form stage finds once it is written")
	case strings.Contains(command, processlock.StateDirectory):
		return fmt.Errorf("plan: a check reads %s by hand, which the gate's candidate checkout does not hold; ask the tool that keeps the records: go run ./cmd/validate -passed-since <commit> <package>.<Test>...", processlock.StateDirectory)
	}
	if strings.TrimSpace(command) == "" {
		return nil
	}
	parsed, err := runrecord.ParseVerify(command)
	if err != nil {
		return fmt.Errorf("plan: the check cannot run as written, as the commit's form stage reads it: %w", err)
	}
	// A check that runs a test more than once passes no commit: the verify stage takes one run of a test as its evidence
	// and calls a test that ran again ineligible (internal/testevidence). clone-process/hub-test-order was filed with
	// -count=4000 and refused so by its first preflight, six minutes in (2026-11-27).
	for _, segment := range parsed.Segments {
		// Lane switches belong to the command that runs the test. A preceding
		// command's environment cannot enable a later browser test.
		for _, field := range segment.Fields {
			if strings.Contains(field, clioptions.BrowserTestPrefix) && !slices.Contains(segment.Env, clioptions.WebUILaneEnvironment+"=1") ||
				strings.Contains(field, clioptions.ModelJourneyPrefix) && !slices.Contains(segment.Env, clioptions.ModelJourneyEnvironment+"=1") {
				return errors.New("plan: a browser test is evidence only where it runs (outside it the test skips): run a page acceptance with " + clioptions.WebUILaneEnvironment + "=1 and a model journey with " + clioptions.ModelJourneyEnvironment + "=1, as their lanes do")
			}
		}
		for _, flag := range segment.Flags {
			if count, found := strings.CutPrefix(flag, "-count="); segment.Kind == runrecord.SegmentGoTest && found && count != "1" {
				return fmt.Errorf("plan: the check runs its tests %s times (%s), and a commit takes one run of a test as its evidence and passes none that ran again; "+
					"run it once, and where the fault shows one run in many say the runs that show it gone in the step's reasoning or have the test repeat its own case", count, flag)
			}
		}
	}
	return nil
}

// ValidateNewVerifiers applies filing rules to new and changed checks.
// Unchanged checks retain their original terms until they are edited.
func ValidateNewVerifiers(before Plan, items []Item) error {
	for _, item := range items {
		for _, step := range item.Steps {
			if prior, ok := ExactStep(before, item.ID, step.ID); ok && prior.Verify == step.Verify {
				continue
			}
			if err := ValidateVerify(step.Verify); err != nil {
				return fmt.Errorf("%s/%s: %w", item.ID, step.ID, err)
			}
		}
	}
	return nil
}
