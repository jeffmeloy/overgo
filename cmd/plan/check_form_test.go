package main

import (
	"strings"
	"testing"

	"overgo/internal/plan"
)

// TestACheckThatCannotRunAsWrittenIsRefusedWhenFiled holds check-form: a check the commit's form stage cannot run as
// written is refused when its step is filed, by -add, -addstep, -setverify or a document's rows, with the form stage's
// reason, and the checks the plan's steps take are not. A plain chain whose first segment only assigns runs nothing
// of its own and is refused; full-measurement/run's check, which assigned a command's output in a composite command,
// is a check (check-form-reads, SQA-483).
func TestACheckThatCannotRunAsWrittenIsRefusedWhenFiled(t *testing.T) {
	t.Parallel()
	const refused = "A=1 && go test ./internal/plan -run '^TestX$'"
	if err := plan.ValidateVerify(refused); err == nil || !strings.Contains(err.Error(), "cannot run as written") || !strings.Contains(err.Error(), "runs nothing") {
		t.Fatalf("a plain chain whose first segment only assigns is filed: %v", err)
	}
	for _, command := range []string{
		`s=$(go run ./cmd/validate -scorecard) && for m in Un-0; do printf '%s\n' "$s" | grep -qE "^\| $m \|" || exit 1; done`,
		"go run ./cmd/validate > /dev/null",
		"git merge-base --is-ancestor 3fe41bfa0 HEAD && go run ./cmd/validate -lanes-passed-at 3fe41bfa0",
		"go run ./cmd/validate -scorecard | grep -oE '^\\| Un-0 \\| image-gen \\| [0-9]' | sort -u | wc -l | grep -qx 1",
	} {
		if err := plan.ValidateVerify(command); err != nil {
			t.Errorf("%q may be a check: %v", command, err)
		}
	}
	rows := []plan.Item{{ID: "measured", Steps: []plan.Step{{ID: "run", Verify: refused}}}}
	if err := plan.ValidateNewVerifiers(plan.Plan{}, rows); err == nil || !strings.HasPrefix(err.Error(), "measured/run: ") {
		t.Fatalf("rows filed whole are refused by the step whose check cannot run as written: %v", err)
	}
}

// TestACheckNoWorkCanPassIsRefusedWhenFiled holds check-form-reads/do (SQA-482): the check false, which fails at its
// commit whatever the work does, is refused when filed, with the edit that names the test the change will add, and a
// check naming that test is filed. measured-names-first/do, contended-credit/do, user-size-inapplicable/do and
// flash-next-projection/do were each filed with false, retired, and landed under another step.
func TestACheckNoWorkCanPassIsRefusedWhenFiled(t *testing.T) {
	t.Parallel()
	for _, command := range []string{"false", " false "} {
		if err := plan.ValidateVerify(command); err == nil || !strings.Contains(err.Error(), "fails whatever the work does") {
			t.Errorf("the check %q was filed as %v; want it refused", command, err)
		}
	}
	if err := plan.ValidateVerify("go test ./internal/plan -count=1 -run '^TestTheChangesOwnTest$'"); err != nil {
		t.Errorf("a check naming the test the change will add was refused: %v", err)
	}
}

// TestACheckThatRepeatsATestIsRefusedWhenFiled holds clone-process/check-repeats: a check that runs a test more than
// once passes no commit, since the commit's verify stage takes one run of a test as its evidence and calls a test
// that ran again ineligible, so it is refused when filed, with what to do in its place. clone-process/hub-test-order
// was filed with -count=4000, to show a fault of one run in a hundred gone, and its first preflight refused it six
// minutes in (2026-11-27). A check that runs once, with the count given or not, is filed, and so is a command that is
// no go test and has a count of its own.
func TestACheckThatRepeatsATestIsRefusedWhenFiled(t *testing.T) {
	t.Parallel()
	for _, command := range []string{
		"go test ./internal/server -count=4000 -run '^TestEventHubFansOutOnce$'",
		"go test ./internal/server -count 2 -run '^TestEventHubFansOutOnce$'",
		"go vet ./internal/server && go test ./internal/server -count=3",
	} {
		if err := plan.ValidateVerify(command); err == nil || !strings.Contains(err.Error(), "one run of a test") {
			t.Errorf("the check %q was filed as %v; want it refused as one that repeats a test", command, err)
		}
	}
	for _, command := range []string{
		"go test ./internal/server -count=1 -run '^TestEventHubFansOutOnce$'",
		"go test ./internal/server -run '^TestEventHubFansOutOnce$'",
		"OVERGO_WEBUI_LANE=1 go test ./internal/webuilane -count=1 -run '^TestWebUIBrowserCaptureWaitsForTransition$'",
	} {
		if err := plan.ValidateVerify(command); err != nil {
			t.Errorf("the check %q, which runs its tests once, was refused: %v", command, err)
		}
	}
}
