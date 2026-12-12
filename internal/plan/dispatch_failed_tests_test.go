package plan

import (
	"context"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// noneFailing is a trunk failing no test, as Failing reads it.
func noneFailing(context.Context, processlock.Trunk) ([]string, error) { return nil, nil }

// TestResolveDispatchNamesTheFailingTestsNoRowNames verifies SQA-618 and SQA-694: -next names every test the trunk
// fails by the rule it is given (Failing: landing.FailingTests at every caller) that no open row names, beside its row
// or before the measurement an empty plan starts, so a failure cannot sit unnoticed; it names none the rule does not,
// and a rule that cannot read the failures is the dispatch's error. The dispatch had read the raw records.
func TestResolveDispatchNamesTheFailingTestsNoRowNames(t *testing.T) {
	t.Parallel()
	failing := func(context.Context, processlock.Trunk) ([]string, error) {
		return []string{"overgo/internal/alpha TestNamed", "overgo/internal/alpha TestStillBroken"}, nil
	}
	named := planRepository(t, Plan{Campaign: "fixture", Items: []Item{{ID: "fix", Title: "Fix TestNamed", Steps: []Step{{ID: "do", Title: "Do", Verify: "true"}}}}})
	dispatched := testcheck.Must(ResolveDispatch(t.Context(), named, DispatchRequest{}, failing))(t)
	if want := []string{"overgo/internal/alpha TestStillBroken"}; !slices.Equal(dispatched.FailedTests, want) || !strings.HasSuffix(dispatched.Line, "(failed lane tests: overgo/internal/alpha TestStillBroken)") {
		t.Errorf("beside a row naming one failing test the dispatch names %v in %q; want %v", dispatched.FailedTests, dispatched.Line, want)
	}
	empty := planRepository(t, Plan{Campaign: "fixture"})
	if line := testcheck.Must(ResolveDispatch(t.Context(), empty, DispatchRequest{}, failing))(t).Line; !strings.Contains(line, "fix or retire the failed lane tests: overgo/internal/alpha TestNamed, overgo/internal/alpha TestStillBroken") {
		t.Errorf("an empty plan's dispatch reads %q; want both failing tests named before the measurement", line)
	}
	if clean := testcheck.Must(ResolveDispatch(t.Context(), empty, DispatchRequest{}, noneFailing))(t); len(clean.FailedTests) != 0 {
		t.Errorf("a trunk failing no test dispatched %v as failing", clean.FailedTests)
	}
	if _, err := ResolveDispatch(t.Context(), empty, DispatchRequest{}, func(context.Context, processlock.Trunk) ([]string, error) { return nil, os.ErrPermission }); !errors.Is(err, os.ErrPermission) {
		t.Errorf("unreadable failures dispatched with %v; want their error", err)
	}
}
