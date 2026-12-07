package landing

import (
	"slices"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestTheReviewProcessLandsWithTheRegister verifies that every landing commits the reviewer's process document
// (docs/sqa.md) where it changed, as it does the plan and the findings register, whatever its step lists: a plan-only
// landing's scope holds it, a step's scope holds it beside the step's own files, and a change to the plan and it alone
// is still a change of the plan alone (owner, 2026-12-07: the reviewer edits it, and the lead commits it with the next
// commit).
func TestTheReviewProcessLandsWithTheRegister(t *testing.T) {
	t.Parallel()
	planOnly := &landing{Options: Options{Ref: PlanOnlyRef}}
	if scope := testcheck.Must(planOnly.commitScope(t.Context()))(t); !slices.Contains(scope, reviewProcess) || !slices.Contains(scope, findingsRegister) {
		t.Fatalf("a plan-only landing commits %q, want the plan, the register and %s", scope, reviewProcess)
	}
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage})
	if scope := testcheck.Must(fixture.candidate().commitScope(t.Context()))(t); !slices.Contains(scope, reviewProcess) || !slices.Contains(scope, plan.Path) {
		t.Fatalf("a step's landing commits %q, want its files beside the plan, the register and %s", scope, reviewProcess)
	}
	planOnly.paths = []string{plan.Path, reviewProcess}
	if !planOnly.planOnly() {
		t.Fatalf("a change to %v is not read as a change of the plan alone", planOnly.paths)
	}
	planOnly.paths = append(planOnly.paths, "internal/p/p.go")
	if planOnly.planOnly() {
		t.Fatalf("a change to %v is read as a change of the plan alone", planOnly.paths)
	}
}
