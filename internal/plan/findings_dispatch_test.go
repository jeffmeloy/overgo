package plan

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestDispatchPreservesPlanOrderAndNamesUnfiledFindings verifies SQA-630: dispatch keeps docs/plan.json order first
// without any severity-label override, names every unfiled open finding in register order beside the step, and omits
// findings answered implemented or declined while keeping deferred ones visible.
func TestDispatchPreservesPlanOrderAndNamesUnfiledFindings(t *testing.T) {
	t.Parallel()
	repository := planRepository(t, Plan{Campaign: "fixture", Items: []Item{{ID: "row", Title: "Row",
		Steps: []Step{{ID: "do", Title: "Do", Verify: "true"}}}}})
	register := func(triage string) {
		t.Helper()
		testcheck.NoError(t, os.WriteFile(filepath.Join(repository, filepath.FromSlash(FindingsRegister)), []byte(`{"findings": [
			{"id": "SQA-7", "actual": "an urgent defect"},
			{"id": "SQA-10", "actual": "a second-rank defect"}],
			"master_lead_triage": {"findings": {`+triage+`}}}`), 0o644))
	}
	line := func() string {
		t.Helper()
		return testcheck.Must(ResolveDispatch(t.Context(), repository, DispatchRequest{Mode: ExecutionInteractive}))(t).Line
	}
	answered := func(id, action, actual string) string {
		return `"` + id + `": {"action": "` + action + `", "answered": "` + openFinding{Actual: actual}.answeredAs() + `"}`
	}
	urgent, second := answered("SQA-7", "implemented", "an urgent defect"), answered("SQA-10", "declined", "a second-rank defect")
	register("")
	if got := line(); !strings.HasPrefix(got, "row / do:") || !strings.HasSuffix(got, "(findings no row names: SQA-7, SQA-10)") {
		t.Fatalf("with unfiled findings the dispatch reads %q, want row/do first and both findings in register order", got)
	}
	register(urgent)
	if got := line(); !strings.HasPrefix(got, "row / do:") || !strings.HasSuffix(got, "(findings no row names: SQA-10)") || strings.Contains(got, "SQA-7") {
		t.Fatalf("with SQA-7 implemented the dispatch reads %q, want row/do first and SQA-10 alone named", got)
	}
	register(urgent + ", " + answered("SQA-10", "deferred", "a second-rank defect"))
	if got := line(); !strings.HasSuffix(got, "(findings no row names: SQA-10)") {
		t.Fatalf("with SQA-10 deferred the dispatch reads %q, want SQA-10 still named", got)
	}
	register(urgent + ", " + second)
	if got := line(); strings.Contains(got, "SQA-") {
		t.Fatalf("with both findings answered, one declined, the dispatch reads %q, want neither named", got)
	}
}
