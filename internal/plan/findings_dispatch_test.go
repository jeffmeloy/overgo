package plan

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAFindingIsAnsweredOnlyByARowNamingIt verifies that a review's findings never enter the queue by themselves:
// dispatch keeps docs/plan.json's order, naming no finding beside the step and asking for no row of one. It had told
// every session to file each open finding as a row, and 170 of the campaign's 575 changes of the plan added steps.
func TestAFindingIsAnsweredOnlyByARowNamingIt(t *testing.T) {
	t.Parallel()
	repository := planRepository(t, Plan{Campaign: "fixture", Items: []Item{
		{ID: "row", Title: "Row", Steps: []Step{{ID: "do", Title: "Do", Verify: "true"}}},
		{ID: "fix", Title: "Fix the urgent defect (SQA-7)", Steps: []Step{{ID: "do", Title: "Fix it", Verify: "true"}}}}})
	testcheck.NoError(t, os.WriteFile(filepath.Join(repository, filepath.FromSlash(FindingsRegister)), []byte(`{"findings": [
		{"id": "SQA-7", "actual": "an urgent defect"},
		{"id": "SQA-12", "actual": "a second-rank defect"},
		{"id": "SQA-10", "actual": "a third-rank defect"}]}`), 0o644))
	line := testcheck.Must(ResolveDispatch(t.Context(), repository, DispatchRequest{Mode: ExecutionInteractive}, noneFailing))(t).Line
	if !strings.HasPrefix(line, "row / do:") || strings.Contains(line, "SQA-") {
		t.Fatalf("the dispatch reads %q, want row/do and no finding of the register", line)
	}
}
