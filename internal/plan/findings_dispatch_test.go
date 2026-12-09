package plan

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAFindingIsAnsweredOnlyByARowNamingIt verifies SQA-630: dispatch keeps docs/plan.json order first
// without any severity-label override, and names beside the step every open finding no row names, in register order;
// a row naming a finding's id answers it, the register being the reviewer's alone (register-is-the-reviewers).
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
	if !strings.HasPrefix(line, "row / do:") || !strings.HasSuffix(line, "(findings no row names: SQA-12, SQA-10)") || strings.Contains(line, "SQA-7") {
		t.Fatalf("the dispatch reads %q, want row/do first and SQA-12 then SQA-10 named, SQA-7 answered by its row", line)
	}
}
