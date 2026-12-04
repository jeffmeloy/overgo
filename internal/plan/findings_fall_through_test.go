package plan

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestFindingsToFileKeepsEveryOpenFindingInRegisterOrder verifies SQA-630: every open finding no row names is returned
// in the register's own severity order without P-notation labels or filtering, SQA-33 is not matched by SQA-334, and
// once every finding is named by a row none remains.
func TestFindingsToFileKeepsEveryOpenFindingInRegisterOrder(t *testing.T) {
	t.Parallel()
	register := []byte(`{"branch": "master", "findings": [
		{"id": "SQA-7", "actual": "an urgent defect"},
		{"id": "SQA-10", "actual": "a second-rank defect", "files": []},
		{"id": "SQA-33", "actual": "a defect a row names"},
		{"id": "SQA-334", "actual": "a low-rank tidy"}]}`)
	document := Plan{Campaign: "fixture", Items: []Item{{ID: "row", Title: "Row",
		Steps: []Step{{ID: "do", Title: "Do", Rationale: "SQA-33 asks for it."}}}}}
	filed := testcheck.Must(FindingsToFile(document, register))(t)
	want := []string{"SQA-7: an urgent defect", "SQA-10: a second-rank defect", "SQA-334: a low-rank tidy"}
	if !slices.Equal(filed, want) {
		t.Fatalf("the findings to file = %v, want %v", filed, want)
	}
	unnamed := Plan{Campaign: "fixture"}
	if all := testcheck.Must(FindingsToFile(unnamed, register))(t); len(all) != 4 || !strings.HasPrefix(all[2], "SQA-33:") {
		t.Fatalf("with no row naming them, the findings to file = %v, want all four in register order", all)
	}
	line := dispatchLine(Dispatch{Complete: true, Findings: filed})
	if strings.Contains(line, "before the measurement run") || !strings.Contains(line, "SQA-7: an urgent defect") || !strings.Contains(line, "SQA-334: a low-rank tidy") {
		t.Fatalf("an empty plan's line = %q, want every unfiled finding named without empty-plan measurement prose", line)
	}
	document.Items[0].Steps[0].Rationale += " SQA-7, SQA-10, and SQA-334 too."
	if filed := testcheck.Must(FindingsToFile(document, register))(t); len(filed) != 0 {
		t.Fatalf("with every open finding named, the findings to file = %v, want none", filed)
	}
	if line := dispatchLine(Dispatch{Complete: true}); line != "plan complete: every item is done" {
		t.Fatalf("an empty plan with nothing to file reads %q", line)
	}
}
