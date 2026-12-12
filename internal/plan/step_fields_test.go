package plan

import (
	"encoding/json"
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// stepFields are what a step of the live plan holds beside its id: its title, its check (verify), the live card work
// its host check cannot show (card_work), the files it may write, its order (depends_on), and its cause and what it
// serves (rationale).
var stepFields = []string{"id", "title", "verify", "card_work", "files", "depends_on", "rationale"}

// TestAStepHoldsOnlyItsFields holds every step of the live plan, as the plan reads it, to its id and fields
// (stepFields), and every item to no owner and no status (single-source/step-fields): all 76 open steps held status
// "open" and all 45 items status "open" and owner "master-lead", the plan's own lane, so neither field told one row from
// another, while dispatch read them on every call.
func TestAStepHoldsOnlyItsFields(t *testing.T) {
	t.Parallel()
	document := testcheck.Must(Load(filepath.Join(testcheck.RepoRoot(t), filepath.FromSlash(Path))))(t)
	for _, item := range document.Items {
		var held map[string]json.RawMessage
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(item))(t), &held))
		for _, gone := range []string{"owner", "status"} {
			if _, kept := held[gone]; kept {
				t.Errorf("item %s holds a %s", item.ID, gone)
			}
		}
		for _, step := range item.Steps {
			var fields map[string]json.RawMessage
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(step))(t), &fields))
			for _, name := range slices.Sorted(maps.Keys(fields)) {
				if !slices.Contains(stepFields, name) {
					t.Errorf("step %s/%s holds %s, beside its id and fields %v", item.ID, step.ID, name, stepFields)
				}
			}
		}
	}
}

// TestPlanSaveRefusesOversizedRationale verifies SQA-574: plan.Save and
// plan.Validate refuse any open step whose rationale exceeds
// MaxStepRationaleBytes at write time, replacing the live-file check.
func TestPlanSaveRefusesOversizedRationale(t *testing.T) {
	t.Parallel()
	planPath := filepath.Join(t.TempDir(), "plan.json")
	doc := Plan{
		Campaign: "fixture",
		Items: []Item{{
			ID: "row", Title: "Row",
			Steps: []Step{{ID: "do", Title: "Do", Verify: "true", Rationale: strings.Repeat("x", MaxStepRationaleBytes)}},
		}},
	}
	testcheck.NoError(t, Save(planPath, doc))
	doc.Items[0].Steps[0].Rationale = strings.Repeat("x", MaxStepRationaleBytes+1)
	if err := Save(planPath, doc); err == nil || !strings.Contains(err.Error(), "rationale is") {
		t.Fatalf("Save with %d-byte rationale = %v; want refusal naming rationale cap", MaxStepRationaleBytes+1, err)
	}
}
