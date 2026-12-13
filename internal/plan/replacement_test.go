package plan

import (
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestAReplacementIsApprovedForOneKeyPinAndControl holds a decision that asks to replace a restoration pin with its
// matched control to asking for exactly one (linux-evidence/decisions): the owner's scope-change, offering exactly
// ReplaceThePin and KeepThePin, of one key, with its pin, its control and a reason. A blanket key naming two, a missing
// pin, control or reason, another act, other options and a second open decision for the same key are refused. Saved
// answered with ReplaceThePin, its replacement is kept in the plan's approvals under the decision's name, which landings
// keep; answered KeepThePin, nothing is approved.
func TestAReplacementIsApprovedForOneKeyPinAndControl(t *testing.T) {
	t.Parallel()
	replacement := Replacement{Key: "scorecard-regressed-c24f1dc88d442313", Pin: 900.563, Control: "evidence:sha256:" + "ab", Reason: "its load start was never recorded"}
	decision := func(id string, change func(*Decision)) Decision {
		asked := replacement
		made := Decision{ID: id, Question: "Replace the pin with its matched control?", Options: []string{ReplaceThePin, KeepThePin}, Recommendation: ReplaceThePin,
			Asked: "2026-12-13", OwnersAct: OwnersActScopeChange, Replaces: &asked}
		if change != nil {
			change(&made)
		}
		return made
	}
	if err := Validate(Plan{Campaign: "fixture", Decisions: []Decision{decision("replace", nil)}}); err != nil {
		t.Fatalf("a decision replacing one pin with its control is refused: %v", err)
	}
	for name, change := range map[string]func(*Decision){
		"a blanket key": func(made *Decision) { made.Replaces.Key += ",scorecard-regressed-ff9470d1916d140b" },
		"no pin":        func(made *Decision) { made.Replaces.Pin = 0 },
		"no control":    func(made *Decision) { made.Replaces.Control = "" },
		"no reason":     func(made *Decision) { made.Replaces.Reason = " " },
		"another act":   func(made *Decision) { made.OwnersAct = OwnersActBudget },
		"other options": func(made *Decision) {
			made.Options, made.Recommendation = []string{ReplaceThePin, "keep the pin for now"}, ReplaceThePin
		},
		"a named approval":  func(made *Decision) { made.Replaces.Decision = "replace" },
		"no owner's answer": func(made *Decision) { made.OwnersAct = "" },
	} {
		if err := Validate(Plan{Campaign: "fixture", Decisions: []Decision{decision("replace", change)}}); err == nil {
			t.Errorf("a replacement decision with %s is accepted, want it refused", name)
		}
	}
	if err := Validate(Plan{Campaign: "fixture", Decisions: []Decision{decision("replace", nil), decision("again", nil)}}); err == nil {
		t.Errorf("two open decisions replacing one key's pin are accepted, want them refused")
	}

	path := filepath.Join(t.TempDir(), "plan.json")
	approved := decision("replace", func(made *Decision) { made.Answer = ReplaceThePin })
	kept := decision("keep", func(made *Decision) {
		made.Answer, made.Replaces.Key = KeepThePin, "scorecard-regressed-ff9470d1916d140b"
	})
	testcheck.NoError(t, Save(path, Plan{Campaign: "fixture", Decisions: []Decision{approved, kept}}))
	saved := testcheck.Must(Load(path))(t)
	want := replacement
	want.Decision = "replace"
	if len(saved.Replacements) != 1 || saved.Replacements[0] != want || len(saved.Answered) != 2 || len(saved.Decisions) != 0 {
		t.Fatalf("the plan saved with one approved and one declined replacement holds approvals %+v, answered %d and open %d; want the approved one alone, under its decision",
			saved.Replacements, len(saved.Answered), len(saved.Decisions))
	}
}
