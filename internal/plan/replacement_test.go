package plan

import (
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAReplacementIsApprovedForOneKeyPinAndControl holds a decision that asks to replace a restoration pin with its
// matched control to asking for exactly one (linux-evidence/decisions): the lead's decision, offering exactly
// ReplaceThePin and KeepThePin, of one key, with its pin, its control and a reason. A blanket key naming two, a missing
// pin or reason, a missing control under a control's answers, other options and a second open decision
// for the same key are refused. Saved
// answered with ReplaceThePin, its replacement is kept in the plan's approvals under the decision's name, which landings
// keep; answered KeepThePin, nothing is approved. Open, it blocks each step it gates (ReplacementGates,
// restoration-evidence/admission): the decline its key names and the grouped check of matched controls, refused where
// it blocks either not, while a decline of another key is no gate of it and is dispatched while the lead decides.
func TestAReplacementIsApprovedForOneKeyPinAndControl(t *testing.T) {
	t.Parallel()
	replacement := Replacement{Key: "scorecard-regressed-c24f1dc88d442313", Pin: 900.563, Control: "evidence:sha256:" + "ab", Reason: "its load start was never recorded"}
	decision := func(id string, change func(*Decision)) Decision {
		asked := replacement
		made := Decision{ID: id, Question: "Replace the pin with its matched control?", Options: []string{ReplaceThePin, KeepThePin}, Recommendation: ReplaceThePin,
			Asked: "2026-12-13", Replaces: &asked}
		if change != nil {
			change(&made)
		}
		return made
	}
	if err := Validate(Plan{Campaign: "fixture", Decisions: []Decision{decision("replace", nil)}}); err != nil {
		t.Fatalf("a decision replacing one pin with its control is refused: %v", err)
	}
	for name, change := range map[string]func(*Decision){
		"a blanket key":                        func(made *Decision) { made.Replaces.Key += ",scorecard-regressed-ff9470d1916d140b" },
		"no pin":                               func(made *Decision) { made.Replaces.Pin = 0 },
		"no control under a control's answers": func(made *Decision) { made.Replaces.Control = "" },
		"no reason":                            func(made *Decision) { made.Replaces.Reason = " " },
		"other options": func(made *Decision) {
			made.Options, made.Recommendation = []string{ReplaceThePin, "keep the pin for now"}, ReplaceThePin
		},
		"a named approval": func(made *Decision) { made.Replaces.Decision = "replace" },
	} {
		if err := Validate(Plan{Campaign: "fixture", Decisions: []Decision{decision("replace", change)}}); err == nil {
			t.Errorf("a replacement decision with %s is accepted, want it refused", name)
		}
	}
	if err := Validate(Plan{Campaign: "fixture", Decisions: []Decision{decision("replace", nil), decision("again", nil)}}); err == nil {
		t.Errorf("two open decisions replacing one key's pin are accepted, want them refused")
	}

	row := func(id, step, verify string) Item {
		return Item{ID: id, Title: id, Steps: []Step{{ID: step, Title: step, Verify: verify}}}
	}
	gated := Plan{Campaign: "fixture", Items: []Item{
		row(replacement.Key, "do", "go run ./cmd/validate -scorecard -gap "+replacement.Key+" -target 900.563"),
		row("restoration-controls", "loads", "go run ./cmd/validate -check-restoration-controls load-time"),
		row("scorecard-regressed-ff9470d1916d140b", "do", "go run ./cmd/validate -scorecard -gap scorecard-regressed-ff9470d1916d140b -target 7232.23"),
	}}
	gated.Decisions = []Decision{decision("replace", nil)}
	if err := Validate(gated); err == nil || !strings.Contains(err.Error(), replacement.Key+"/do") || !strings.Contains(err.Error(), "restoration-controls/loads") ||
		strings.Contains(err.Error(), "scorecard-regressed-ff9470d1916d140b") {
		t.Errorf("an open replacement blocking nothing is %v; want it refused naming its decline and the grouped check, and not the other key's decline", err)
	}
	for _, blocks := range [][]string{{replacement.Key + "/do"}, {"restoration-controls"}} {
		gated.Decisions = []Decision{decision("replace", func(made *Decision) { made.Blocks = blocks })}
		if err := Validate(gated); err == nil {
			t.Errorf("an open replacement blocking only %v is accepted; want it refused for the step it gates and does not block", blocks)
		}
	}
	gated.Decisions = []Decision{decision("replace", func(made *Decision) { made.Blocks = []string{replacement.Key, "restoration-controls/loads"} })}
	testcheck.NoError(t, Validate(gated))
	if dispatch := testcheck.Must(selectDispatch(gated, ""))(t); dispatch.Item != "scorecard-regressed-ff9470d1916d140b" {
		t.Errorf("with the question open, -next dispatched %+v; want the other key's decline", dispatch)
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

// TestMatchedControlIsALeadDecision follows a frozen comparison through dispatch without any routing flags.
// Independent work runs while the decision is open. The last row requires the lead's explicit pretrial answer.
func TestMatchedControlIsALeadDecision(t *testing.T) {
	t.Parallel()
	document := decisionFixture()
	key := "scorecard-regressed-0000000000000001"
	document.Items[0].Steps[0].Verify = "go run ./cmd/validate -scorecard -gap " + key + " -target 1"
	decision := &document.Decisions[0]
	decision.Options, decision.Recommendation = []string{ReplaceThePin, KeepThePin}, ReplaceThePin
	decision.Replaces = &Replacement{Key: key, Pin: 1, Reason: "measure the same load", Control: "evidence:sha256:" + strings.Repeat("a", 64)}
	testcheck.NoError(t, Validate(document))
	if got := DispatchOf(document); got.Item != "second" || got.Waiting != "" {
		t.Fatalf("independent work stalled: %+v", got)
	}
	document.Items = document.Items[:1]
	got := DispatchOf(document)
	if got.Item != "" || len(got.Decided) != 0 || len(got.Answer) != 1 || got.Answer[0] != decision.ID ||
		!strings.Contains(got.Line, "the lead answers it now") || strings.Contains(got.Line, "owner") {
		t.Fatalf("want an explicit lead answer without an owner hold or automatic approval, got %+v", got)
	}
	if _, err := Advance(document, "first", "do", ""); err == nil {
		t.Fatal("a recommendation alone authorized the comparison")
	}
	answered := testcheck.Must(Answer(document, decision.ID, ReplaceThePin))(t)
	if got := DispatchOf(answered); got.Item != "first" || len(got.Answer) != 0 {
		t.Fatalf("the lead answer left the row held: %+v", got)
	}
	decision.Replaces.Control = ""
	decision.Options, decision.Recommendation = []string{AcceptTheValue, KeepThePin}, AcceptTheValue
	testcheck.NoError(t, Validate(document))
	if got := DispatchOf(document); got.Item != "" || len(got.Decided) != 0 || !slices.Equal(got.Answer, []string{decision.ID}) || !strings.Contains(got.Line, "before accepting a fixed value") {
		t.Fatalf("fixed value needs a separate lead answer: %+v", got)
	}
	if _, err := Advance(document, "first", "do", ""); err == nil {
		t.Fatal("a recommendation alone accepted a new fixed value")
	}
	answered = testcheck.Must(Answer(document, decision.ID, AcceptTheValue))(t)
	if got := DispatchOf(answered); got.Item != "first" || len(got.Answer) != 0 {
		t.Fatalf("the accepted value left the row held: %+v", got)
	}
}

// TestAnAcceptedValueIsApprovedForOneKeyAndPin holds a decision that accepts a value in a restoration pin's place, naming
// no control (Replacement.Accepts, linux-close/peak-acceptance), to the rules a matched control's is held to: the
// lead's explicit approval, offering exactly AcceptTheValue and KeepThePin, of one key, with a finite pin and a reason, the
// attribution of the change. One with no reason, a pin that is not a number or is infinite, or a control's answers is
// refused. Saved answered with AcceptTheValue, it is kept in the plan's approvals under the decision's name.
func TestAnAcceptedValueIsApprovedForOneKeyAndPin(t *testing.T) {
	t.Parallel()
	accepted := Replacement{Key: "scorecard-regressed-206f3f994f77c003", Pin: 5.0067407056e10, Reason: "the expert cache filled what a smaller reserve gave back"}
	decision := func(change func(*Decision)) Decision {
		asked := accepted
		made := Decision{ID: "replace-pin-206f3f994f77c003", Question: "Accept 5.0067407056e10 bytes as the pin?", Options: []string{AcceptTheValue, KeepThePin},
			Recommendation: AcceptTheValue, Asked: "2026-12-14", Replaces: &asked}
		if change != nil {
			change(&made)
		}
		return made
	}
	testcheck.NoError(t, Validate(Plan{Campaign: "fixture", Decisions: []Decision{decision(nil)}}))
	for name, change := range map[string]func(*Decision){
		"no reason":         func(made *Decision) { made.Replaces.Reason = "" },
		"a pin of no value": func(made *Decision) { made.Replaces.Pin = math.NaN() },
		"an infinite pin":   func(made *Decision) { made.Replaces.Pin = math.Inf(1) },
		"a control's answers": func(made *Decision) {
			made.Options, made.Recommendation = []string{ReplaceThePin, KeepThePin}, ReplaceThePin
		},
	} {
		if err := Validate(Plan{Campaign: "fixture", Decisions: []Decision{decision(change)}}); err == nil {
			t.Errorf("an accepted value with %s is accepted, want it refused", name)
		}
	}
	path := filepath.Join(t.TempDir(), "plan.json")
	testcheck.NoError(t, Save(path, Plan{Campaign: "fixture", Decisions: []Decision{decision(func(made *Decision) { made.Answer = AcceptTheValue })}}))
	missing := decision(func(made *Decision) { made.Replaces.Reason, made.Answer = "", AcceptTheValue })
	if err := Save(path, Plan{Campaign: "fixture", Decisions: []Decision{missing}}); err == nil {
		t.Fatal("saving an already answered change bypassed the attribution check")
	}
	want := accepted
	want.Decision = "replace-pin-206f3f994f77c003"
	if saved := testcheck.Must(Load(path))(t); len(saved.Replacements) != 1 || saved.Replacements[0] != want || !saved.Replacements[0].Accepts() {
		t.Fatalf("the plan saved with the accepted value approved holds approvals %+v; want it alone, under its decision", saved.Replacements)
	}
}
