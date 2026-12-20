package plan

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/worklease"
)

// TestAnswerTakesOneOfTheOptions holds an answer to the decision's own
// options, given once: an option outside them, an unknown decision and a
// second answer are refused, and the original plan is left as it was.
func TestAnswerTakesOneOfTheOptions(t *testing.T) {
	t.Parallel()
	document := Plan{Decisions: []Decision{{ID: "choose", Question: "Which?", Options: []string{"a", "b"}, Recommendation: "a", Asked: "2026-09-28"}}}
	if _, err := Answer(document, "choose", "c"); err == nil {
		t.Fatal("an answer outside the options was recorded")
	}
	if _, err := Answer(document, "other", "a"); err == nil {
		t.Fatal("an answer to an unknown decision was recorded")
	}
	answered, err := Answer(document, "choose", "b")
	if err != nil || answered.Decisions[0].Answer != "b" || document.Decisions[0].Answer != "" {
		t.Fatalf("answered = %+v, original = %+v, %v", answered.Decisions, document.Decisions, err)
	}
	if _, err := Answer(answered, "choose", "a"); err == nil {
		t.Fatal("a second answer was recorded")
	}
}

// TestADecisionBlocksNamedItems holds what a decision blocks to item names and
// exact item/step references: a row that has landed and left the plan is still
// a name, and a blank entry, which blocks nothing while saying it blocks
// something, or a reference that is no item/step, is refused.
func TestADecisionBlocksNamedItems(t *testing.T) {
	t.Parallel()
	decision := Decision{ID: "choose", Question: "Which?", Options: []string{"a", "b"}, Recommendation: "a", Asked: "2026-09-28"}
	for _, blocks := range [][]string{nil, {"a-row-that-landed"}, {"a-row/a-step-that-landed", "a-row"}} {
		decision.Blocks = blocks
		if err := Validate(Plan{Campaign: "fixture", Decisions: []Decision{decision}}); err != nil {
			t.Fatalf("a decision blocking %q was refused: %v", blocks, err)
		}
	}
	for _, blocks := range [][]string{{""}, {"a-row", ""}, {"an/item/path"}, {"a-row/"}, {"/a-step"}} {
		decision.Blocks = blocks
		if err := Validate(Plan{Campaign: "fixture", Decisions: []Decision{decision}}); err == nil {
			t.Fatalf("a decision blocking %q was accepted", blocks)
		}
	}
}

// decisionFixture is a plan of two rows, the first blocked by an unanswered decision whose recommendation is a.
func decisionFixture() Plan {
	row := func(id string) Item {
		return Item{ID: id, Title: id, Steps: []Step{{ID: "do", Title: id, Verify: "true"}}}
	}
	decision := Decision{ID: "choose", Question: "Which?", Options: []string{"a", "b"}, Recommendation: "a", Blocks: []string{"first"}, Asked: "2026-09-28"}
	return Plan{Campaign: "fixture", Items: []Item{row("first"), row("second")}, Decisions: []Decision{decision}}
}

// TestDispatchPassesRowsAwaitingADecision holds dispatch to the open
// decisions: a row an unanswered decision blocks is passed over for the
// next ready row, and an answer releases it.
func TestDispatchPassesRowsAwaitingADecision(t *testing.T) {
	t.Parallel()
	document := decisionFixture()
	if dispatch, err := selectDispatch(document, ""); err != nil || dispatch.Item != "second" {
		t.Fatalf("with first awaiting a decision, dispatch = %+v, %v; want second", dispatch, err)
	}
	document.Decisions[0].Answer = "a"
	if dispatch, err := selectDispatch(document, ""); err != nil || dispatch.Item != "first" || len(dispatch.Decided) != 0 {
		t.Fatalf("with the decision answered, dispatch = %+v, %v; want first, no decision taken by default", dispatch, err)
	}
}

// TestAStepDecisionLeavesItsSiblingsRunnable holds a decision that blocks one step to that step: next and named work
// pass it for its ready sibling, batch admission refuses it and admits the sibling, and it cannot advance, while the
// sibling does; once the sibling leaves, dispatch reports the step held by name, and the owner's answer releases it. A
// decision naming the item still holds every step of it (SQA-816: linux-restoration-scope could not hold
// linux-evidence/reconstruct, and -next dispatched it before the owner's answer).
func TestAStepDecisionLeavesItsSiblingsRunnable(t *testing.T) {
	t.Parallel()
	document := Plan{Campaign: "fixture", Items: []Item{{ID: "pair", Title: "pair", Steps: []Step{
		{ID: "held", Title: "held", Verify: "true"}, {ID: "free", Title: "free", Verify: "true"},
	}}}, Decisions: []Decision{{ID: "scope", Question: "Which scope?", Options: []string{"a", "b"}, Recommendation: "a",
		Blocks: []string{"pair/held"}, Asked: "2026-12-13", OwnersAct: OwnersActScopeChange}}}
	held, free := Ref{Item: "pair", Step: "held"}, Ref{Item: "pair", Step: "free"}
	if dispatch := testcheck.Must(selectDispatch(document, ""))(t); dispatch.Item != "pair" || dispatch.Step != "free" {
		t.Fatalf("with pair/held awaiting the owner, -next dispatched %+v; want its sibling pair/free", dispatch)
	}
	testcheck.NoError(t, Validate(document))
	if dispatch := testcheck.Must(selectDispatch(document, held.String()))(t); dispatch.Item != "" || dispatch.Waiting == "" {
		t.Fatalf("pair/held asked for by name dispatched %+v; want it waiting", dispatch)
	}
	if dispatch := testcheck.Must(selectDispatch(document, free.String()))(t); dispatch.Step != "free" {
		t.Fatalf("pair/free asked for by name dispatched %+v; want it", dispatch)
	}
	for _, worker := range []bool{false, true} {
		if err := admits(document, worklease.UnassignedRole, worker, held); err == nil {
			t.Fatalf("worker=%v: a landing of pair/held was admitted while the owner's decision holds it", worker)
		}
		testcheck.NoError(t, admits(document, worklease.UnassignedRole, worker, free))
	}
	if _, err := Advance(document, held.Item, held.Step); err == nil || !strings.Contains(err.Error(), "pair/held is held by decision scope") {
		t.Fatalf("pair/held advanced under the owner's decision: %v", err)
	}
	alone := testcheck.Must(Advance(document, free.Item, free.Step))(t)
	if dispatch := testcheck.Must(selectDispatch(alone, ""))(t); dispatch.Item != "" || !strings.Contains(dispatch.Waiting, "pair/held is held by decision scope") {
		t.Fatalf("with only pair/held left, dispatch = %+v; want it reported held by name", dispatch)
	}
	if dispatch := testcheck.Must(selectDispatch(testcheck.Must(Answer(alone, "scope", "a"))(t), ""))(t); dispatch.Step != "held" {
		t.Fatalf("answered, dispatch = %+v; want pair/held", dispatch)
	}
	whole := document
	whole.Decisions = slices.Clone(document.Decisions)
	whole.Decisions[0].Blocks = []string{"pair"}
	if dispatch := testcheck.Must(selectDispatch(whole, ""))(t); dispatch.Item != "" || !strings.Contains(dispatch.Waiting, "pair is held by decision scope") {
		t.Fatalf("with the decision blocking the item, dispatch = %+v; want both steps held", dispatch)
	}
}

// TestAQuestionNeverHoldsTheLoop holds dispatch to never waiting on a question: when every open row waits on an
// unanswered decision, the row goes on under the decision's recommended option, and dispatch says so; the plan it
// read keeps the decision open, so an answer given before then is the one the row goes on under.
func TestAQuestionNeverHoldsTheLoop(t *testing.T) {
	t.Parallel()
	document := decisionFixture()
	document.Items = document.Items[:1]
	dispatch, err := selectDispatch(document, "")
	if err != nil || dispatch.Item != "first" || dispatch.Waiting != "" || len(dispatch.Decided) != 1 || dispatch.Decided[0] != "choose: a" ||
		!strings.Contains(dispatch.Line, "taken at the recommended option: choose: a") {
		t.Fatalf("with every row awaiting a decision, dispatch = %+v, %v; want first under the recommended option, said so", dispatch, err)
	}
	if document.Decisions[0].Answer != "" {
		t.Fatal("dispatch wrote an answer into the plan it read")
	}
}

// TestARowRunsOnlyUnderTheAnswerItWasWrittenFor: a row was written for its decision's recommendation. Answered that way it
// runs, and answered another way it is passed over, reported, and cannot land, until it is rewritten or retired.
func TestARowRunsOnlyUnderTheAnswerItWasWrittenFor(t *testing.T) {
	t.Parallel()
	document := decisionFixture()
	document.Decisions[0].Answer = "b"
	if dispatch, err := selectDispatch(document, ""); err != nil || dispatch.Item != "second" {
		t.Fatalf("answered another way, dispatch = %+v, %v; want second", dispatch, err)
	}
	if _, err := Advance(document, "first", "do"); err == nil {
		t.Fatal("a row answered another way landed")
	}
	document.Items = document.Items[:1]
	dispatch, err := selectDispatch(document, "")
	if err != nil || dispatch.Item != "" || !strings.Contains(dispatch.Waiting, "first is held by decision choose") {
		t.Fatalf("with only that row left, dispatch = %+v, %v; want it reported", dispatch, err)
	}
	document.Decisions[0].Answer = "a"
	if dispatch, err := selectDispatch(document, ""); err != nil || dispatch.Item != "first" {
		t.Fatalf("answered as written, dispatch = %+v, %v; want first", dispatch, err)
	}
	if _, err := Advance(document, "first", "do"); err != nil {
		t.Fatal(err)
	}
}

// TestADoctrineDecisionIsNeverTakenByRecommendation: a decision that changes a standing rule holds its rows for the
// lead's answer, though nothing else is ready, and they cannot land; dispatch names it as the lead's to answer now, with
// the command, never as waiting for the owner (doctrine-answer: a session read that and sat 8 hours), and an owner's act
// is not named so; an unanswered ordinary decision goes on as it does.
func TestADoctrineDecisionIsNeverTakenByRecommendation(t *testing.T) {
	t.Parallel()
	document := testcheck.Must(MarkDoctrine(decisionFixture(), "choose"))(t)
	if _, err := MarkDoctrine(document, "unknown"); err == nil {
		t.Fatal("an unknown decision was marked")
	}
	document.Items = document.Items[:1]
	dispatch, err := selectDispatch(document, "")
	if err != nil || dispatch.Item != "" || len(dispatch.Decided) != 0 || !strings.Contains(dispatch.Waiting, "the lead answers it now (go run ./cmd/plan -answer -title <option> choose)") ||
		!slices.Equal(dispatch.Answer, []string{"choose"}) {
		t.Fatalf("with a doctrine decision unanswered, dispatch = %+v, %v; want the row held for the lead's answer, named with its command", dispatch, err)
	}
	if strings.Contains(dispatch.Waiting, "owner") {
		t.Fatalf("dispatch says a doctrine decision waits on the owner: %s", dispatch.Waiting)
	}
	act := decisionFixture()
	act.Items = act.Items[:1]
	act.Decisions[0].OwnersAct = OwnersActPush
	if dispatch, err := selectDispatch(act, ""); err != nil || dispatch.Waiting == "" || len(dispatch.Answer) != 0 {
		t.Fatalf("with an owner's act unanswered, dispatch = %+v, %v; want it waiting, named for no lead's answer", dispatch, err)
	}
	if _, err := Advance(document, "first", "do"); err == nil {
		t.Fatal("a row a doctrine decision holds landed")
	}
	if ordinary := decisionFixture(); ordinary.Decisions[0].Doctrine {
		t.Fatal("the fixture's decision is doctrine")
	} else if _, err := Advance(ordinary, "first", "do"); err != nil {
		t.Fatalf("a row under an unanswered ordinary decision could not land: %v", err)
	}
	answered := testcheck.Must(Answer(document, "choose", "a"))(t)
	if dispatch, err := selectDispatch(answered, ""); err != nil || dispatch.Item != "first" {
		t.Fatalf("answered, dispatch = %+v, %v; want first", dispatch, err)
	}
}

// TestPromptAndNextAgreeOnAnAwaitingRow: a row that goes on by recommendation is dispatched whether it is asked for by name
// or found next, and the note names only the decisions that block it.
func TestPromptAndNextAgreeOnAnAwaitingRow(t *testing.T) {
	t.Parallel()
	document := decisionFixture()
	document.Items = document.Items[:1]
	other := document.Decisions[0]
	other.ID, other.Blocks = "unrelated", []string{"another-row"}
	document.Decisions = append(document.Decisions, other)
	next := testcheck.Must(selectDispatch(document, ""))(t)
	named := testcheck.Must(selectDispatch(document, "first/do"))(t)
	if next.Item != "first" || named.Item != "first" || named.Waiting != "" {
		t.Fatalf("next = %+v, by name = %+v", next, named)
	}
	if len(next.Decided) != 1 || next.Decided[0] != "choose: a" || len(named.Decided) != 1 {
		t.Fatalf("next decided %v, by name %v; want only the decision that blocks the row", next.Decided, named.Decided)
	}
}

// TestADecisionTakesItsDefaultUnlessItIsTheOwners: an unanswered decision goes on at its recommendation, the row it
// blocks dispatched once nothing else is ready, so no choice between options halts the plan; one whose answer is an act
// only the owner takes, a store migration, a deletion, an activation, a publication or a push, is never taken by its
// recommendation: its row waits, said so, and cannot land, while the other rows run, and its answer releases it.
func TestADecisionTakesItsDefaultUnlessItIsTheOwners(t *testing.T) {
	t.Parallel()
	ordinary := decisionFixture()
	ordinary.Items = ordinary.Items[:1]
	if dispatch := testcheck.Must(selectDispatch(ordinary, ""))(t); dispatch.Item != "first" || len(dispatch.Decided) != 1 {
		t.Fatalf("under an unanswered ordinary decision, dispatch = %+v; want its row at the recommendation", dispatch)
	}
	if _, err := MarkOwnersAct(decisionFixture(), "choose", "card-share"); err == nil {
		t.Fatal("an unlisted act was accepted as an owner's act")
	}
	invalid := decisionFixture()
	invalid.Decisions[0].OwnersAct = "card-share"
	if err := Validate(invalid); err == nil {
		t.Fatal("Validate accepted a decision with an unlisted owners_act")
	}
	if _, err := Parse([]byte(`{"campaign":"x","decisions":[{"id":"d","question":"q","options":["a","b"],"recommendation":"a","asked":"2026-11-30","owners_act":true}]}`)); err == nil {
		t.Fatal("Parse accepted bare bool owners_act")
	}
	if _, err := Parse([]byte(`{"campaign":"x","decisions":[{"id":"d","question":"q","options":["a","b"],"recommendation":"a","asked":"2026-11-30","owners_act":"card-share"}]}`)); err == nil {
		t.Fatal("Parse accepted unlisted string owners_act")
	}
	for _, listed := range ValidOwnersActs {
		if _, err := Parse([]byte(`{"campaign":"x","decisions":[{"id":"d","question":"q","options":["a","b"],"recommendation":"a","asked":"2026-11-30","owners_act":"` + string(listed) + `"}]}`)); err != nil {
			t.Fatalf("Parse rejected listed owners_act %q: %v", listed, err)
		}
	}
	for _, boundary := range []OwnersAct{"download", "budget", "scope-change"} {
		marked := testcheck.Must(MarkOwnersAct(decisionFixture(), "choose", boundary))(t)
		if marked.Decisions[0].OwnersAct != boundary {
			t.Fatalf("MarkOwnersAct(%q) stored %q", boundary, marked.Decisions[0].OwnersAct)
		}
	}
	owners := testcheck.Must(MarkOwnersAct(decisionFixture(), "choose", OwnersActPush))(t)
	if _, err := MarkOwnersAct(owners, "unknown", OwnersActPush); err == nil {
		t.Fatal("an unknown decision was marked")
	}
	if dispatch := testcheck.Must(selectDispatch(owners, ""))(t); dispatch.Item != "second" {
		t.Fatalf("with the owner's act unanswered, dispatch = %+v; want the other row to run", dispatch)
	}
	alone := owners
	alone.Items = alone.Items[:1]
	dispatch := testcheck.Must(selectDispatch(alone, ""))(t)
	if dispatch.Item != "" || len(dispatch.Decided) != 0 || !strings.Contains(dispatch.Waiting, "an act only the owner takes") {
		t.Fatalf("with only the owner's act's row open, dispatch = %+v; want it reported as waiting for the owner", dispatch)
	}
	if _, err := Advance(alone, "first", "do"); err == nil {
		t.Fatal("a row the owner's act holds landed")
	}
	answered := testcheck.Must(Answer(alone, "choose", "a"))(t)
	if dispatch := testcheck.Must(selectDispatch(answered, ""))(t); dispatch.Item != "first" {
		t.Fatalf("answered, dispatch = %+v; want first", dispatch)
	}
	// The answer is the owner's to give: an option, words of its own, the mark taken off and the question dropped each
	// change the scope, and an ordinary question's answer changes none.
	unmarked, dropped := alone, alone
	unmarked.Decisions = []Decision{alone.Decisions[0]}
	unmarked.Decisions[0].OwnersAct = ""
	dropped.Decisions = nil
	for name, document := range map[string]Plan{"an option": answered, "its own words": testcheck.Must(AnswerInOwnWords(alone, "choose", "both"))(t), "the mark off": unmarked, "the question gone": dropped} {
		if changes := ScopeChanges(alone, document); len(changes) != 1 || !strings.Contains(changes[0], "the owner's question choose") {
			t.Errorf("%s changes %q of the scope, want the owner's question alone", name, changes)
		}
	}
	if changes := ScopeChanges(ordinary, testcheck.Must(Answer(ordinary, "choose", "b"))(t)); len(changes) != 0 {
		t.Errorf("an ordinary answer changes %q of the scope, want nothing", changes)
	}
}

func TestSaveRefusesDroppedOpenDecision(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "plan.json")
	withOpen := decisionFixture()
	testcheck.NoError(t, Save(path, withOpen))

	dropped := withOpen
	dropped.Decisions = nil
	if err := Save(path, dropped); err == nil || !strings.Contains(err.Error(), "choose") {
		t.Fatalf("Save accepted dropping open decision: err=%v", err)
	}

	answered := testcheck.Must(Answer(withOpen, "choose", "a"))(t)
	testcheck.NoError(t, Save(path, answered))

	cleared := answered
	cleared.Decisions, cleared.Answered = nil, nil
	testcheck.NoError(t, Save(path, cleared))
}
