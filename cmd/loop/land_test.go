package main

import (
	"cmp"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"testing"
)

// fakeRowWorld scripts each step's answer and records the order of calls.
type fakeRowWorld struct {
	gate string
	// after is what the gate says failed once its commit was published.
	after     string
	landedErr error
	calls     []string
	// commit is what git confirms as the landing, a fixed hash where it is empty.
	commit string
	// given is called as the commit-attempt turn Attempt took goes.
	given func()
}

// attemptCall and givenCall are the calls a world records as the commit-attempt turn is taken and given back.
const attemptCall, givenCall = "attempt", "given"

func (w *fakeRowWorld) Attempt(string) (func() error, error) {
	w.calls = append(w.calls, attemptCall)
	return func() error {
		w.calls = append(w.calls, givenCall)
		if w.given != nil {
			w.given()
		}
		return nil
	}, nil
}

func (w *fakeRowWorld) Gate(string, string) (string, string, error) {
	w.calls = append(w.calls, phaseGate)
	return w.gate, w.after, nil
}

func (w *fakeRowWorld) Landed(string) (string, error) {
	w.calls = append(w.calls, phaseLanded)
	return cmp.Or(w.commit, "0123456789abcdef0123456789abcdef01234567"), w.landedErr
}

// clearedCall is the call a world records when the row sequence asks it to clear, and what the
// scripted world answers that it cleared.
const clearedCall = "cleared"

func (w *fakeRowWorld) Cleared(string) string {
	w.calls = append(w.calls, clearedCall)
	return clearedCall
}

// TestRowSequenceStateMachine binds the row sequence: the gate runs once, a
// refusal stops the sequence before git is read, and a landing is only
// believed from git. The clearing is asked for once, after git confirms the
// landing and never before: a refused landing and one git does not confirm
// clear nothing, and what the clearing says is the outcome's and changes
// nothing else of it: it is printed with the outcome of a confirmed landing,
// and an outcome with no clearing prints no word of one.
func TestRowSequenceStateMachine(t *testing.T) {
	t.Parallel()
	full := []string{phaseGate, phaseLanded, clearedCall}
	for _, scenario := range []struct {
		name    string
		world   fakeRowWorld
		phase   string
		outcome string
		calls   []string
		failed  bool
	}{
		{name: "gate refusal", world: fakeRowWorld{gate: "land: test: failed tests/packages: p"}, phase: phaseGate, outcome: outcomeRefused, calls: full[:1]},
		{name: "gate success git does not confirm", world: fakeRowWorld{landedErr: errors.New("HEAD is not the landing")}, phase: phaseLanded, outcome: outcomeRefused, calls: full[:2], failed: true},
		{name: "landed", phase: phaseLanded, outcome: outcomeReady, calls: full},
		// A failure after the trunk moved is no refusal: the commit is confirmed and cleared, the failure said beside it (SQA-697).
		{name: "landed with a failure after", world: fakeRowWorld{after: "the plan could not follow"}, phase: phaseLanded, outcome: outcomeReady, calls: full},
	} {
		world := scenario.world
		outcome, err := landRow(&world, "row/do", "message.txt")
		if (err != nil) != scenario.failed || outcome.Phase != scenario.phase || outcome.Outcome != scenario.outcome ||
			!slices.Equal(world.calls, scenario.calls) {
			t.Fatalf("%s: outcome=%+v err=%v calls=%v", scenario.name, outcome, err, world.calls)
		}
		if outcome.After != scenario.world.after || outcome.Detail != "" && scenario.world.after != "" {
			t.Fatalf("%s: the outcome says %q after the landing and %q of a refusal, want the gate's failure after it and no refusal", scenario.name, outcome.After, outcome.Detail)
		}
		if (outcome.Outcome == outcomeReady) != (outcome.Commit != "") {
			t.Fatalf("%s: commit %q does not match a confirmed landing", scenario.name, outcome.Commit)
		}
		printed, err := json.Marshal(outcome)
		if said := outcome.Outcome == outcomeReady; err != nil || said != (outcome.Cleared == clearedCall) || !said && outcome.Cleared != "" || said != strings.Contains(string(printed), `"cleared":"`+clearedCall+`"`) || !said && strings.Contains(string(printed), "cleared") {
			t.Fatalf("%s: the outcome says %q of a clearing and prints as %s (%v), want what the world's clearing said after a confirmed landing, and no word of one otherwise", scenario.name, outcome.Cleared, printed, err)
		}
	}
}
