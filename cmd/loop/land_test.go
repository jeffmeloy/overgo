package main

import (
	"cmp"
	"encoding/json"
	"errors"
	"io"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// sessionEnvironment names the settings a calling session is known by: its lane role, its worker and its execution mode.
var sessionEnvironment = []string{plan.AutomationRoleEnvironment, plan.AutomationWorkerEnvironment, plan.AutomationModeEnvironment}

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
	root, commit := closingFixture(t, "")
	head := commit("kept")
	full := []string{attemptCall, phaseGate, phaseLanded, givenCall, clearedCall}
	for _, scenario := range []struct {
		name    string
		world   fakeRowWorld
		phase   string
		outcome string
		calls   []string
		failed  bool
	}{
		{name: "gate refusal", world: fakeRowWorld{gate: "land: test: failed tests/packages: p"}, phase: phaseGate, outcome: outcomeRefused, calls: []string{attemptCall, phaseGate, givenCall}},
		{name: "gate success git does not confirm", world: fakeRowWorld{landedErr: errors.New("HEAD is not the landing")}, phase: phaseLanded, outcome: outcomeRefused, calls: full[:4], failed: true},
		{name: "landed", phase: phaseLanded, outcome: outcomeReady, calls: full},
		// A failure after the trunk moved is no refusal: the commit is confirmed and cleared, the failure said beside it (SQA-697).
		{name: "landed with a failure after", world: fakeRowWorld{after: "the plan could not follow"}, phase: phaseLanded, outcome: outcomeReady, calls: full},
	} {
		world := scenario.world
		world.commit = head
		outcome, err := landNamingDue(trunkAt(t, root), &world, "row/do", "message.txt")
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

// TestDispatchRecoversAndLandsFromACleanRef follows the same dispatched
// ref across a failed preflight, its repair and Git confirmation. Only a
// confirmed landing advances the plan. No checkout of the branch is needed.
func TestDispatchRecoversAndLandsFromACleanRef(t *testing.T) {
	// The fixture's dispatch is no session's: the calling session's lane role, worker and mode are not its own (SQA-923).
	for _, name := range sessionEnvironment {
		t.Setenv(name, "")
	}
	root, seed := closingFixture(t, "")
	seed("first", "second")
	t.Chdir(root)
	document := testcheck.Must(plan.Load(plan.Path))(t)
	document.Items[0].Steps[0].RequiresWin = true
	testcheck.NoError(t, plan.Save(plan.Path, document))
	testcheck.WriteTextFile(t, root, ".gitignore", "overgodb-store*\n")
	testcheck.NoError(t, overgodbtest.Create(t, filepath.Join(root, "overgodb-store")).Close())
	gitFixture(t, root, "config", "user.name", "fixture")
	gitFixture(t, root, "config", "user.email", "fixture@example.com")
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "first/p.go", "package first\n")
	gitFixture(t, root, "add", "-A")
	gitFixture(t, root, "commit", "-q", "-m", "fixture")
	before := gitFixture(t, root, "rev-parse", "HEAD")
	clone := filepath.Join(t.TempDir(), "clean clone")
	gitFixture(t, root, "clone", "-q", "--local", root, clone)
	gitFixture(t, clone, "switch", "-q", "-c", "change")
	source := clone + ":change"
	ctx := t.Context()
	request := plan.DispatchRequest{Mode: plan.ExecutionInteractive}
	next := func() plan.Dispatch {
		t.Helper()
		return testcheck.Must(plan.ResolveDispatch(ctx, root, request, landing.FailingTests))(t)
	}
	first := next()
	ref := first.Item + "/" + first.Step
	if ref != "first/do" || first.Waiting != "" {
		t.Fatalf("dispatched %+v", first)
	}
	options := landing.Options{
		Repo: root, Ref: ref, From: source, Log: io.Discard, Dispatch: &request, Preflight: true,
		Message: []byte("Exercise the fixture\n\nCause: exercise dispatch.\nPredicted effect: first-output holds.\nTrial-Result: first/do negative\n"),
	}
	commit := func(body string) {
		t.Helper()
		testcheck.WriteTextFile(t, clone, "first/p_test.go", "package first\n\nimport \"testing\"\n\nfunc TestFirst(t *testing.T) { "+body+" }\n")
		gitFixture(t, clone, "add", "-A")
		gitFixture(t, clone, "commit", "-q", "-m", "check candidate")
	}
	commit(`t.Fatal("candidate refused")`)
	if _, err := landing.Run(ctx, options); err == nil || !strings.Contains(err.Error(), "candidate refused") {
		t.Fatalf("expected the candidate's assertion, got %v", err)
	}
	if next().Item != "first" || gitFixture(t, root, "rev-parse", "HEAD") != before {
		t.Fatal("failed preflight advanced the row")
	}
	commit(`t.Log("repaired")`)
	if landed := testcheck.Must(landing.Run(ctx, options))(t); landed != "" || gitFixture(t, root, "rev-parse", "HEAD") != before {
		t.Fatal("passing preflight published a change")
	}
	options.Preflight = false
	world := execRowWorld{ctx: ctx, reported: testcheck.Must(landing.Run(ctx, options))(t)}
	if got := testcheck.Must(world.Landed(options.Ref))(t); got != world.reported || next().Item != "second" {
		t.Fatalf("trial commit %s, reported %s, next row %s", got, world.reported, next().Item)
	}
	// Only a newly filed candidate can return to the queue after a loss.
	document.Items[0].Steps[0].Title = "qualify a revised implementation"
	testcheck.NoError(t, plan.Save(plan.Path, document))
	newPlan := testcheck.Must(landing.Run(ctx, landing.Options{Repo: root, Ref: landing.PlanOnlyRef, Log: io.Discard, Dispatch: &request, HoldScope: true}))(t)
	if next().Item != "first" {
		t.Fatal("revised candidate was not dispatched")
	}
	gitFixture(t, clone, "fetch", "origin")
	gitFixture(t, clone, "switch", "-q", "-c", "winner", newPlan)
	options.From = clone + ":winner"
	commit(`t.Log("qualified")`)
	options.Message = []byte(strings.Replace(string(options.Message), "first/do negative", "first/do positive", 1))
	world.reported = testcheck.Must(landing.Run(ctx, options))(t)
	if got := testcheck.Must(world.Landed(options.Ref))(t); got != world.reported || next().Item != "second" {
		t.Fatalf("Git confirms %s, reported %s, next row %s", got, world.reported, next().Item)
	}
	trunk := trunkAt(t, root)
	testcheck.NoError(t, writeStatus(ctx, root, trunk, io.Discard))
	var status workStatus
	testcheck.NoError(t, jsonfile.Decode(processlock.Status.Path(trunk), &status))
	var attempts, judged, losses, wins int
	for _, items := range status.Day.Trials {
		if first := items["first"]; first != nil {
			attempts += first.Attempts
			judged += first.Judged
			losses += first.Negative
			wins += first.Positive
		}
	}
	if attempts != 2 || judged != 2 || losses != 1 || wins != 1 {
		t.Fatalf("status counted preflights or lost a published result: %+v", status.Day.Trials)
	}
}
