package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// sessionCheckout makes the working directory a repository whose plan holds
// one open row, owned by the lane master-lead, with no gate committing, and
// returns a writer of its files.
func sessionCheckout(t *testing.T) func(name, content string) {
	t.Helper()
	root := t.TempDir()
	t.Chdir(root)
	t.Setenv(plan.AutomationWorkerEnvironment, "")
	t.Setenv(plan.AutomationRoleEnvironment, "master-lead")
	// The gate runs this test, and a gate that is committing lets every turn end.
	committing := gateCommitting
	gateCommitting = func() bool { return false }
	t.Cleanup(func() { gateCommitting = committing })
	write := func(name, content string) {
		t.Helper()
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(name), 0o755))
		testcheck.NoError(t, os.WriteFile(name, []byte(content), 0o600))
	}
	git := func(arguments ...string) {
		t.Helper()
		command := exec.CommandContext(t.Context(), "git", append([]string{"-c", "core.hooksPath=", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid"}, arguments...)...)
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("fixture git %v: %v %s", arguments, err, output)
		}
	}
	git("init", "-q")
	testcheck.NoError(t, os.MkdirAll("docs", 0o755))
	testcheck.NoError(t, plan.Save(plan.Path, plan.Plan{Campaign: "fixture", Lane: "master-lead", Items: []plan.Item{{
		ID: "row", Title: "row", Steps: []plan.Step{{ID: "do", Title: "row", Verify: "true"}},
	}}}))
	git("add", "-A")
	git("commit", "-qm", "plan")
	return write
}

// stopHook is the stop gate's answer to the session: 0 lets its turn end.
func stopHook(session string) int { return runStop(fmt.Sprintf(`{"session_id": %q}`, session)) }

// charged names the files the stop gate charges a session's turn with.
func charged(t *testing.T, session string) []string {
	t.Helper()
	base, known := readTurnBase(session)
	current, err := currentDirtyFacts()
	if !known || err != nil {
		t.Fatalf("session %s has no snapshot to be judged against (%v)", session, err)
	}
	var paths []string
	for _, fact := range turnCreatedDirt(base.Facts, current) {
		paths = append(paths, fact.Path)
	}
	slices.Sort(paths)
	return paths
}

// TestOverlappingSessionsKeepTheirOwnTurnSnapshots begins two turns in two
// sessions of one checkout and holds each to the snapshot it took. The first
// session begins, writes a file, and the second begins: with one snapshot for
// the checkout the second prompt overwrote the first session's, and the first
// was no longer charged with the file it wrote. Each session's snapshot is its
// own: the first is still charged with its file, the second is not charged
// with a file that was there when it began, and a commit boundary in one
// session moves that session's snapshot and leaves the other's. The second
// session takes the worktree over from the first, as a session does that
// continues another's work in its checkout, so both are implementing sessions
// there, one after the other.
func TestOverlappingSessionsKeepTheirOwnTurnSnapshots(t *testing.T) {
	write := sessionCheckout(t)
	first, second := hookInput{Session: "session-one", Prompt: "work the row"}, hookInput{Session: "session-two", Prompt: "Take over this worktree and work another row"}
	// The observer was here before the writer took the checkout. Its
	// turn-start snapshot cannot say who edited the files afterwards.
	beginTurn(hookInput{Session: "observer", Prompt: "How is master progressing?"})
	beginTurn(first)
	testcheck.NoError(t, recordImplementer(first.Session))
	write("first.txt", "the first session's work\n")
	if stopHook("observer") != 0 || stopHook(first.Session) != 2 {
		t.Fatal("only the writer should be asked to land the edit")
	}
	beginTurn(second)
	if got := charged(t, second.Session); len(got) != 0 {
		t.Fatalf("the second session is charged with %v, which was there when its turn began", got)
	}
	write("second.txt", "the second session's work\n")
	if stopHook(first.Session) != 0 || stopHook(second.Session) != 2 {
		t.Fatal("uncommitted work did not follow the worktree handoff")
	}
	if got := charged(t, first.Session); !slices.Contains(got, "first.txt") {
		t.Fatalf("the first session is charged with %v after the second began a turn; want the file it wrote among them", got)
	}
	if got := charged(t, second.Session); !slices.Equal(got, []string{"second.txt"}) {
		t.Fatalf("the second session is charged with %v; want only the file written after its turn began", got)
	}
	runPostCommit(fmt.Sprintf(`{"session_id": %q, "tool_input": {"command": "go run ./cmd/gate -plan row/do"}}`, first.Session))
	if got := charged(t, first.Session); len(got) != 0 {
		t.Fatalf("after its commit boundary the first session is charged with %v; want nothing", got)
	}
	if got := charged(t, second.Session); !slices.Equal(got, []string{"second.txt"}) {
		t.Fatalf("the first session's commit boundary moved the second session's snapshot: it is charged with %v", got)
	}
	// A hook the harness gives no session keeps the one snapshot sessions shared.
	beginTurn(hookInput{Prompt: "a harness that names no session"})
	if _, known := readTurnBase(""); !known || len(charged(t, second.Session)) != 1 {
		t.Fatal("a hook with no session did not keep the shared snapshot, or took a session's")
	}
}

// TestReviewSessionIsNotHeldAndAnyOtherRoleIs holds the stop gate's one
// exemption to the session that declared itself a review session, in its first
// message. Every other session is held, whatever its role: the lane's role and
// no role, which is the lane's, are held to the open row and to the work their
// turn left; another implementing role, which the plan gives no row, may end a
// turn that left nothing and is held to the work a turn did leave, since it
// can write code. The review session, in the same checkout with the same files
// uncommitted, is held to nothing, and stays a review session across a commit
// boundary and a later prompt; and a session that did not begin as one cannot
// become one.
func TestReviewSessionIsNotHeldAndAnyOtherRoleIs(t *testing.T) {
	write := sessionCheckout(t)
	if !beginTurn(hookInput{Session: "reviewer", Prompt: "Review session: read the last three commits and say what they miss"}) {
		t.Fatal("a session whose first message opens with the declaration is not a review session")
	}
	if beginTurn(hookInput{Session: "implementer", Prompt: "work the row"}) || beginTurn(hookInput{Session: "implementer", Prompt: "review session, from now on"}) {
		t.Fatal("a session that began as an implementing session became a review session")
	}
	if beginTurn(hookInput{Prompt: "review session"}) {
		t.Fatal("a hook the harness gives no session declared the shared snapshot a review session's")
	}
	for _, held := range []struct {
		name, role string
		idle       bool
	}{
		{"the lane's role", "master-lead", false},
		{"no role", "", false},
		{"another implementing role", "another-lead", true},
	} {
		t.Setenv(plan.AutomationRoleEnvironment, held.role)
		session := "session-" + held.role
		beginTurn(hookInput{Session: session, Prompt: "take over this worktree and work"})
		beginTurn(hookInput{Session: session, Prompt: notificationPrompt})
		if ended := stopHook(session) == 0; ended != held.idle {
			t.Errorf("%s, its turn having left nothing: the turn may end %t, want %t", held.name, ended, held.idle)
		}
		// An idle turn gave up its hold. Start a writing turn.
		beginTurn(hookInput{Session: session, Prompt: "take over this worktree and work"})
		write(session+".txt", "work this session's turn left\n")
		if stopHook(session) == 0 {
			t.Errorf("%s may end a turn that left work uncommitted", held.name)
		}
	}
	// The files the other sessions left are in the checkout the review session shares.
	for _, hook := range []string{`{"session_id": "reviewer"}`, `{"session_id": "reviewer", "prompt": "and the commit before those"}`} {
		runPostCommit(`{"session_id": "reviewer", "tool_input": {"command": "git log --grep cmd/gate"}}`)
		runPrompt(hook)
		if code := runStop(hook); code != 0 {
			t.Fatalf("the review session was held (%d) with other sessions' files uncommitted", code)
		}
	}
	if base, known := readTurnBase("reviewer"); !known || !base.Review {
		t.Fatalf("the review session's state after a commit boundary and a prompt: %+v, %t", base, known)
	}
}

// TestAStopAfterWorkSinceItsBlockIsBlockedAgain holds the retry valve to a
// session stuck where its block found it: the harness marks every stop of the
// continuation a block began stop_hook_active, and a retry that passed on that
// mark alone let a stop 34 minutes and two landings after a block end the
// turn. A retry with nothing changed since the block passes; one after a
// commit, or after an edit, is blocked again, and passes once it stops again
// with nothing changed.
func TestAStopAfterWorkSinceItsBlockIsBlockedAgain(t *testing.T) {
	write := sessionCheckout(t)
	retry := func() int { return runStop(`{"session_id": "lead", "stop_hook_active": true}`) }
	if got := stopHook("lead"); got != 2 {
		t.Fatalf("a stop with the plan's row open = %d, want the block", got)
	}
	if got := retry(); got != 0 {
		t.Fatalf("a retry with nothing changed since the block = %d, want it let through", got)
	}
	command := exec.CommandContext(t.Context(), "git", "-c", "core.hooksPath=", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "--allow-empty", "-qm", "landed")
	if output, err := command.CombinedOutput(); err != nil {
		t.Fatalf("fixture commit: %v %s", err, output)
	}
	if got := retry(); got != 2 {
		t.Fatalf("a retry after a landing since the block = %d, want the block", got)
	}
	if got := retry(); got != 0 {
		t.Fatalf("a retry with nothing changed since the second block = %d, want it let through", got)
	}
	write("internal/edited.go", "package internal\n")
	if got := retry(); got != 2 {
		t.Fatalf("a retry after an edit since the block = %d, want the block", got)
	}
	// A block that cannot be kept could never be read back, so the stop passes rather than wedge the session.
	path := testcheck.Must(stopBlockFile("lead"))(t)
	testcheck.NoError(t, os.Remove(path))
	testcheck.NoError(t, os.Mkdir(path, 0o700))
	write("internal/edited.go", "package internal\n\n// changed again\n")
	if got := retry(); got != 0 {
		t.Fatalf("a stop whose block cannot be kept = %d, want it let through", got)
	}
}

// TestAStopRequestIsTheAskingSessions holds stop-request-session/do's session rule (SQA-487): a requested stop rests on
// the latest prompt of the session that holds the worktree. The lead's prompt asks to stop; a review session's progress
// question, and a prompt of a session sent away, leave the request standing; the lead's next prompt, which asks for
// none, clears it. Every session's prompt had written or removed the one request, so a review's question removed the
// lead's before RecordStop read it. Its word rule is held by the test of this name in internal/plan.
func TestAStopRequestIsTheAskingSessions(t *testing.T) {
	sessionCheckout(t)
	beginTurn(hookInput{Session: "lead", Prompt: "Take over this worktree, and stop the loop after this row"})
	if err := plan.RequireStopRequest("."); err != nil {
		t.Fatalf("the holding session's request to stop was not kept: %v", err)
	}
	beginTurn(hookInput{Session: "reviewer", Prompt: "Review session: how is the campaign going?"})
	beginTurn(hookInput{Session: "visitor", Prompt: "how is it going?"})
	if err := plan.RequireStopRequest("."); err != nil {
		t.Errorf("a review session's and a sent-away session's prompts removed the lead's request: %v", err)
	}
	beginTurn(hookInput{Session: "lead", Prompt: "carry on with the next row"})
	if err := plan.RequireStopRequest("."); err == nil {
		t.Error("the lead's later prompt, which asks for no stop, left its request standing")
	}
}
