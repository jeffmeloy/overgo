package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/guard"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestSecondImplementingSessionIsSentToAWorktreeOfItsOwn begins implementing
// sessions in one worktree and holds the worktree to the first. A landing
// takes the files its steps list, the whole tree where a step lists none, so
// the second session's files would join the first one's commit where their
// lists meet: the second is told who holds the worktree, lands
// nothing there, edits no file the repository tracks, and is held to no row
// and to no file, the first one's among them; the first is unchanged by it. A
// review session takes no worktree and sends no one away. In a worktree of
// its own the second session is admitted: it holds that one, edits there and
// is held to its row. The first worktree stays the first session's through a
// turn a valve lets end, and is given back when a turn of its ends with the
// plan complete and nothing uncommitted: the session that begins next holds
// it, and the first, coming back, is the one sent away. A session whose
// message opens with the takeover declaration takes a worktree from its
// holder. What a session sent away is told is how one in a worktree of its
// own commits: by the same command, through the repository's one queue, onto
// the trunk.
func TestSecondImplementingSessionIsSentToAWorktreeOfItsOwn(t *testing.T) {
	for told, said := range map[string]string{"a session sent away": heldNotice("one")} {
		// Line breaks read as spaces, so a phrase is found across them.
		said = strings.Join(strings.Fields(said), " ")
		for _, want := range []string{"worktree of its own", "on the trunk"} {
			if !strings.Contains(said, want) {
				t.Errorf("%s is not told %q", told, want)
			}
		}
	}
	if !strings.Contains(strings.Join(strings.Fields(heldNotice("one")), " "), "data roots") {
		t.Error("a session sent away is not told where its data roots come from")
	}
	write := sessionCheckout(t)
	first := testcheck.Must(os.Getwd())(t)
	// The sessions that implement here have landed here; one that has not takes no hold
	// (TestOnlyAnImplementingSessionTakesTheHold).
	recordImplementer("one")
	recordImplementer("three")
	git := func(arguments ...string) {
		t.Helper()
		command := exec.CommandContext(t.Context(), "git", append([]string{"-c", "core.hooksPath=", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid"}, arguments...)...)
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("fixture git %v: %v %s", arguments, err, output)
		}
	}
	// refused says why the guard refuses a session's call in the worktree the
	// test stands in, or nothing when it allows it.
	refused := func(session, tool, command, path string) string {
		t.Helper()
		root := testcheck.Must(os.Getwd())(t)
		call := guard.ToolCall{ToolName: tool, Session: session}
		call.ToolInput.Command, call.ToolInput.Path = command, path
		if path != "" && !filepath.IsAbs(path) {
			call.ToolInput.Path = filepath.Join(root, path)
		}
		message, _ := guard.Verdict(call, root)
		return message
	}
	holder := func(session string) string {
		t.Helper()
		base, known := readTurnBase(session)
		if !known {
			t.Fatalf("session %s has no state", session)
		}
		return base.Holder
	}
	const landing = "go run ./cmd/loop -land row/do -message-file - < message.txt"
	source := filepath.Join("internal", "p", "p.go")

	if !beginTurn(hookInput{Session: "reviewer", Prompt: "Review session: read the last commit"}) {
		t.Fatal("the review session is not one")
	}
	beginTurn(hookInput{Session: "one", Prompt: notificationPrompt})
	if holder("one") != "" || stopHook("one") == 0 || refused("one", "Edit", "", source) != "" || refused("one", "Bash", landing, "") != "" {
		t.Fatalf("the first implementing session, after a review session, is sent away by %q, or is not held to its row, or is refused its work", holder("one"))
	}

	beginTurn(hookInput{Session: "two", Prompt: "work the row as well"})
	if holder("two") != "one" {
		t.Fatalf("a second implementing session in the worktree is told %q holds it; want the first session", holder("two"))
	}
	write("one.txt", "the first session's work\n")
	if refused("two", "Edit", "", source) == "" || refused("two", "Write", "", filepath.Join("docs", "notes.json")) == "" || refused("two", "Bash", landing, "") == "" {
		t.Error("the second session may edit a file the repository tracks, or land, in the first one's worktree")
	}
	if message := refused("two", "Write", "", filepath.Join(t.TempDir(), "notes.md")); message != "" {
		t.Errorf("the second session is refused a file outside the checkout: %s", message)
	}
	if stopHook("two") != 0 || stopHook("one") == 0 {
		t.Error("the second session is held in the first one's worktree, or the first is no longer held to its row and its file")
	}
	if beginTurn(hookInput{Session: "two", Prompt: "and now?"}); holder("two") != "one" || refused("one", "Edit", "", source) != "" {
		t.Error("asked again, the second session is no longer sent away, or the first is refused its work")
	}

	second := filepath.Join(t.TempDir(), "second")
	git("worktree", "add", "-q", "-b", "second", second, "HEAD")
	t.Chdir(second)
	beginTurn(hookInput{Session: "two", Prompt: notificationPrompt})
	if holder("two") != "" || refused("two", "Edit", "", source) != "" || refused("two", "Bash", landing, "") != "" || stopHook("two") == 0 {
		t.Fatalf("in a worktree of its own the second session is sent away by %q, or refused its work, or not held to its row", holder("two"))
	}

	t.Chdir(first)
	// A turn a valve lets end keeps the worktree.
	gateCommitting = func() bool { return true }
	if stopHook("one") != 0 {
		t.Fatal("a committing gate did not let the turn end")
	}
	gateCommitting = func() bool { return false }
	if beginTurn(hookInput{Session: "three", Prompt: "work the row"}); holder("three") != "one" {
		t.Fatalf("after a turn of the first session that a valve let end, the next session is told %q holds the worktree; want the first", holder("three"))
	}
	// A turn that ends with the plan complete and nothing uncommitted gives it back.
	testcheck.NoError(t, plan.Save(plan.Path, plan.Plan{Campaign: "fixture", Lane: "master-lead"}))
	if stopHook("one") != 0 {
		t.Fatal("the plan complete did not let the turn end")
	}
	if beginTurn(hookInput{Session: "three", Prompt: "work"}); holder("three") != "one" {
		t.Fatal("the first session gave the worktree back with its work uncommitted")
	}
	git("add", "-A")
	git("commit", "-qm", "the row")
	if stopHook("one") != 0 {
		t.Fatal("the plan complete and the work committed did not let the turn end")
	}
	beginTurn(hookInput{Session: "three", Prompt: "work"})
	beginTurn(hookInput{Session: "one", Prompt: "back again"})
	if holder("three") != "" || holder("one") != "three" {
		t.Fatalf("after the first session's turn ended with nothing left to do, the next session is told %q holds the worktree and the first, coming back, %q; want the next to hold it", holder("three"), holder("one"))
	}

	beginTurn(hookInput{Session: "four", Prompt: "Take over this worktree: the session that held it is gone"})
	beginTurn(hookInput{Session: "three", Prompt: "still here"})
	if holder("four") != "" || holder("three") != "four" {
		t.Fatalf("a session that declared a takeover is told %q holds the worktree, and the one it took it from %q", holder("four"), holder("three"))
	}
	if beginTurn(hookInput{Prompt: "a harness that names no session"}); holder("") != "" {
		t.Error("a session the harness does not name was sent away, which no later message of its could undo")
	}
}

// TestOnlyAnImplementingSessionTakesTheHold holds the worktree's hold to the
// sessions that implement here: a session that has never landed here and does
// not declare a takeover takes no free hold, as a review session that had not
// said so did twice on 2026-10-30 while the lead was between turns; a session's
// landing records it as implementing and takes the hold when it is free; one
// that has landed takes the free hold as its turn begins; and one that
// declares a takeover takes it.
func TestOnlyAnImplementingSessionTakesTheHold(t *testing.T) {
	sessionCheckout(t)
	holder := func(session string) string {
		t.Helper()
		base, known := readTurnBase(session)
		if !known {
			t.Fatalf("session %s has no state", session)
		}
		return base.Holder
	}
	held := func() string {
		data, _ := os.ReadFile(filepath.Join(processlock.StateDirectory, processlock.WorktreeHolder.Name()))
		session, _, _ := guard.ReadHold(data)
		return session
	}
	beginTurn(hookInput{Session: "reviewer", Prompt: "look over the stop valve's change"})
	if held() != "" || holder("reviewer") != "" {
		t.Fatalf("a session that never landed took the free hold (%q)", held())
	}
	beginTurn(hookInput{Session: "lead", Prompt: "continue"})
	if held() != "" {
		t.Fatal("a session that has not yet landed here took the hold")
	}
	runPostCommit(`{"session_id": "lead", "tool_input": {"command": "go run ./cmd/loop -land row/do -message-file message.txt"}}`)
	if !implementer("lead") || held() != "lead" {
		t.Fatalf("a session's landing did not record it implementing (%t) or take the free hold (%q)", implementer("lead"), held())
	}
	if beginTurn(hookInput{Session: "reviewer", Prompt: "and the run record"}); holder("reviewer") != "lead" {
		t.Fatalf("a session that never landed is told %q holds the worktree, want the lead", holder("reviewer"))
	}
	releaseWorktree("lead")
	beginTurn(hookInput{Session: "reviewer", Prompt: "again"})
	beginTurn(hookInput{Session: "lead", Prompt: "next row"})
	if held() != "lead" || holder("lead") != "" {
		t.Fatalf("the lead, which has landed here, did not take the free hold as its turn began (%q)", held())
	}
	runPostCommit(`{"session_id": "reviewer", "tool_input": {"command": "go test ./cmd/loophook"}}`)
	if implementer("reviewer") {
		t.Fatal("a command that lands nothing recorded its session implementing")
	}
	beginTurn(hookInput{Session: "reviewer", Prompt: "Take over this worktree: the lead is gone"})
	if held() != "reviewer" {
		t.Fatal("a session that declared a takeover did not take the hold")
	}
}
