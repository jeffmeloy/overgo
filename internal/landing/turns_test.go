package landing

import (
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/processcontrol"
)

// TestAFixtureLandingTakesNoTurnOfTheTrunk verifies that the commit-attempt and test turns are the repository's: two
// repositories' turns differ, every checkout of one (its own and a worktree of it, as the lanes checkout is) takes the
// same, and a folder git names no repository for takes the machine's own test turn; so a landing of a fixture repository
// in a test or a preflight never pauses the trunk's re-test, which waits only for its own repository's attempts (SQA-656).
func TestAFixtureLandingTakesNoTurnOfTheTrunk(t *testing.T) {
	t.Parallel()
	repository := func() string {
		root := t.TempDir()
		for _, arguments := range [][]string{{"init", "-q"}, {"commit", "-q", "--allow-empty", "-m", "fixture"}} {
			command := exec.Command("git", append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, arguments...)...)
			command.Dir = root
			if output, err := command.CombinedOutput(); err != nil {
				t.Fatalf("git %v: %v: %s", arguments, err, output)
			}
		}
		return root
	}
	trunk, fixture := repository(), repository()
	worktree := filepath.Join(t.TempDir(), "lanes")
	if output, err := exec.Command("git", "-C", trunk, "worktree", "add", "-q", "--detach", worktree).CombinedOutput(); err != nil {
		t.Fatalf("git worktree add: %v: %s", err, output)
	}
	attempts := AttemptTurnsOf(trunk)
	if !strings.HasPrefix(attempts, processcontrol.AttemptTurnPrefix) || attempts == processcontrol.AttemptTurnPrefix+":" ||
		AttemptTurnsOf(fixture) == attempts || AttemptTurnsOf(worktree) != attempts {
		t.Fatalf("the attempt turns read %q for the trunk, %q for a fixture and %q for the trunk's worktree; want the trunk's own, the worktree's the same",
			attempts, AttemptTurnsOf(fixture), AttemptTurnsOf(worktree))
	}
	if TestTurnOf(trunk) == TestTurnOf(fixture) || TestTurnOf(worktree) != TestTurnOf(trunk) || TestTurnOf(t.TempDir()) != testTurn() {
		t.Fatalf("the test turns read %q for the trunk, %q for a fixture, %q for its worktree and %q outside any repository",
			TestTurnOf(trunk), TestTurnOf(fixture), TestTurnOf(worktree), TestTurnOf(t.TempDir()))
	}
}
