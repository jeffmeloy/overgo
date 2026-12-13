package decided

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAnsweringLandingIsTheFirstToRecordTheAnswer lands a plan that asks two decisions in a repository of its own, then
// a landing whose plan section answers one of them as internal/landing writes it (AnswerRecord, a point of the
// section), then a later landing that quotes the same line. The answer's landing is the first, its question the plan's
// and its answer the line's rest; the later quote, whose plan asked nothing, is passed over. The decision no landing
// answered is an error naming it.
func TestAnsweringLandingIsTheFirstToRecordTheAnswer(t *testing.T) {
	repo := t.TempDir()
	git := func(args ...string) string {
		t.Helper()
		command := exec.Command("git", append([]string{"-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false"}, args...)...)
		command.Dir = repo
		command.Env = append(os.Environ(), "GIT_AUTHOR_NAME=test", "GIT_AUTHOR_EMAIL=test@example.com", "GIT_COMMITTER_NAME=test", "GIT_COMMITTER_EMAIL=test@example.com")
		out, err := command.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
		return strings.TrimSpace(string(out))
	}
	land := func(plan, message string) string {
		t.Helper()
		testcheck.NoError(t, os.MkdirAll(filepath.Join(repo, "docs"), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(repo, planFile), []byte(plan), 0o644))
		git("add", planFile)
		git("commit", "--allow-empty", "-q", "-m", message)
		return git("rev-parse", "HEAD")
	}
	git("init", "-q")
	land(`{"decisions": [{"id": "gemma-loss", "question": "Which loss?"}, {"id": "levels", "question": "Which levels?"}]}`, "plan: ask two decisions")
	answered := "- " + AnswerRecord("gemma-loss", "Which loss?", "0.01 of the control's throughput")
	landing := land(`{"decisions": [{"id": "levels", "question": "Which levels?"}]}`, "a landing\n\nPlan, since the last landing:\n"+answered)
	land(`{"decisions": [{"id": "levels", "question": "Which levels?"}]}`, "a later landing quoting the first\n\n"+answered)

	commit, question, answer, err := AnsweringLanding(t.Context(), repo, "gemma-loss")
	if err != nil || commit != landing || question != "Which loss?" || answer != "0.01 of the control's throughput" {
		t.Fatalf("AnsweringLanding(gemma-loss) = %s, %q, %q, %v, want %s answering \"Which loss?\" with the line's rest", commit, question, answer, err, landing)
	}
	if !strings.HasPrefix(answered, AnsweredLine("gemma-loss", "Which loss?")) {
		t.Fatalf("the plan section's point %q does not open with the line RecordedAnswer reads, %q", answered, AnsweredLine("gemma-loss", "Which loss?"))
	}
	if _, _, _, err := AnsweringLanding(t.Context(), repo, "levels"); err == nil || !strings.Contains(err.Error(), "decision levels") {
		t.Fatalf("AnsweringLanding(levels), a decision no landing answered = %v, want an error naming it", err)
	}
}
