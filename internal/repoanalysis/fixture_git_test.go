package repoanalysis

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

// fixtureGit runs git in a test's fixture repository at repo, as one author, and gives its output, trimmed; a git that
// fails fails the test.
func fixtureGit(t testing.TB, repo string) func(args ...string) string {
	return func(args ...string) string {
		t.Helper()
		command := exec.Command("git", args...)
		command.Dir = repo
		command.Env = append(os.Environ(), "GIT_AUTHOR_NAME=test", "GIT_AUTHOR_EMAIL=test@example.com", "GIT_COMMITTER_NAME=test", "GIT_COMMITTER_EMAIL=test@example.com")
		out, err := command.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
		return strings.TrimSpace(string(out))
	}
}
