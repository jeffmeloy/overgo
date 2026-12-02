package plan

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestCampaignBaselineRecordsCommitAndRoundTrips verifies SQA-595: CampaignSize
// records the campaign start commit when measured in a git repository and
// round-trips through plan.Save and plan.Load.
func TestCampaignBaselineRecordsCommitAndRoundTrips(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "internal", "sample"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "internal", "sample", "sample.go"), []byte("package sample\n\nfunc F() int { return 1 }\n"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "skill.md"), []byte("# Intent\n- rule one\n"), 0o600))

	runGit := func(args ...string) string {
		t.Helper()
		cmd := exec.CommandContext(t.Context(), "git", args...)
		cmd.Dir = root
		cmd.Env = append(os.Environ(),
			"GIT_AUTHOR_NAME=test",
			"GIT_AUTHOR_EMAIL=test@example.com",
			"GIT_COMMITTER_NAME=test",
			"GIT_COMMITTER_EMAIL=test@example.com",
		)
		out := testcheck.Must(cmd.CombinedOutput())(t)
		return strings.TrimSpace(string(out))
	}
	runGit("init", "-q")
	runGit("add", "-A")
	runGit("commit", "-q", "-m", "start")
	wantCommit := runGit("rev-parse", "--short", "HEAD")

	size := testcheck.Must(MeasureCampaignSize(root))(t)
	if size.Commit != wantCommit {
		t.Fatalf("MeasureCampaignSize.Commit = %q, want %q", size.Commit, wantCommit)
	}

	path := filepath.Join(root, "plan.json")
	doc := Plan{Campaign: "fixture", Baseline: &size}
	testcheck.NoError(t, Save(path, doc))
	loaded := testcheck.Must(Load(path))(t)
	if loaded.Baseline == nil || *loaded.Baseline != size {
		t.Fatalf("saved/loaded baseline = %+v, want %+v", loaded.Baseline, size)
	}
}
