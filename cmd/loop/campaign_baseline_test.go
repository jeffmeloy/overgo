package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

func TestRefactorCampaignCloseShowsBaselineWithoutRefusing(t *testing.T) {
	// Serial: writeStatus reads docs/plan.json relative to the working directory.
	root := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "internal", "p"), 0o755))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "docs"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "internal", "p", "p.go"), []byte("package p\n\nfunc A() int { return 1 }\n"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "skill.md"), []byte("# Intent\n- rule one\n"), 0o600))

	baseline := testcheck.Must(plan.MeasureCampaignSize(root))(t)
	// Grow the tree above baseline; status must report the delta as pressure and never refuse.
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "internal", "p", "p.go"), []byte("package p\n\nfunc A() int { return 1 }\nfunc B() int { return 2 }\n"), 0o600))
	testcheck.NoError(t, plan.Save(filepath.Join(root, filepath.FromSlash(plan.Path)), plan.Plan{
		Campaign: "refactor",
		Baseline: &baseline,
	}))

	for _, args := range [][]string{{"init", "-q"}, {"add", "-A"}, {"commit", "-q", "-m", "baseline"}} {
		cmd := exec.Command("git", append([]string{"-C", root, "-c", "user.name=test", "-c", "user.email=test@example.com"}, args...)...)
		testcheck.NoError(t, cmd.Run())
	}

	cwd := testcheck.Must(os.Getwd())(t)
	testcheck.NoError(t, os.Chdir(root))
	t.Cleanup(func() { _ = os.Chdir(cwd) })

	var out bytes.Buffer
	testcheck.NoError(t, writeStatus(t.Context(), root, trunkAt(t, root), &out))
	if text := out.String(); !strings.Contains(text, "campaign size: production ") || !strings.Contains(text, "(+") {
		t.Fatalf("writeStatus omitted campaign size pressure line:\n%s", text)
	}
}
