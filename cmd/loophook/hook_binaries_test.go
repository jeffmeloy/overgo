package main

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

var hookScripts = []string{
	"scripts/hook_binary.sh",
	"scripts/guard.sh",
	"scripts/overgo_doctrine.sh",
	"scripts/overgo_next_task.sh",
	"scripts/overgo_post_commit_dispatch.sh",
	"scripts/overgo_session_end.sh",
	"scripts/overgo_stop_gate.sh",
}

// TestTheHooksFindOrBuildTheirBinariesOnEverySystem verifies that no hook
// script hardcodes Windows .exe binary names, that staleBuildNotice names the
// platform-appropriate binary path, and that a hook script builds bin/loophook
// (or bin/loophook.exe on Windows) when absent.
func TestTheHooksFindOrBuildTheirBinariesOnEverySystem(t *testing.T) {
	t.Parallel()
	root := testutil.RepoRoot(t)

	for _, rel := range hookScripts {
		body := string(testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(rel))))(t))
		for _, forbidden := range []string{"bin/guard.exe", "bin/loophook.exe"} {
			if strings.Contains(body, forbidden) {
				t.Errorf("%s still hardcodes %q; hook scripts must resolve the platform binary name via scripts/hook_binary.sh", rel, forbidden)
			}
		}
	}

	wantPath := "bin/loophook"
	if runtime.GOOS == "windows" {
		wantPath = "bin/loophook.exe"
	}
	notice := staleBuildNotice("0123456789abcdef", true, errors.New("boom"))
	if !strings.Contains(notice, "go build -o "+wantPath+" ./cmd/loophook") {
		t.Fatalf("staleBuildNotice = %q; want %q", notice, wantPath)
	}

	bash, err := exec.LookPath("bash")
	if err != nil {
		t.Skipf("UNAVAILABLE: bash not on PATH: %v", err)
	}
	// Run scripts/overgo_session_end.sh in a temporary checkout linked to this
	// module so it builds bin/loophook (or .exe) on demand and runs it.
	sandbox := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(sandbox, "scripts"), 0o755))
	for _, rel := range []string{"scripts/hook_binary.sh", "scripts/overgo_session_end.sh"} {
		raw := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(rel))))(t)
		testcheck.NoError(t, os.WriteFile(filepath.Join(sandbox, filepath.FromSlash(rel)), raw, 0o755))
	}
	// Write a tiny stub cmd/loophook in the sandbox so building takes <1s without copying the whole repo.
	testcheck.NoError(t, os.MkdirAll(filepath.Join(sandbox, "cmd", "loophook"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(sandbox, "go.mod"), []byte("module sandbox\n\ngo 1.26\n"), 0o644))
	testcheck.NoError(t, os.WriteFile(filepath.Join(sandbox, "cmd", "loophook", "main.go"), []byte("package main\nimport \"fmt\"\nfunc main() { fmt.Println(\"built-ok\") }\n"), 0o644))

	cmd := exec.Command(bash, filepath.Join(sandbox, "scripts", "overgo_session_end.sh"))
	cmd.Dir = sandbox
	cmd.Env = append(os.Environ(), "CLAUDE_PROJECT_DIR=")
	out := testcheck.Must(cmd.CombinedOutput())(t)
	if !strings.Contains(string(out), "built-ok") {
		t.Fatalf("overgo_session_end.sh output = %q; want built-ok", out)
	}
	builtBin := filepath.Join(sandbox, filepath.FromSlash(wantPath))
	if _, err := os.Stat(builtBin); err != nil {
		t.Fatalf("expected hook script to build %s: %v", builtBin, err)
	}
}

// TestAHookWithoutItsBinarySaysSo verifies that when the hook binary is absent
// and cannot be built, the hook scripts fail open (exit 0) AND print a visible
// warning to stderr instead of staying silent.
func TestAHookWithoutItsBinarySaysSo(t *testing.T) {
	t.Parallel()
	bash, err := exec.LookPath("bash")
	if err != nil {
		t.Skipf("UNAVAILABLE: bash not on PATH: %v", err)
	}
	root := testutil.RepoRoot(t)
	sandbox := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(sandbox, "scripts"), 0o755))
	for _, rel := range hookScripts {
		raw := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(rel))))(t)
		testcheck.NoError(t, os.WriteFile(filepath.Join(sandbox, filepath.FromSlash(rel)), raw, 0o755))
	}

	for _, script := range []string{
		"scripts/overgo_next_task.sh",
		"scripts/overgo_post_commit_dispatch.sh",
		"scripts/overgo_session_end.sh",
		"scripts/overgo_stop_gate.sh",
		"scripts/overgo_doctrine.sh",
	} {
		var stdout, stderr bytes.Buffer
		cmd := exec.Command(bash, filepath.Join(sandbox, filepath.FromSlash(script)))
		cmd.Dir = sandbox
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		cmd.Env = append(os.Environ(), "CLAUDE_PROJECT_DIR=", "OVERGO_GO=/nonexistent-go-binary")
		if err := cmd.Run(); err != nil {
			t.Errorf("%s exited non-zero when binary could not build (%v); want fail-open exit 0; stderr=%q", script, err, stderr.String())
		}
		if !strings.Contains(stderr.String(), "OFF") {
			t.Errorf("%s stayed silent when binary was unavailable; stderr=%q, want warning naming OFF", script, stderr.String())
		}
	}
}
