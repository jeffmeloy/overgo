package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestTheHooksFindOrBuildTheirBinariesOnEverySystem verifies that scripts/guard.sh
// builds bin/guard (bin/guard.exe on Windows) when absent and runs it to enforce
// PreToolUse policy on every operating system.
func TestTheHooksFindOrBuildTheirBinariesOnEverySystem(t *testing.T) {
	t.Parallel()
	bash, err := exec.LookPath("bash")
	if err != nil {
		t.Skipf("UNAVAILABLE: bash not on PATH: %v", err)
	}
	root := testutil.RepoRoot(t)
	sandbox := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(sandbox, "scripts"), 0o755))
	for _, rel := range []string{"scripts/hook_binary.sh", "scripts/guard.sh"} {
		raw := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(rel))))(t)
		testcheck.NoError(t, os.WriteFile(filepath.Join(sandbox, filepath.FromSlash(rel)), raw, 0o755))
	}
	// Minimal stub cmd/guard that denies on stdin containing "git commit" with exit 2.
	testcheck.NoError(t, os.MkdirAll(filepath.Join(sandbox, "cmd", "guard"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(sandbox, "go.mod"), []byte("module sandbox\n\ngo 1.26\n"), 0o644))
	stub := `package main
import ("fmt"; "io"; "os"; "strings")
func main() {
	raw, _ := io.ReadAll(os.Stdin)
	if strings.Contains(string(raw), "git commit") {
		fmt.Fprintln(os.Stderr, "BLOCKED by guard")
		os.Exit(2)
	}
}
`
	testcheck.NoError(t, os.WriteFile(filepath.Join(sandbox, "cmd", "guard", "main.go"), []byte(stub), 0o644))

	var stderr bytes.Buffer
	cmd := exec.Command(bash, filepath.Join(sandbox, "scripts", "guard.sh"))
	cmd.Dir = sandbox
	cmd.Stdin = strings.NewReader(`{"tool_name":"Bash","tool_input":{"command":"git commit -m raw"}}`)
	cmd.Stderr = &stderr
	cmd.Env = append(os.Environ(), "CLAUDE_PROJECT_DIR=")
	err = cmd.Run()
	if err == nil {
		t.Fatalf("guard.sh allowed raw git commit; want exit 2 after building guard binary")
	}
	if !strings.Contains(stderr.String(), "BLOCKED by guard") {
		t.Fatalf("guard.sh stderr = %q; want BLOCKED by guard", stderr.String())
	}
	wantBin := "bin/guard"
	if runtime.GOOS == "windows" {
		wantBin = "bin/guard.exe"
	}
	if _, err := os.Stat(filepath.Join(sandbox, filepath.FromSlash(wantBin))); err != nil {
		t.Fatalf("expected guard.sh to build %s: %v", wantBin, err)
	}
}

// TestAHookWithoutItsBinarySaysSo verifies that when scripts/guard.sh cannot
// find or build bin/guard, it still fails open (exit 0) and prints one clear
// warning line to stderr saying the shell guard is OFF.
func TestAHookWithoutItsBinarySaysSo(t *testing.T) {
	t.Parallel()
	bash, err := exec.LookPath("bash")
	if err != nil {
		t.Skipf("UNAVAILABLE: bash not on PATH: %v", err)
	}
	root := testutil.RepoRoot(t)
	sandbox := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(sandbox, "scripts"), 0o755))
	for _, rel := range []string{"scripts/hook_binary.sh", "scripts/guard.sh"} {
		raw := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(rel))))(t)
		testcheck.NoError(t, os.WriteFile(filepath.Join(sandbox, filepath.FromSlash(rel)), raw, 0o755))
	}

	var stderr bytes.Buffer
	cmd := exec.Command(bash, filepath.Join(sandbox, "scripts", "guard.sh"))
	cmd.Dir = sandbox
	cmd.Stdin = strings.NewReader(`{"tool_name":"Bash","tool_input":{"command":"ls"}}`)
	cmd.Stderr = &stderr
	cmd.Env = append(os.Environ(), "CLAUDE_PROJECT_DIR=", "OVERGO_GO=/nonexistent-go-binary")
	if err := cmd.Run(); err != nil {
		t.Fatalf("guard.sh exited non-zero when unbuildable (%v); want fail-open exit 0; stderr=%q", err, stderr.String())
	}
	if !strings.Contains(stderr.String(), "shell guard is OFF") {
		t.Fatalf("guard.sh stderr = %q; want warning saying shell guard is OFF", stderr.String())
	}
}
