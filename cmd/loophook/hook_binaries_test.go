package main

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAControlThatCannotRunBlocks checks the real adapters without installed tools.
// No adapter may start the compiler. Passive notices still show the repair.
func TestAControlThatCannotRunBlocks(t *testing.T) {
	t.Parallel()
	root, repo := testcheck.RepoRoot(t), t.TempDir()
	script := func(name string) string {
		path := filepath.Join("scripts", name+".sh")
		raw := testcheck.Must(os.ReadFile(filepath.Join(root, path)))(t)
		testcheck.WriteTextFile(t, repo, path, string(raw), 0o755)
		return filepath.Join(repo, path)
	}
	script("hook_binary")
	testcheck.WriteTextFile(t, repo, "go", "#!/usr/bin/env bash\necho started >> compiler\nexit 1\n", 0o755)
	for _, name := range []string{"guard", "overgo_stop_gate", "overgo_next_task", "overgo_doctrine", "overgo_post_commit_dispatch", "overgo_session_end"} {
		cmd := exec.CommandContext(t.Context(), "bash", script(name))
		cmd.Dir = repo
		cmd.Env = append(os.Environ(), "CLAUDE_PROJECT_DIR="+repo, "OVERGO_GO="+filepath.Join(repo, "go"), "PATH="+repo+string(os.PathListSeparator)+os.Getenv("PATH"))
		cmd.Stdin = strings.NewReader(`{"tool_name":"Bash","tool_input":{"command":"git commit -m raw"}}`)
		out, err := cmd.CombinedOutput()
		block := name == "guard" || name == "overgo_stop_gate" || name == "overgo_next_task"
		var exit *exec.ExitError
		if (block && (!errors.As(err, &exit) || exit.ExitCode() != 2)) || (!block && err != nil) || !strings.Contains(string(out), "go run ./cmd/loop -prepare-hooks") {
			t.Errorf("%s: %v %s", name, err, out)
		}
	}
	if _, err := os.Stat(filepath.Join(repo, "compiler")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("hook started a compiler: %v", err)
	}
}
