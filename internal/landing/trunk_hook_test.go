package landing

import (
	"context"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// hookedRepository is a repository on master with the trunk's hook on, a commit behind its tip for reset and revert, and a
// branch side to merge from.
func hookedRepository(t *testing.T) (run func(environment []string, arguments ...string) (string, error), repo string) {
	t.Helper()
	repo = t.TempDir()
	run = func(environment []string, arguments ...string) (string, error) {
		command := exec.CommandContext(t.Context(), "git", arguments...)
		command.Dir, command.Env = repo, append(os.Environ(), environment...)
		output, err := command.CombinedOutput()
		return strings.TrimSpace(string(output)), err
	}
	setup := func(arguments ...string) {
		t.Helper()
		if output, err := run(nil, arguments...); err != nil {
			t.Fatalf("git %v: %v: %s", arguments, err, output)
		}
	}
	setup("init", "-q", "-b", "master")
	setup("config", "user.name", "fixture")
	setup("config", "user.email", "fixture@example.invalid")
	write := func(name, content string) { testutil.WriteTextFile(t, repo, name, content) }
	write("code.go", "first\n")
	setup("add", "-A")
	setup("commit", "-q", "-m", "first")
	write("code.go", "second\n")
	setup("commit", "-q", "-a", "-m", "second")
	setup("branch", "side")
	setup("checkout", "-q", "side")
	write("side.go", "side\n")
	setup("add", "-A")
	setup("commit", "-q", "-m", "side")
	setup("checkout", "-q", "master")
	hook := testcheck.Must(os.ReadFile(filepath.Join(testutil.RepoRoot(t), filepath.FromSlash(trunkHookDirectory), trunkHook)))(t)
	write(filepath.Join(trunkHookDirectory, trunkHook), string(hook))
	testcheck.NoError(t, os.Chmod(filepath.Join(repo, filepath.FromSlash(trunkHookDirectory), trunkHook), 0o755))
	setup("update-index", "--refresh")
	setup("config", "core.hooksPath", trunkHookDirectory)
	return run, repo
}

// TestOnlyALandingMovesTheTrunkInGit: every verb that moves the trunk meets the hook, --no-verify among them, for a worker
// on any harness. A marked landing, another branch and a commit of the register alone pass.
func TestOnlyALandingMovesTheTrunkInGit(t *testing.T) {
	t.Parallel()
	for name, arguments := range map[string][]string{
		"commit":     {"commit", "-q", "--allow-empty", "-m", "raw"},
		"no-verify":  {"commit", "-q", "--no-verify", "--allow-empty", "-m", "raw"},
		"merge":      {"merge", "-q", "--no-ff", "--no-edit", "side"},
		"cherrypick": {"cherry-pick", "side"},
		"revert":     {"revert", "--no-edit", "HEAD"},
		"rebase":     {"rebase", "side"},
		"reset":      {"reset", "-q", "--hard", "HEAD~1"},
		"update-ref": {"update-ref", "refs/heads/master", "side"},
		"delete":     {"branch", "-D", "master"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			run, _ := hookedRepository(t)
			before := testcheck.Must(run(nil, "rev-parse", "refs/heads/master"))(t)
			if name == "delete" {
				if output, err := run(nil, "checkout", "-q", "--detach"); err != nil {
					t.Fatalf("%v: %s", err, output)
				}
			}
			if output, err := run(nil, arguments...); err == nil {
				t.Fatalf("git %v moved the trunk: %s", arguments, output)
			}
			if after, err := run(nil, "rev-parse", "refs/heads/master"); err != nil || after != before {
				t.Fatalf("the trunk went from %s to %s, %v", before, after, err)
			}
		})
	}
	run, repo := hookedRepository(t)
	allowed := func(what string, environment []string, arguments ...string) {
		t.Helper()
		if output, err := run(environment, arguments...); err != nil {
			t.Fatalf("%s was refused: %v: %s", what, err, output)
		}
	}
	register := filepath.Join(repo, "docs", "sqa_findings.json")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(register), 0o755))
	testcheck.NoError(t, os.WriteFile(register, []byte("{}\n"), 0o644))
	allowed("staging the register", nil, "add", "docs/sqa_findings.json")
	allowed("a commit of the register", nil, "commit", "-q", "-m", "sqa: a finding")
	// The register's commit credits no co-author, as a landing's does not.
	testcheck.NoError(t, os.WriteFile(register, []byte("{\"findings\": []}\n"), 0o644))
	allowed("staging the register again", nil, "add", "docs/sqa_findings.json")
	if output, err := run(nil, "commit", "-q", "-m", "sqa: another finding\n\nCo-Authored-By: a model <model@example.invalid>"); err == nil {
		t.Fatalf("a commit of the register crediting a co-author moved the trunk: %s", output)
	}
	allowed("a commit of the register crediting none", nil, "commit", "-q", "-m", "sqa: another finding")
	allowed("a new branch", nil, "checkout", "-q", "-b", "elsewhere")
	allowed("a commit on another branch", nil, "commit", "-q", "--allow-empty", "-m", "elsewhere")
	allowed("a marked landing", []string{trunkMoveEnvironment + "=1"}, "update-ref", "refs/heads/master", "side")
}

// TestALandingRefusesATrunkWithoutItsHook: nothing in a checkout turns the hook on, so a landing in a repository that
// carries it says how, and one that carries none is not asked.
func TestALandingRefusesATrunkWithoutItsHook(t *testing.T) {
	t.Parallel()
	run, repo := hookedRepository(t)
	check := func() error {
		l := &landing{Options: Options{Repo: repo, Log: io.Discard}}
		return l.hooked(context.Background())
	}
	if err := check(); err != nil {
		t.Fatalf("with the hook on: %v", err)
	}
	if output, err := run(nil, "config", "--unset", "core.hooksPath"); err != nil {
		t.Fatalf("%v: %s", err, output)
	}
	// The refusal names the checkout's setup, and no git command, which the guard lets no session type.
	if err := check(); err == nil || !strings.Contains(err.Error(), "go run ./cmd/loop -init") || strings.Contains(err.Error(), "git config") {
		t.Fatalf("with the hook off: %v", err)
	}
	// The setup switches the hook on, once.
	if carried, switched, err := HookTrunk(context.Background(), repo); err != nil || !carried || !switched {
		t.Fatalf("switching the hook on: carried %v, switched %v, %v", carried, switched, err)
	}
	if err := check(); err != nil {
		t.Fatalf("with the hook switched on by the setup: %v", err)
	}
	if carried, switched, err := HookTrunk(context.Background(), repo); err != nil || !carried || switched {
		t.Fatalf("switching on a hook that is on: carried %v, switched %v, %v", carried, switched, err)
	}
	testcheck.NoError(t, os.RemoveAll(filepath.Join(repo, filepath.FromSlash(trunkHookDirectory))))
	if err := check(); err != nil {
		t.Fatalf("a repository with no hook: %v", err)
	}
}

// TestAHookPathNamingTheHooksFolderHoldsTheHook: git reads the hook path from the repository's root, so the setting
// holds the trunk's hook whenever it names the hook's folder, absolute, forward-slashed or dotted, and only then; a
// helper's worktree once rewrote it to the absolute path and every landing was refused while the hook ran.
func TestAHookPathNamingTheHooksFolderHoldsTheHook(t *testing.T) {
	t.Parallel()
	run, repo := hookedRepository(t)
	check := func() error {
		l := &landing{Options: Options{Repo: repo, Log: io.Discard}}
		return l.hooked(context.Background())
	}
	// The setting holds the hook when it names the hook's folder, however it is written, and only then.
	for _, setting := range []struct {
		path string
		on   bool
	}{
		{filepath.Join(repo, filepath.FromSlash(trunkHookDirectory)), true},
		{filepath.ToSlash(filepath.Join(repo, filepath.FromSlash(trunkHookDirectory))), true},
		{"./" + trunkHookDirectory + "/", true},
		{filepath.Join(repo, "scripts"), false},
		{t.TempDir(), false},
	} {
		if output, err := run(nil, "config", "core.hooksPath", setting.path); err != nil {
			t.Fatalf("%v: %s", err, output)
		}
		if err := check(); (err == nil) != setting.on {
			t.Fatalf("with the hook path %s: %v; want the hook on %t", setting.path, err, setting.on)
		}
	}
}

// TestAResetThatMovesNothingPasses: git names the trunk to the hook on a reset to where it stands, which is how a landing's
// index follows its commit. The hook refused that, so every landing landed and then reported itself refused.
func TestAResetThatMovesNothingPasses(t *testing.T) {
	t.Parallel()
	run, _ := hookedRepository(t)
	before := testcheck.Must(run(nil, "rev-parse", "refs/heads/master"))(t)
	if output, err := run(nil, "reset", "-q"); err != nil {
		t.Fatalf("a reset that moves nothing was refused: %v: %s", err, output)
	}
	if after, err := run(nil, "rev-parse", "refs/heads/master"); err != nil || after != before {
		t.Fatalf("the trunk went from %s to %s, %v", before, after, err)
	}
}
