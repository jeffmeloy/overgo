package main

import (
	"bufio"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/atomicfile"
	"overgo/internal/gosource"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

func hookCommit(t *testing.T, repo string, args ...string) {
	t.Helper()
	cmd := exec.CommandContext(t.Context(), "git", append([]string{"-c", "core.hooksPath=", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid"}, args...)...)
	cmd.Dir = repo
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("git %v: %v %s", args, err, out)
	}
}

func hookFixture(t *testing.T) (string, func() *exec.Cmd) {
	t.Helper()
	repo := t.TempDir()
	testcheck.WriteTextFile(t, repo, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, repo, ".gitignore", "bin/\n.overgo-runtime/\n")
	testcheck.WriteTextFile(t, repo, "value/value.go", "package value\nconst Text = \"first\"\n")
	for _, cmd := range []string{"guard", "loophook", "loop"} {
		testcheck.WriteTextFile(t, repo, "cmd/"+cmd+"/main.go", `package main
import ("os"; "fixture/value"; "fmt")
func main(){
	fmt.Println(value.Text, os.Args[1:])
	if _, err := os.Stat("fail"); err == nil { os.Exit(1) }
}
`)
	}
	for _, name := range []string{"scripts/hook_binary.sh", "scripts/guard.sh", "scripts/overgo_next_task.sh"} {
		raw := testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), name)))(t)
		testcheck.WriteTextFile(t, repo, name, string(raw), 0o755)
	}
	hookCommit(t, repo, "init", "-q")
	hookCommit(t, repo, "add", ".")
	hookCommit(t, repo, "commit", "-qm", "initial")
	var binaries gosource.Binaries
	t.Cleanup(func() { testcheck.NoError(t, binaries.Remove()) })
	binary := testcheck.Must(binaries.Binary(t.Context(), testcheck.RepoRoot(t), nil, "./cmd/loop"))(t)
	return repo, func() *exec.Cmd {
		cmd := exec.CommandContext(t.Context(), binary, "-prepare-hooks")
		cmd.Dir = repo
		return cmd
	}
}

func hookAnswer(t *testing.T, repo, want string, args ...string) {
	t.Helper()
	cmd := exec.CommandContext(t.Context(), "bash", args...)
	cmd.Dir = repo
	cmd.Env = append(os.Environ(), "CLAUDE_PROJECT_DIR="+repo, "OVERGO_GO=/missing-compiler")
	cmd.Stdin = strings.NewReader(`{"tool_name":"Bash","tool_input":{"command":"git commit -m raw"}}`)
	out, err := cmd.CombinedOutput()
	if want == "" {
		var exit *exec.ExitError
		if !errors.As(err, &exit) || exit.ExitCode() != 2 || !strings.Contains(string(out), "repair") {
			t.Fatalf("expected blocked %v with repair, got %v %s", args, err, out)
		}
	} else if err != nil || strings.TrimSpace(string(out)) != want {
		t.Fatalf("%v: got %v %s, want %q", args, err, out, want)
	}
}

// TestAHookBuildsOncePerCommit exercises concurrent setup, reuse, changed
// dependencies, broken builds and a corrupted binary through the real adapters.
func TestAHookBuildsOncePerCommit(t *testing.T) {
	t.Parallel()
	repo, command := hookFixture(t)
	prepare := func() error {
		cmd := command()
		cmd.Stderr = os.Stderr
		return cmd.Run()
	}
	active := func() string {
		return strings.Fields(string(testcheck.Must(os.ReadFile(filepath.Join(repo, "bin", "hooks.ready")))(t)))[2]
	}
	var group sync.WaitGroup
	for range 2 {
		group.Go(func() {
			if err := prepare(); err != nil {
				t.Error(err)
			}
		})
	}
	group.Wait()
	first := active()
	if _, err := os.Stat(filepath.Join(repo, "bin", "hooks-b")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("concurrent setup used the second slot: %v", err)
	}
	hookAnswer(t, repo, "first [prompt]", "scripts/overgo_next_task.sh")
	t.Run("linked checkout", func(t *testing.T) {
		linked := filepath.Join(t.TempDir(), "linked checkout")
		hookCommit(t, repo, "worktree", "add", "-q", "--detach", linked)
		hookCommit(t, linked, "commit", "--allow-empty", "-qm", "local work")
		hookAnswer(t, linked, "first []", "scripts/guard.sh")
		hookAnswer(t, linked, "first [prompt]", "scripts/overgo_next_task.sh")
		hookAnswer(t, linked, "first [-status]", "scripts/hook_binary.sh", "status")
		// Only the caller's working directory has the failure marker.
		testcheck.WriteTextFile(t, linked, "fail", "exit 1")
		cmd := exec.CommandContext(t.Context(), "bash", "scripts/hook_binary.sh", "status")
		cmd.Dir = linked
		out, err := cmd.CombinedOutput()
		var exit *exec.ExitError
		if !errors.As(err, &exit) || exit.ExitCode() != 1 || strings.TrimSpace(string(out)) != "first [-status]" {
			t.Fatalf("verified failure = %v %s", err, out)
		}
	})
	testcheck.WriteTextFile(t, repo, "note", "unrelated")
	hookCommit(t, repo, "add", "note")
	hookCommit(t, repo, "commit", "-qm", "unrelated")
	hookAnswer(t, repo, "", "scripts/guard.sh")
	testcheck.NoError(t, prepare())
	if active() != first {
		t.Error("rebuilt after a commit that changed no build input")
	}
	change := func(body string) {
		testcheck.WriteTextFile(t, repo, "value/value.go", "package value\n"+body+"\n")
		hookCommit(t, repo, "commit", "-qam", "change dependency")
	}
	change("invalid")
	if err := prepare(); err == nil || active() != first {
		t.Fatalf("a broken update displaced the installed tools: %v", err)
	}
	hookAnswer(t, repo, "", "scripts/guard.sh")
	change("const Text = \"second\"")
	testcheck.NoError(t, prepare())
	if active() == first {
		t.Fatal("missed changed dependency")
	}
	hookAnswer(t, repo, "second []", "scripts/guard.sh")
	// The last invocation can still have the executable mapped.
	guard := filepath.Join(repo, "bin", active(), artifact.ExecutableName("guard"))
	testcheck.NoError(t, atomicfile.Write(guard, []byte("#!/usr/bin/env bash\nexit 0\n"), 0o755))
	hookAnswer(t, repo, "", "scripts/guard.sh")
	testcheck.NoError(t, prepare())
	hookAnswer(t, repo, "second []", "scripts/guard.sh")
}

// TestStatusAndRecoveryNeverBuildDuringMeasurement queues repair behind a
// private timing and reads status using the already installed binary.
func TestStatusAndRecoveryNeverBuildDuringMeasurement(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("hook-repair"))
	t.Setenv(quietmachine.HeldEnvironment, "")
	repo, command := hookFixture(t)
	testcheck.NoError(t, command().Run())
	release, _, err := quietmachine.Await(t.Context(), quietmachine.Current(), true, func() {})
	testcheck.NoError(t, err)
	drop := sync.OnceValue(release)
	defer func() { testcheck.NoError(t, drop()) }()
	hookAnswer(t, repo, "first [-status]", "scripts/hook_binary.sh", "status")
	hookAnswer(t, repo, "first [prompt]", "scripts/overgo_next_task.sh")
	repair := command()
	out := testcheck.Must(repair.StderrPipe())(t)
	testcheck.NoError(t, repair.Start())
	line, err := bufio.NewReader(out).ReadString('\n')
	if err != nil || !strings.Contains(line, "waiting for a timed measurement") {
		t.Errorf("repair did not queue for machine access: %q %v", line, err)
	}
	testcheck.NoError(t, drop())
	testcheck.NoError(t, repair.Wait())
}
