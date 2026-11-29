package latentimage

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowclock"
)

// scratchRepository is a git repository in a test's directory holding files, its paths and contents, committed once,
// and a function that runs git in it and gives its output.
func scratchRepository(t *testing.T, files map[string]string) (string, func(arguments ...string) string) {
	t.Helper()
	root := t.TempDir()
	git := func(arguments ...string) string {
		t.Helper()
		command := exec.CommandContext(t.Context(), "git", append([]string{"-C", root, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "core.hooksPath="}, arguments...)...)
		output, err := command.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v %s", arguments, err, output)
		}
		return strings.TrimSpace(string(output))
	}
	git("init", "-q")
	for path, content := range files {
		testutil.WriteTextFile(t, root, path, content, 0o600)
	}
	git("add", "-A")
	git("commit", "-q", "-m", "first")
	return root, git
}

// lastWorkflowTiming is the last timing the record at path in root holds.
func lastWorkflowTiming(t *testing.T, root, path string) workflowclock.Timing {
	t.Helper()
	lines := strings.Split(strings.TrimSpace(string(testcheck.Must(os.ReadFile(filepath.Join(root, path)))(t))), "\n")
	var timing workflowclock.Timing
	testcheck.NoError(t, json.Unmarshal([]byte(lines[len(lines)-1]), &timing))
	return timing
}

// TestAWorkflowTimingRefusesASourceThatMovedWhileItRan holds a timing of the workflow to the code it ran (clock-identity,
// SQA-441): over a scratch repository, a timing appends the commit and the changed paths read as it started, though a
// path changes before it appends, and a timing whose checkout took another commit while it ran appends nothing and is
// refused, naming both commits.
func TestAWorkflowTimingRefusesASourceThatMovedWhileItRan(t *testing.T) {
	t.Parallel()
	const record = "docs/record.jsonl"
	root, git := scratchRepository(t, map[string]string{"code.go": "package code\n", "notes.md": "notes\n", record: ""})
	first := git("rev-parse", "HEAD")
	testutil.WriteTextFile(t, root, "code.go", "package code // as the binary was built\n", 0o600)
	source := testcheck.Must(workflowclock.ReadSource(t.Context(), root, record))(t)
	testutil.WriteTextFile(t, root, "notes.md", "notes changed while the workflow ran\n", 0o600)
	testcheck.NoError(t, workflowclock.Append(t.Context(), root, record, source, workflowclock.Timing{At: "first"}))
	if appended := lastWorkflowTiming(t, root, record); appended.Commit != first || !slices.Equal(appended.Changed, []string{"code.go"}) {
		t.Errorf("a timing appended commit %s with %v changed; want %s with code.go, as it started", appended.Commit, appended.Changed, first)
	}
	git("commit", "-q", "-a", "-m", "second")
	second := git("rev-parse", "HEAD")
	written := testcheck.Must(os.ReadFile(filepath.Join(root, record)))(t)
	err := workflowclock.Append(t.Context(), root, record, source, workflowclock.Timing{At: "moved"})
	if err == nil || !strings.Contains(err.Error(), first) || !strings.Contains(err.Error(), second) {
		t.Errorf("a timing whose checkout moved from %s to %s while it ran was appended with %v; want it refused, naming both", first, second, err)
	}
	if after := testcheck.Must(os.ReadFile(filepath.Join(root, record)))(t); !slices.Equal(after, written) {
		t.Error("a refused timing changed the record")
	}
}

// TestTheWorkflowClockRefusesARecordItCannotWrite holds the workflow clock to refusing, as its timing starts, a record
// it cannot write (SQA-460): over a scratch repository, the source check refuses an absolute record path, with either
// separator, and one leaving the repository, each named, and reads a path inside it.
func TestTheWorkflowClockRefusesARecordItCannotWrite(t *testing.T) {
	t.Parallel()
	const record = "docs/record.jsonl"
	root, _ := scratchRepository(t, map[string]string{record: ""})
	absolute := filepath.Join(root, filepath.FromSlash(record))
	for _, path := range []string{absolute, filepath.ToSlash(absolute), "../record.jsonl", "docs/../../record.jsonl"} {
		if _, err := workflowclock.ReadSource(t.Context(), root, path); err == nil || !strings.Contains(err.Error(), path) {
			t.Errorf("the source check took the record %s (%v); want it refused, naming it", path, err)
		}
	}
	testcheck.Must(workflowclock.ReadSource(t.Context(), root, record))(t)
}

// TestAWorkflowTimingSaysWhetherItRanItsCommitsCode holds the record to telling a timing of its commit's code from one
// beside changed code (clock-committed, SQA-441): over a scratch repository, a timing whose tree holds only a changed
// path under docs/ ran its commit's code, and one whose tree holds changed code did not.
func TestAWorkflowTimingSaysWhetherItRanItsCommitsCode(t *testing.T) {
	t.Parallel()
	const record = "docs/verification/record.jsonl"
	root, git := scratchRepository(t, map[string]string{"code.go": "package code\n", "docs/register.json": "{}\n", record: ""})
	for _, beside := range []struct {
		path               string
		committed, tracked bool
	}{{"docs/register.json", true, true}, {"code.go", false, true}, {"local_perf.go", false, false}} {
		testutil.WriteTextFile(t, root, beside.path, "package code // changed beside the run\n", 0o600)
		source := testcheck.Must(workflowclock.ReadSource(t.Context(), root, record))(t)
		testcheck.NoError(t, workflowclock.Append(t.Context(), root, record, source, workflowclock.Timing{At: beside.path}))
		if timing := lastWorkflowTiming(t, root, record); timing.Committed != beside.committed || !slices.Contains(timing.Changed, beside.path) {
			t.Errorf("a timing beside a changed %s (tracked %t) says it ran its commit's code %t, %v changed; want %t",
				beside.path, beside.tracked, timing.Committed, timing.Changed, beside.committed)
		}
		if beside.tracked {
			git("checkout", "--", beside.path)
		} else {
			testcheck.NoError(t, os.Remove(filepath.Join(root, beside.path)))
		}
	}
}
