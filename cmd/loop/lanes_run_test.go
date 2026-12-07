package main

import (
	"bufio"
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// lanesRunFixtureRoot names, to a process of this test binary, the checkout whose run of the lanes it begins and then
// waits in (TestLanesRunFixture).
const lanesRunFixtureRoot = "OVERGO_TEST_LANES_RUN_ROOT"

// TestLanesRunFixture is the runner TestAStoppedRetestNamesWhatStoppedIt starts and ends by a signal: it begins a run of
// the lanes and waits. It passes at once in any other run.
func TestLanesRunFixture(t *testing.T) {
	root := os.Getenv(lanesRunFixtureRoot)
	if root == "" {
		return
	}
	_, stop, err := beginLanesRun(root, "signalled", "fixture", time.Now())
	testcheck.NoError(t, err)
	defer stop()
	os.Stdout.WriteString("begun\n")
	<-t.Context().Done()
}

// TestAStoppedRetestNamesWhatStoppedIt verifies that every run of the lanes ends with a record of how it ended, which
// the next runner and status read (SQA-646: four runners in a row ended without a line): a run that reaches a verdict
// or yields records it and is said by neither; a runner ended by a signal records the signal; and a run whose process
// is gone without an end recorded is said to have ended without a verdict, its commit still due, by the next runner's
// output and by status.
func TestAStoppedRetestNamesWhatStoppedIt(t *testing.T) {
	// Serial: status reads the plan of the folder it runs in.
	root, commitPlan := closingFixture(t, "")
	t.Chdir(root)
	commitPlan("kept", "other")
	first := commitPlan("kept")
	start := func() error { return nil }
	testcheck.Must(lanesAfterLanding(root, "kept/do", first, true, nil, start))(t)
	testcheck.NoError(t, runLanesDue(root, &bytes.Buffer{}, func(string) error { return errors.New("a lane failed") }, start))
	if run, found, err := lastLanesRun(root); err != nil || !found || run.Commit != first || !strings.HasPrefix(run.How, "did not pass") || run.String() != "" {
		t.Fatalf("a run that reached a verdict is recorded as %+v (%v), want its verdict and nothing said", run, err)
	}

	// A run whose process is gone without its end recorded: this process, started at another time, is another process.
	path := filepath.Join(root, processlock.StateDirectory, lanesRunFile)
	testcheck.NoError(t, jsonfile.Write(path, lanesRun{Commit: first, Runner: "fixture", Process: os.Getpid(), Start: 1, Began: time.Now()}, clioptions.PrivateFileMode))
	var said bytes.Buffer
	testcheck.NoError(t, writeStatus(root, &said))
	if !strings.Contains(said.String(), "re-test run: the lanes at "+first[:12]) || !strings.Contains(said.String(), "its process is gone") {
		t.Fatalf("status after a runner died says\n%s\nwant the run that ended without a verdict", said.String())
	}
	second := commitPlan("kept", "third")
	testcheck.Must(lanesAfterLanding(root, "kept/do", second, true, nil, start))(t)
	said.Reset()
	testcheck.NoError(t, runLanesDue(root, &said, func(string) error { return nil }, start))
	if !strings.Contains(said.String(), "ended without a verdict: its process is gone") || !strings.Contains(said.String(), first[:12]+" stays due") {
		t.Fatalf("the next runner says\n%s\nwant the run before it that ended without a verdict", said.String())
	}

	signalled := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(signalled, processlock.StateDirectory), 0o700))
	runner := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestLanesRunFixture$")
	runner.Env = append(os.Environ(), lanesRunFixtureRoot+"="+signalled)
	output := testcheck.Must(runner.StdoutPipe())(t)
	testcheck.NoError(t, runner.Start())
	if lines := bufio.NewScanner(output); !lines.Scan() || lines.Text() != "begun" {
		t.Fatalf("the fixture runner ended, %v, before it began a run", runner.Wait())
	}
	testcheck.NoError(t, runner.Process.Signal(syscall.SIGTERM))
	_ = runner.Wait()
	if run, found, err := lastLanesRun(signalled); err != nil || !found || run.How != endedWithoutVerdict+": terminated" || run.Ended.IsZero() {
		t.Fatalf("a runner ended by SIGTERM is recorded as %+v (%v), want the signal", run, err)
	}
}

// TestStatusShowsTheTestsARetestOwes verifies that status says what the re-test owes at the commit due: the cycle's
// lanes and each lane landings put off, by how many packages or paths, until a run there passes, after which it says
// nothing (status-shows-owed-retests: at 13:00 on 2026-12-06, 367 of 374 GPU tests were owed a run and none showed it).
func TestStatusShowsTheTestsARetestOwes(t *testing.T) {
	// Serial: status reads the plan of the folder it runs in.
	root, commitPlan := closingFixture(t, "")
	t.Chdir(root)
	commitPlan("kept", "other")
	closed := commitPlan("kept")
	start := func() error { return nil }
	testcheck.Must(lanesAfterLanding(root, "kept/do", closed, true, landing.DeferredLanes{"cuda": {"./internal/a", "./internal/b"}, "models-host": {"./internal/c"}}, start))(t)
	var said bytes.Buffer
	testcheck.NoError(t, writeStatus(root, &said))
	if want := "re-test owes at " + closed[:12] + ": the cycle's lanes and what landings put off: cuda 2 packages, models-host 1 packages"; !strings.Contains(said.String(), want) {
		t.Fatalf("status with a re-test due says\n%s\nwant %q", said.String(), want)
	}
	testcheck.NoError(t, runLanesDue(root, &bytes.Buffer{}, func(string) error { return nil }, start))
	said.Reset()
	testcheck.NoError(t, writeStatus(root, &said))
	if strings.Contains(said.String(), "re-test owes") {
		t.Fatalf("status after the re-test passed at the commit due says\n%s\nwant nothing owed", said.String())
	}
}
