package main

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"os"
	"os/exec"
	"overgo/internal/processcontrol"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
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
	signalled, stop := processcontrol.SignalContext(t.Context())
	defer stop()
	end := testcheck.Must(beginLanesRun(trunkAt(t, root), "signalled", "fixture", time.Now()))(t)
	os.Stdout.WriteString("begun\n")
	<-signalled.Done()
	testcheck.NoError(t, end(lanesHow(context.Cause(signalled))))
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
	testcheck.Must(lanesAfterLanding(trunkAt(t, root), "kept/do", first))(t)
	testcheck.NoError(t, runLanesDue(t.Context(), trunkAt(t, root), &bytes.Buffer{}, func(string) error { return errors.New("a lane failed") }, start))
	if run, found, err := lastLanesRun(trunkAt(t, root)); err != nil || !found || run.Commit != first || !strings.HasPrefix(run.How, "did not pass") || run.String() != "" {
		t.Fatalf("a run that reached a verdict is recorded as %+v (%v), want its verdict and nothing said", run, err)
	}

	// A run whose process is gone without its end recorded: this process, started at another time, is another process.
	path := filepath.Join(root, processlock.StateDirectory, processlock.LanesRun.Name())
	testcheck.NoError(t, jsonfile.Write(path, lanesRun{Commit: first, Runner: "fixture", Process: os.Getpid(), Start: 1, Began: time.Now()}, clioptions.PrivateFileMode))
	var said bytes.Buffer
	testcheck.NoError(t, writeStatus(t.Context(), root, trunkAt(t, root), &said))
	if !strings.Contains(said.String(), "re-test run: the lanes at "+first[:12]) || !strings.Contains(said.String(), "its process is gone") {
		t.Fatalf("status after a runner died says\n%s\nwant the run that ended without a verdict", said.String())
	}
	second := commitPlan("kept", "third")
	testcheck.Must(lanesAfterLanding(trunkAt(t, root), "kept/do", second))(t)
	said.Reset()
	testcheck.NoError(t, runLanesDue(t.Context(), trunkAt(t, root), &said, func(string) error { return nil }, start))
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
	if run, found, err := lastLanesRun(trunkAt(t, signalled)); err != nil || !found || run.How != landing.RetestWithoutVerdict+": terminated" || run.Ended.IsZero() {
		t.Fatalf("a runner ended by SIGTERM is recorded as %+v (%v), want the signal", run, err)
	}
}

// TestStatusShowsTheTestsARetestOwes verifies that status says the re-test owes, at the commit due, what is not current
// there until a run there passes, after which it says nothing (status-shows-owed-retests: at 13:00 on 2026-12-06, 367
// of 374 GPU tests were owed a run and none showed it).
func TestStatusShowsTheTestsARetestOwes(t *testing.T) {
	// Serial: status reads the plan of the folder it runs in.
	root, commitPlan := closingFixture(t, "")
	t.Chdir(root)
	commitPlan("kept", "other")
	closed := commitPlan("kept")
	start := func() error { return nil }
	testcheck.Must(lanesAfterLanding(trunkAt(t, root), "kept/do", closed))(t)
	var said bytes.Buffer
	testcheck.NoError(t, writeStatus(t.Context(), root, trunkAt(t, root), &said))
	if want := "re-test owes what is not current: no re-test has read what the lanes owe; due at " + closed[:12]; !strings.Contains(said.String(), want) {
		t.Fatalf("status with a re-test due says\n%s\nwant %q", said.String(), want)
	}
	testcheck.NoError(t, runLanesDue(t.Context(), trunkAt(t, root), &bytes.Buffer{}, func(string) error { return nil }, start))
	said.Reset()
	testcheck.NoError(t, writeStatus(t.Context(), root, trunkAt(t, root), &said))
	if strings.Contains(said.String(), "re-test owes") {
		t.Fatalf("status after the re-test passed at the commit due says\n%s\nwant nothing owed", said.String())
	}
	later := commitPlan("kept", "next")
	testcheck.Must(lanesAfterLanding(trunkAt(t, root), "next/do", later))(t)
	said.Reset()
	testcheck.NoError(t, writeStatus(t.Context(), root, trunkAt(t, root), &said))
	if strings.Contains(said.String(), "re-test owes") || !strings.Contains(said.String(), "Coverage at "+later[:12]) {
		t.Fatalf("an unchecked landing created a test debt or disappeared: %s", said.String())
	}
}

// TestStatusReportsNewTestsInMixedLanes reads a mixed lane beside an older
// record without the optional count and retains both the count and pass age.
func TestStatusReportsNewTestsInMixedLanes(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	trunk := trunkAt(t, root)
	testcheck.WriteTextFile(t, root, filepath.Join(processlock.StateDirectory, processlock.TestResults.Name()), `{
		"tests": {},
		"lanes": {
			"cuda": {"commit":"new","read":"2026-01-03T00:00:00Z","owed":4,"tests":5,"never_run":2,"oldest_pass":{"commit":"prior","ended":"2026-01-02T00:00:00Z"}},
			"models": {"commit":"new","read":"2026-01-03T00:00:00Z","owed":1,"tests":1,"oldest_pass":{"commit":"older","ended":"2026-01-01T00:00:00Z"}}
		}
	}`)
	standings := testcheck.Must(laneStandings(t.Context(), trunk))(t)
	if len(standings) < 2 || standings[0].Lane != "cuda" || standings[1].Lane != "models" {
		t.Fatalf("mixed lane lost priority: %+v", standings)
	}
	line := standings[0].String()
	if !strings.Contains(line, "2 never run") || !strings.Contains(line, "oldest pass among them at prior") ||
		strings.Contains(standings[1].String(), "0 never run") {
		t.Fatalf("status lost the count or age: %v", standings)
	}
	if summary := retestOwesOf("new", standings).String(); !strings.Contains(summary, "2 never run") || !strings.Contains(summary, "at older") {
		t.Fatalf("unexpected re-test summary: %s", summary)
	}
	if plan.CompareWaited(plan.LaneOwed{Owed: 1, FailedDue: 1}, standings[0].owes()) >= 0 {
		t.Fatal("a new check outranked a due failure")
	}
}

// TestACanceledLanesRunStartsNoLaterRun holds a run of the lanes, and a measurement holding them, that a signal stops to
// starting no runner for a commit a landing named due meanwhile (SQA-801): the commit stays due until the re-test is
// asked for. The runner SIGTERM stopped at 11:48:32 on 2026-12-12 began building the next under its ended context.
func TestACanceledLanesRunStartsNoLaterRun(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, "")
	commitPlan("kept", "other")
	first := commitPlan("kept")
	later := commitPlan("kept", "later")
	trunk := trunkAt(t, root)
	started := 0
	next := func() error { started++; return nil }
	testcheck.Must(lanesAfterLanding(trunk, "kept/do", first))(t)
	// stopped is work a signal stops once a close has named later due beside it.
	stopped := func(ctx context.Context, stop context.CancelCauseFunc) error {
		testcheck.Must(lanesAfterLanding(trunk, "later/do", later))(t)
		stop(processcontrol.SignalError{Signal: syscall.SIGTERM})
		return context.Cause(ctx)
	}
	ctx, stop := context.WithCancelCause(t.Context())
	defer stop(nil)
	var said bytes.Buffer
	testcheck.NoError(t, runLanesDue(ctx, trunk, &said, func(string) error { return stopped(ctx, stop) }, next))
	if run, found, err := lastLanesRun(trunk); started != 0 || err != nil || !found || run.Commit != first || run.How != landing.RetestWithoutVerdict+": terminated" {
		t.Fatalf("a run stopped by SIGTERM started %d runners and is recorded as %+v (%v); want none started, its run ended without a verdict\n%s", started, run, err, said.String())
	}
	measuring, stopMeasuring := context.WithCancelCause(t.Context())
	defer stopMeasuring(nil)
	if err := holdingTheLanes(measuring, trunk, &said, func() error { return stopped(measuring, stopMeasuring) }); started != 0 || err == nil {
		t.Fatalf("a measurement stopped by SIGTERM ended %v and started %d runners; want its stop and none started\n%s", err, started, said.String())
	}
	if due, _, err := lanesRecords(trunk); err != nil || due.Commit != later {
		t.Fatalf("the commit due after the stops is %+v (%v); want %.12s, still due", due, err, later)
	}
}
