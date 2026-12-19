package main

import (
	"io"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestTheHooksPrintTheRunsEnd holds the prompt hook and the stop gate's block
// to printing the newest measurement run's record, so a run's end and times are
// read and never reckoned: a run that ended says when, each phase's wall and
// the rows it filed; a running one its phase's expected end; and one whose
// process is gone with no end recorded, that it was cut short. A re-test whose runner is gone with its commit still due
// is given a runner by the prompt and by the session's start, and said: none while a process holds the lanes, and none
// once the commit has its verdict (SQA-926).
func TestTheHooksPrintTheRunsEnd(t *testing.T) {
	sessionCheckout(t)
	record := testcheck.Must(processlock.MeasurementRun.Place(testcheck.Must(processlock.TrunkOf(t.Context(), "."))(t)))(t)
	keep := func(run plan.MeasurementRun) {
		t.Helper()
		testcheck.NoError(t, jsonfile.Write(record, run, stateFileMode))
	}
	captured := func(stream **os.File, hook func()) string {
		t.Helper()
		read, written, err := os.Pipe()
		testcheck.NoError(t, err)
		saved := *stream
		*stream = written
		hook()
		*stream = saved
		_ = written.Close()
		printed := testcheck.Must(io.ReadAll(read))(t)
		return string(printed)
	}
	prompted := func() string {
		return captured(&os.Stdout, func() { runPrompt(`{"session_id": "lead", "prompt": "progress?"}`) })
	}
	at := func(moment time.Time) string { return moment.Local().Format("Jan 2 15:04 MST") }

	began := time.Date(2026, 10, 30, 2, 21, 0, 0, time.UTC)
	lanes := plan.MeasurementPhase{Name: "lanes", Started: began, Ended: began.Add(5*time.Hour + 23*time.Minute), Passed: true}
	keep(plan.MeasurementRun{Commit: "bc1d47e13606fddb", Process: os.Getpid(), Started: began, Phases: []plan.MeasurementPhase{lanes}, Ended: began.Add(6 * time.Hour), Filed: 3})
	if printed := prompted(); !strings.Contains(printed, "began "+at(began)) || !strings.Contains(printed, "lanes ran 5h23m0s and passed") ||
		!strings.Contains(printed, "ended "+at(began.Add(6*time.Hour))) || !strings.Contains(printed, "filing 3 rows") {
		t.Fatalf("the prompt hook printed %q for a run that ended", printed)
	}

	cells := plan.MeasurementPhase{Name: "cells", Started: lanes.Ended}
	keep(plan.MeasurementRun{Commit: "bc1d47e13606fddb", Process: os.Getpid(), Started: began, Phases: []plan.MeasurementPhase{lanes, cells}})
	// A running phase says when it began, and no end guessed from an earlier run's wall.
	want := "cells running since " + at(cells.Started)
	if printed := prompted(); !strings.Contains(printed, want) || strings.Contains(printed, "expected to end") || !strings.Contains(printed, "the checkout free") {
		t.Fatalf("the prompt hook printed %q for a running run, want %q", printed, want)
	}
	// The gate holds a turn a notification began; one a typed message began ends once answered.
	captured(&os.Stdout, func() { runPrompt(`{"session_id": "lead", "prompt": "<task-notification><status>completed</status>"}`) })
	if blocked := captured(&os.Stderr, func() { stopHook("lead") }); !strings.Contains(blocked, want) {
		t.Fatalf("the stop gate's block printed %q, want the run's %q", blocked, want)
	}

	finished := exec.CommandContext(t.Context(), "git", "--version")
	testcheck.NoError(t, finished.Run())
	keep(plan.MeasurementRun{Commit: "bc1d47e13606fddb", Process: finished.Process.Pid, Started: began, Phases: []plan.MeasurementPhase{lanes, cells}})
	if printed := prompted(); !strings.Contains(printed, "the run was cut short") {
		t.Fatalf("the prompt hook printed %q for a run whose process is gone", printed)
	}

	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), "."))(t)
	started, start := 0, startLanesRevival
	startLanesRevival = func(*os.File) error { started++; return nil }
	t.Cleanup(func() { startLanesRevival = start })
	const due, revival = "c7d16c8438c6dcc6c7d16c8438c6dcc6c7d16c84", "OVERGO LANES: the re-test owed c7d16c8438c6 with no runner left"
	if printed := prompted(); started != 0 || strings.Contains(printed, "OVERGO LANES") {
		t.Fatalf("with no commit due the prompt hook started %d runners and printed %q", started, printed)
	}
	// The runner's process is gone with no end recorded, as after the machine stopped, and its commit is still due.
	testcheck.NoError(t, landing.NameLanesDue(trunk, due))
	run := landing.LanesRun{Commit: due, Runner: "fixture", Process: finished.Process.Pid, Began: began}
	testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(trunk), run, stateFileMode))
	held := testcheck.Must(processlock.Acquire(processlock.LanesLock.Path(trunk), stateFileMode))(t)
	if printed := prompted(); started != 0 || strings.Contains(printed, "OVERGO LANES") {
		t.Fatalf("while a process holds the lanes the prompt hook started %d runners and printed %q", started, printed)
	}
	testcheck.NoError(t, held.Close())
	if printed := prompted(); started != 1 || !strings.Contains(printed, revival) {
		t.Fatalf("for a commit due with no runner left the prompt hook started %d runners and printed %q; want one, said", started, printed)
	}
	if printed := captured(&os.Stdout, func() { runDoctrine(`{"session_id": "lead"}`) }); started != 2 || !strings.Contains(printed, revival) {
		t.Fatalf("for a commit due with no runner left the session's start started %d runners in all and printed %q; want a second, said", started, printed)
	}
	run.Ended, run.How = began.Add(time.Hour), landing.RetestPassed
	testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(trunk), run, stateFileMode))
	if printed := prompted(); started != 2 || strings.Contains(printed, "OVERGO LANES") {
		t.Fatalf("once the commit due has its verdict the prompt hook started %d runners in all and printed %q", started, printed)
	}
}
