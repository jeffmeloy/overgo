package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestACloseDuringAMeasurementRunsWhenItLetsGo holds the cycle's lanes to one run at a time (lanes-record/one-runner):
// while a measurement's phases hold the lanes, a close's runner finds them held and runs nothing, the close having named
// its commit due; once the measurement lets go the runner starts for that commit, and a measurement no close came
// during starts none. The closing run of 2026-11-25 held no lock, and the runner a landing started ran the models lane
// beside it, the run waiting 130 times for the card.
func TestACloseDuringAMeasurementRunsWhenItLetsGo(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	started := 0
	next := func() error { started++; return nil }
	var output bytes.Buffer
	testcheck.NoError(t, holdingTheLanes(root, &output, func() error { return nil }, next))
	if started != 0 {
		t.Fatalf("a measurement no close came during started the runner %d times; want none", started)
	}
	due := filepath.Join(root, processlock.StateDirectory, processlock.LanesDue.Name())
	testcheck.NoError(t, holdingTheLanes(root, &output, func() error {
		testcheck.NoError(t, jsonfile.Write(due, lanesDue{Commit: "newer"}, clioptions.PrivateFileMode))
		return runLanesDue(root, &output, func(string) error {
			t.Error("a close's runner ran the lanes while a measurement held them")
			return nil
		}, next)
	}, next))
	if started != 1 {
		t.Fatalf("a close during a measurement started the runner %d times; want once, when the measurement let the lanes go\n%s", started, output.String())
	}
}

// TestAMeasurementSaysWhoseLanesItWaitsFor holds a measurement that finds the lanes held to saying, before it waits, the
// re-test that holds them: its commit and process. What it said is read once the kernel holds it waiting on the lanes'
// lock. The Linux baseline's run of 2026-12-09 waited behind the re-test of c7d16c843 with its log empty.
func TestAMeasurementSaysWhoseLanesItWaitsFor(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	locked := testcheck.Must(processlock.LanesLock.Place(root))(t)
	held := testcheck.Must(processlock.Acquire(locked, clioptions.PrivateFileMode))(t)
	testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(root), lanesRun{Commit: "c7d16c8438c6dcc6", Process: os.Getpid(), Began: time.Now()}, clioptions.PrivateFileMode))
	said := testcheck.Must(os.Create(filepath.Join(t.TempDir(), "said")))(t)
	done := make(chan error, 1)
	go func() { done <- holdingTheLanes(root, said, func() error { return nil }, func() error { return nil }) }()
	for !waitingOn(t, locked) {
		runtime.Gosched()
	}
	if text := string(testcheck.Must(os.ReadFile(said.Name()))(t)); !strings.Contains(text, "waits for the re-test at c7d16c8438c6 (pid") {
		t.Errorf("a measurement waiting on the held lanes had said %q; want the re-test it waits for", text)
	}
	testcheck.NoError(t, held.Close())
	testcheck.NoError(t, errors.Join(<-done, said.Close()))
}

// waitingOn says a process waits on the lock of the file at path: the kernel's lock table lists a waiter with "->"
// before its device and inode.
func waitingOn(t *testing.T, path string) bool {
	t.Helper()
	inode := ":" + strconv.FormatUint(testcheck.Must(os.Stat(path))(t).Sys().(*syscall.Stat_t).Ino, 10)
	for line := range strings.Lines(string(testcheck.Must(os.ReadFile("/proc/locks"))(t))) {
		if fields := strings.Fields(line); len(fields) > 6 && fields[1] == "->" && strings.HasSuffix(fields[6], inode) {
			return true
		}
	}
	return false
}
