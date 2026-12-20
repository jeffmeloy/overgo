package main

import (
	"bytes"
	"context"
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
	"overgo/internal/landing"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestALandingDuringAMeasurementStaysDue holds the cycle's lanes to one run at a time (lanes-record/one-runner): while a
// measurement's phases hold the lanes a runner finds them held and runs nothing, and the commit a landing named due
// meanwhile stays due once they are let go, until the re-test is asked for. The closing run of 2026-11-25 held no lock,
// and the runner a landing started ran the models lane beside it, the run waiting 130 times for the card.
func TestALandingDuringAMeasurementStaysDue(t *testing.T) {
	t.Parallel()
	trunk := trunkAt(t, t.TempDir())
	var output bytes.Buffer
	testcheck.NoError(t, holdingTheLanes(t.Context(), trunk, &output, func() error {
		testcheck.NoError(t, landing.NameLanesDue(trunk, "newer"))
		return runLanesDue(t.Context(), trunk, &output, func(string) error {
			t.Error("a runner ran the lanes while a measurement held them")
			return nil
		}, func() error { return errors.New("a runner that ran nothing started another") })
	}))
	starts := 0
	testcheck.NoError(t, reviveLanes(t.Context(), trunk, &output, func() error { starts++; return nil }))
	if starts != 1 {
		t.Fatalf("after a measurement the commit landed beside it was given %d runners when asked for; want one\n%s", starts, output.String())
	}
}

// TestAMeasurementSaysWhoseLanesItWaitsFor holds a measurement that finds the lanes held to saying, before it waits, the
// re-test that holds them: its commit and process. What it said is read once the kernel holds it waiting on the lanes'
// lock. The Linux baseline's run of 2026-12-09 waited behind the re-test of c7d16c843 with its log empty.
func TestAMeasurementSaysWhoseLanesItWaitsFor(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	locked := testcheck.Must(processlock.LanesLock.Place(trunkAt(t, root)))(t)
	held := testcheck.Must(processlock.Acquire(locked, clioptions.PrivateFileMode))(t)
	testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(trunkAt(t, root)), lanesRun{Commit: "c7d16c8438c6dcc6", Process: os.Getpid(), Began: time.Now()}, clioptions.PrivateFileMode))
	said := testcheck.Must(os.Create(filepath.Join(t.TempDir(), "said")))(t)
	done := make(chan error, 1)
	go func() {
		done <- holdingTheLanes(t.Context(), trunkAt(t, root), said, func() error { return nil })
	}()
	for !waitingOn(t, locked) {
		runtime.Gosched()
	}
	if text := string(testcheck.Must(os.ReadFile(said.Name()))(t)); !strings.Contains(text, "waits for the re-test running at c7d16c8438c6 since ") || !strings.Contains(text, "(pid "+strconv.Itoa(os.Getpid())+", ") {
		t.Errorf("a measurement waiting on the held lanes had said %q; want the re-test it waits for", text)
	}
	testcheck.NoError(t, held.Close())
	testcheck.NoError(t, errors.Join(<-done, said.Close()))
}

// TestHoldingTheLanesStopsWhenCancelled holds SQA-736: a measurement waits for the lanes a re-test holds under its
// run's context, so a SIGTERM that ends the run ends the wait while the re-test still holds them, and a signal during
// the wait leaves nothing measured once the lanes are let go. The wait had been under no context:
// the signal was swallowed, and the measurement began once the re-test let the lanes go.
func TestHoldingTheLanesStopsWhenCancelled(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	locked := testcheck.Must(processlock.LanesLock.Place(trunkAt(t, root)))(t)
	held := testcheck.Must(processlock.Acquire(locked, clioptions.PrivateFileMode))(t)
	measured := false
	work := func() error { measured = true; return nil }
	signal := processcontrol.SignalError{Signal: syscall.SIGTERM}
	var signalled processcontrol.SignalError
	done := make(chan error, 1)

	ended, end := context.WithCancelCause(t.Context())
	end(signal)
	go func() { done <- holdingTheLanes(ended, trunkAt(t, root), &bytes.Buffer{}, work) }()
	for answered := false; !answered; {
		select {
		case err := <-done:
			if !errors.As(err, &signalled) || measured {
				t.Fatalf("a run a SIGTERM ended, finding the lanes held, ended with %v, measured %t; want the signal alone", err, measured)
			}
			answered = true
		default:
			if waitingOn(t, locked) {
				testcheck.NoError(t, held.Close())
				t.Fatalf("a run a SIGTERM ended waited for the lanes a re-test held, and once they were let go ended with %v, measured %t; want it ended while they were held", <-done, measured)
			}
			runtime.Gosched()
		}
	}

	waiting, stop := context.WithCancelCause(t.Context())
	go func() { done <- holdingTheLanes(waiting, trunkAt(t, root), &bytes.Buffer{}, work) }()
	for !waitingOn(t, locked) {
		runtime.Gosched()
	}
	stop(signal)
	testcheck.NoError(t, held.Close())
	if err := <-done; !errors.As(err, &signalled) || measured {
		t.Fatalf("a SIGTERM during the wait for the lanes ended it with %v, measured %t; want the signal and nothing measured", err, measured)
	}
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
