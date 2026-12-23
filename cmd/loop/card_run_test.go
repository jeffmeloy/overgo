package main

import (
	"os"
	"os/exec"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestCardRunNamesALivingProcess keeps the process -card-run names with the time it started, so its id given to
// another process later names no run, and refuses a process that does not run and leaves the record as it was.
func TestCardRunNamesALivingProcess(t *testing.T) {
	t.Parallel()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
	testcheck.NoError(t, plan.RecordCardRun(trunk, os.Getpid()))
	read := func() plan.CardRun {
		var kept plan.CardRun
		testcheck.NoError(t, jsonfile.Decode(processlock.CardRun.Path(trunk), &kept))
		return kept
	}
	start, known := processcontrol.ProcessStart(os.Getpid())
	if kept := read(); !known || kept != (plan.CardRun{Process: os.Getpid(), Start: start}) {
		t.Fatalf("the record keeps %+v; want this process and its start %d", kept, start)
	}
	gone := exec.Command(testcheck.Must(os.Executable())(t), "-test.run=^$")
	testcheck.NoError(t, gone.Run())
	if err := plan.RecordCardRun(trunk, gone.Process.Pid); err == nil || read().Process != os.Getpid() {
		t.Fatalf("a process that ended was named a card run (%v) or replaced the record %+v", err, read())
	}
}
