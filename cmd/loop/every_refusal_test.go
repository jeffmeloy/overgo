package main

import (
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestAKilledLandingIsRecordedWithItsStage verifies that a killed landing's
// unclosed landing_waits.json record is promoted into landing_refusals.json
// with its stage and cause when the loop inspects the checkout's worklist.
func TestAKilledLandingIsRecordedWithItsStage(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.NoError(t, processlock.EnsureStateDirectory(root))
	dead := exec.CommandContext(t.Context(), "git", "--version")
	testcheck.NoError(t, dead.Run())

	started := time.Now().Add(-2 * time.Minute).UTC()
	waits := []map[string]any{{
		"reference": "row/do",
		"started":   started,
		"ended":     time.Time{},
		"outcome":   "lanes",
		"kind":      "commit",
		"process":   dead.Process.Pid,
		"heard":     started.Add(time.Minute),
	}}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(root, processlock.StateDirectory, "landing_waits.json"), waits, 0o600))

	items := testcheck.Must(landing.Worklist(root))(t)
	if len(items) != 1 || items[0].By != "lanes" || !strings.Contains(items[0].Latest, "lanes") {
		t.Fatalf("Worklist after killed lanes run = %+v; want 1 lanes item with cause", items)
	}
	var refusals []landing.Refusal
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(root, processlock.StateDirectory, "landing_refusals.json"), &refusals))
	if len(refusals) != 1 || refusals[0].Class != "lanes" || refusals[0].Reference != "row/do" {
		t.Fatalf("landing_refusals.json = %+v; want 1 lanes refusal", refusals)
	}
}

// TestEveryStageRefusalIsRecorded verifies that refusals recorded directly by
// landing.Run are not duplicated by the loop's refusal recorder.
func TestEveryStageRefusalIsRecorded(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	first := landing.Classify("row/do", "gate: land: test: failed tests/packages: overgo/internal/p: TestFail, overgo/internal/p")
	testcheck.Must(landing.RecordRefusal(root, first))(t)
	got := testcheck.Must(recordLoopRefusal(root, "row/do", "gate: land: test: failed tests/packages: overgo/internal/p: TestFail, overgo/internal/p", false, 0))(t)
	if got.Class != "test" {
		t.Fatalf("recordLoopRefusal returned %+v; want test refusal", got)
	}
	var refusals []landing.Refusal
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(root, processlock.StateDirectory, "landing_refusals.json"), &refusals))
	if len(refusals) != 1 {
		t.Fatalf("landing_refusals.json has %d entries after loop handled already-recorded refusal; want 1", len(refusals))
	}
}
