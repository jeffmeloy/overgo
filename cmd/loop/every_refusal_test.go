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
// unclosed landing_waits.json record reads as a refusal with its stage and
// cause when the loop inspects the checkout's worklist.
func TestAKilledLandingIsRecordedWithItsStage(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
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

	items := testcheck.Must(landing.Worklist(trunkAt(t, root)))(t)
	if len(items) != 1 || items[0].By != "lanes" || !strings.Contains(items[0].Latest, "lanes") {
		t.Fatalf("Worklist after killed lanes run = %+v; want 1 lanes item with cause", items)
	}
	if refusals := testcheck.Must(landing.ReadRefusals(trunkAt(t, root)))(t); len(refusals) != 1 || refusals[0].Class != "lanes" || refusals[0].Reference != "row/do" {
		t.Fatalf("the refusals read %+v; want 1 lanes refusal", refusals)
	}
}

// TestEveryStageRefusalIsRecorded verifies that a refusal landing.Run recorded is not duplicated by the loop's refusal
// recorder, which finds it by the run's start, after its own; that one recorded before the loop's attempt started is
// not taken for it; and that one the gate never recorded (its checker not building) is recorded with the attempt's
// start, where the loop's own refusals had kept none (2026-12-08).
func TestEveryStageRefusalIsRecorded(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	const detail = "gate: land: test: failed tests/packages: overgo/internal/p: TestFail, overgo/internal/p"
	earlier := landing.Classify("row/do", detail)
	earlier.RunStarted = time.Now().Add(-time.Hour)
	testcheck.Must(landing.RecordRefusal(t.Context(), trunkAt(t, root), earlier))(t)
	started := time.Now()
	gates := landing.Classify("row/do", detail)
	gates.RunStarted = started.Add(time.Second)
	testcheck.Must(landing.RecordRefusal(t.Context(), trunkAt(t, root), gates))(t)
	got := testcheck.Must(recordLoopRefusal(t.Context(), trunkAt(t, root), "row/do", detail, false, started))(t)
	if got.Class != "test" || !got.RunStarted.Equal(gates.RunStarted) {
		t.Fatalf("recordLoopRefusal returned %+v; want the gate's test refusal of this attempt", got)
	}
	read := func() []landing.Refusal {
		var refusals []landing.Refusal
		testcheck.NoError(t, jsonfile.Decode(filepath.Join(root, processlock.StateDirectory, "landing_refusals.json"), &refusals))
		return refusals
	}
	if refusals := read(); len(refusals) != 2 {
		t.Fatalf("landing_refusals.json has %d entries after loop handled already-recorded refusal; want 2", len(refusals))
	}
	later := gates.RunStarted.Add(time.Second)
	own := testcheck.Must(recordLoopRefusal(t.Context(), trunkAt(t, root), "row/do", "the checker does not build", false, later))(t)
	if refusals := read(); len(refusals) != 3 || !own.RunStarted.Equal(later) || !refusals[2].RunStarted.Equal(later) {
		t.Fatalf("a refusal the gate never recorded was kept as %+v (%d entries); want it recorded once with the attempt's start", own, len(refusals))
	}
}
