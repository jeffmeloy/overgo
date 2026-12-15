package landing

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestTheGateTempSweepKeepsALiveTestsFolder exercises an empty t.TempDir
// between uses, while the test has no open file for a sweep to discover.
func TestTheGateTempSweepKeepsALiveTestsFolder(t *testing.T) {
	base := []string{dataroot.Env + "=" + t.TempDir()}
	held := testcheck.Must(HoldGateTemp(base))(t)
	defer held.Release()
	t.Setenv("GOTMPDIR", envLookup(held.Environment(nil), "GOTMPDIR"))
	t.Run("empty", func(t *testing.T) {
		dir := t.TempDir()
		if filepath.Dir(filepath.Dir(dir)) != held.Dir() {
			t.Fatalf("%s lies outside the held folder %s", dir, held.Dir())
		}
		if _, removed, err := SweepGateTemp(base); err != nil || removed != 0 {
			t.Fatalf("sweep removed %d entries during a test: %v", removed, err)
		}
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "after"), nil, 0o600))
	})
}

// TestGateSweepPreservesLiveScratch holds the gate's folder as a measurement run's validate builds and a
// landing's scratch do between two of their phases or stages, starting no process that names the folder, and sweeps
// it: nothing goes while either owner holds it, the cycle of 2026-12-11's fill having found its validate build
// removed by a sweep read from the processes naming the folder (SQA-788); once both give it up, the sweep empties it
// of all they and a stopped test left (working-folders-in-data-root).
func TestGateSweepPreservesLiveScratch(t *testing.T) {
	t.Parallel()
	base := []string{dataroot.Env + "=" + t.TempDir()}
	builds := testcheck.Must(HoldGateTemp(base))(t)
	stages := testcheck.Must(HoldGateTemp(base))(t)
	dir := builds.Dir()
	binary := filepath.Join(dir, "overgo-binaries-1", "validate-1", "validate")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(binary), 0o755))
	testcheck.NoError(t, os.WriteFile(binary, nil, 0o755))
	scratch := testcheck.Must(os.MkdirTemp(stages.Dir(), "overgo-landing-*"))(t)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(dir, "TestStopped123", "nested"), 0o755))
	entries := []string{filepath.Dir(filepath.Dir(binary)), scratch, filepath.Join(dir, "TestStopped123")}

	for _, owners := range []struct {
		name string
		held []GateTemp
	}{{"the builds and the landing", []GateTemp{builds, stages}}, {"the landing", []GateTemp{stages}}} {
		if swept, removed, err := SweepGateTemp(base); swept != dir || removed != 0 || err != nil {
			t.Fatalf("held by %s, the sweep of %s removed %d entries (%v), want none from %s", owners.name, swept, removed, err, dir)
		}
		for _, entry := range entries {
			if _, err := os.Stat(entry); err != nil {
				t.Fatalf("held by %s, %s went: %v", owners.name, entry, err)
			}
		}
		testcheck.NoError(t, owners.held[0].Release())
	}
	if _, removed, err := SweepGateTemp(base); removed != len(entries) || err != nil {
		t.Fatalf("held by no one, the sweep removed %d entries (%v), want all %d", removed, err, len(entries))
	}
	if left := testcheck.Must(os.ReadDir(dir))(t); len(left) != 0 {
		t.Fatalf("the emptied folder holds %v", left)
	}
}

// TestAHandStartedRunHoldsTheGateFolderItsTempLiesIn holds a run started by hand, held by no landing, lanes runner or
// measurement run, to the lock of the gate's folder where its temporary folder lies in it, so the lane scratch it keeps
// there, its tests' binaries and coverage folders, outlasts a sweep from a test's pass to the reading of its coverage
// (SQA-788: a sweep emptied the folder under a running re-test, whose coverage report then could not be written); and
// one whose temporary folder lies elsewhere holds nothing.
func TestAHandStartedRunHoldsTheGateFolderItsTempLiesIn(t *testing.T) {
	data := t.TempDir()
	base := []string{dataroot.Env + "=" + data}
	t.Setenv(dataroot.Env, data)
	gate := testcheck.Must(HoldGateTemp(base))(t)
	dir := gate.Dir()
	testcheck.NoError(t, gate.Release())
	t.Setenv("TMPDIR", dir)
	held := testcheck.Must(HoldOwnTemp())(t)
	coverage := testcheck.Must(os.MkdirTemp(held.Dir(), "overgo-cover-*"))(t)
	if _, removed, err := SweepGateTemp(base); removed != 0 || err != nil {
		t.Fatalf("a sweep beside a run whose temporary folder is the gate's removed %d entries (%v); want none", removed, err)
	}
	if _, err := os.Stat(coverage); err != nil {
		t.Fatalf("the run's coverage folder went under its run: %v", err)
	}
	testcheck.NoError(t, held.Release())
	t.Setenv("TMPDIR", t.TempDir())
	elsewhere := testcheck.Must(HoldOwnTemp())(t)
	defer func() { _ = elsewhere.Release() }()
	if _, removed, err := SweepGateTemp(base); removed != 1 || err != nil {
		t.Fatalf("a sweep beside a run whose temporary folder lies elsewhere removed %d entries (%v); want the one left", removed, err)
	}
}
