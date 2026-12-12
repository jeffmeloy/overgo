package landing

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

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
