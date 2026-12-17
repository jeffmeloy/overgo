package main

import (
	"os"
	"testing"

	"overgo/internal/composition"
	"overgo/internal/testcheck"
)

// TestPilotExportReloadsBF16AtTheOriginalSite verifies rounding, input
// preservation and deterministic output including the safetensors header.
func TestPilotExportReloadsBF16AtTheOriginalSite(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	m := composition.ThinMap{Left: [][]float64{{1, 1.001}}, Right: [][]float64{{-2.001, 3}}}
	data, loaded, err := exportPair(root, "attention", m)
	testcheck.NoError(t, err)
	again, _, err := exportPair(root, "attention", m)
	testcheck.NoError(t, err)
	if len(data) == 0 || string(data) != string(again) || m.Left[0][1] != 1.001 || len(testcheck.Must(os.ReadDir(root))(t)) != 0 {
		t.Fatal("nonreproducible or destructive export")
	}
	got := testcheck.Must(loaded.Predict([]float64{2, 1}, 0))(t)
	if got[0] != -6 || got[1] != 9 {
		t.Fatal("unexpected reloaded BF16 product", got)
	}
}
