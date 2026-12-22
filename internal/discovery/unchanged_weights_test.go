// Package discovery_test holds the store's digest memo to the model inventories it gives (modelartifact).
package discovery_test

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/modelartifact"
	"overgo/internal/processmeasure"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// A warm lookup must still notice new bytes under the old size and mtime.
func TestUnchangedWeightsAreNotRehashed(t *testing.T) {
	// Serial because the byte counter is process-wide.
	directory := t.TempDir()
	config, weights := filepath.Join(directory, "config.json"), filepath.Join(directory, "model.safetensors")
	testcheck.NoError(t, os.WriteFile(config, []byte(`{"model_type":"un0"}`), 0o600))
	testcheck.NoError(t, safetensors.Save(weights, map[string][]float32{"w": make([]float32, 1<<18)}, map[string][]int{"w": {1 << 18}}, nil))
	memo := discovery.NewMemo()
	inventories := map[string]func() (modelartifact.Inventory, error){
		"a Hugging Face directory": func() (modelartifact.Inventory, error) {
			return modelartifact.FromHFPathContext(t.Context(), directory, memo.Identify)
		},
		"a declared file list": func() (modelartifact.Inventory, error) {
			return modelartifact.FromFiles(t.Context(), directory, []modelartifact.FileSpec{
				{Path: config, Name: "config", Role: artifact.ComponentConfig},
				{Path: weights, Name: "weights", Role: artifact.ComponentWeights},
			}, memo.Identify)
		},
	}
	named := map[string]artifact.ID{}
	for name, inventory := range inventories {
		named[name] = testcheck.Must(inventory())(t).Manifest.ID
	}

	info := testcheck.Must(os.Stat(weights))(t)
	reads := func() uint64 { u, _, err := processmeasure.ReadUse(); testcheck.NoError(t, err); return u.ReadBytes }
	before := reads()
	for name, inventory := range inventories {
		if testcheck.Must(inventory())(t).Manifest.ID != named[name] {
			t.Fatal("unstable identity", name)
		}
	}
	if n := reads() - before; n >= uint64(info.Size()) {
		t.Fatalf("warm inventories read %d bytes for %d bytes of weights", n, info.Size())
	}
	file := testcheck.Must(os.OpenFile(weights, os.O_RDWR, 0))(t)
	last := make([]byte, 1)
	testcheck.Must(file.ReadAt(last, info.Size()-int64(len(last))))(t)
	last[0] ^= 1
	testcheck.Must(file.WriteAt(last, info.Size()-int64(len(last))))(t)
	testcheck.NoError(t, file.Close())
	testcheck.NoError(t, os.Chtimes(weights, info.ModTime(), info.ModTime()))
	for name, inventory := range inventories {
		if changed := testcheck.Must(inventory())(t).Manifest.ID; changed == named[name] {
			t.Errorf("%s named weights whose bytes changed as the model they had been read as, %s", name, changed)
		}
	}
}
