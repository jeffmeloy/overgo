// Package modelartifact_test holds the model inventories to what they are given from outside the package: the store's
// digest memo (discovery), which imports this package.
package modelartifact_test

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/modelartifact"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// TestUnchangedWeightsAreNotRehashed holds an inventory given the store's digest memo (discovery.Memo.Identify) to
// reading no component whose size and modification time are those it was read under, a Hugging Face directory's and
// a declared file list's alike, and to reading again one whose time moved. Each capability measurement had read its
// model's weights whole to name it, some 550 GB a measurement's preflight and as much again its cells (SQA-756). That
// the weights are not read is the memo's own evidence: their bytes rewritten under the size and time they were read
// under name the model they were read as, which a reading of them would not.
func TestUnchangedWeightsAreNotRehashed(t *testing.T) {
	t.Parallel()
	directory := t.TempDir()
	config, weights := filepath.Join(directory, "config.json"), filepath.Join(directory, "model.safetensors")
	testcheck.NoError(t, os.WriteFile(config, []byte(`{"model_type":"un0"}`), 0o600))
	testcheck.NoError(t, safetensors.Save(weights, map[string][]float32{"w": {1, 2}}, map[string][]int{"w": {2}}, nil))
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
	file := testcheck.Must(os.OpenFile(weights, os.O_RDWR, 0))(t)
	last := make([]byte, 1)
	testcheck.Must(file.ReadAt(last, info.Size()-int64(len(last))))(t)
	last[0] ^= 1
	testcheck.Must(file.WriteAt(last, info.Size()-int64(len(last))))(t)
	testcheck.NoError(t, file.Close())
	testcheck.NoError(t, os.Chtimes(weights, info.ModTime(), info.ModTime()))
	for name, inventory := range inventories {
		if again := testcheck.Must(inventory())(t).Manifest.ID; again != named[name] {
			t.Errorf("%s read again weights of the size and time they were read under: %s, then %s", name, named[name], again)
		}
	}
	moved := info.ModTime().Add(time.Second)
	testcheck.NoError(t, os.Chtimes(weights, moved, moved))
	for name, inventory := range inventories {
		if changed := testcheck.Must(inventory())(t).Manifest.ID; changed == named[name] {
			t.Errorf("%s named weights whose time moved as the model they had been read as, %s", name, changed)
		}
	}
}
