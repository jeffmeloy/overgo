//go:build cudatest

package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"os"
	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/overgodb"
	"overgo/internal/peft"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
	"path/filepath"
	"testing"
)

// TestMOSSRoute trains a compact checkpoint's adapter from captioned pictures
// through the whole route: the frozen path once, steps that descend, a
// checkpoint, a PEFT adapter whose up factors moved, and a served directory
// whose transformer differs from its base and whose other components are the
// base's. A cancelled run publishes nothing and releases the device.
func TestMOSSRoute(t *testing.T) {
	root, manifest := mossRouteFixture(t)
	dataBase := filepath.Dir(filepath.Dir(root))
	checkpoints, models := filepath.Join(dataBase, "checkpoints"), filepath.Join(dataBase, "models")
	for _, dir := range []string{checkpoints, models} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
	store, out, adapterOut, served := filepath.Join(dataBase, "overgodb-store"), filepath.Join(checkpoints, "checkpoint"), filepath.Join(checkpoints, "adapter"), filepath.Join(models, "served")
	testcheck.NoError(t, testcheck.Must(overgodb.Create(store))(t).Close())
	t.Setenv(dataroot.Env, dataBase)
	_, identity, err := trainingworkflow.PictureManifest(manifest)
	testcheck.NoError(t, err)
	arguments := []string{"moss", "-model", root, "-pictures", manifest, "-size", fmt.Sprint(mossRouteSize), "-rank", "2", "-alpha", "2", "-steps", "6", "-out", out, "-adapter", adapterOut, "-served", served}
	heldout, report := filepath.Join(filepath.Dir(manifest), "heldout.tsv"), filepath.Join(checkpoints, "heldout.json")
	testcheck.NoError(t, os.WriteFile(heldout, []byte("held-0.png\ta red square\n"), 0o600))
	// The held-out picture is another red square, its gradient running the other way, which no trained picture is: a
	// trained one with a byte appended had stood here and passed, the refusal reading files' bytes (SQA-506).
	held := image.NewRGBA(image.Rect(0, 0, mossRouteSize, mossRouteSize))
	for y := range mossRouteSize {
		for x := range mossRouteSize {
			held.SetRGBA(x, y, color.RGBA{240, uint8(4 * (mossRouteSize - 1 - x)), uint8(4 * (mossRouteSize - 1 - y)), 255})
		}
	}
	var encoded bytes.Buffer
	testcheck.NoError(t, png.Encode(&encoded, held))
	testcheck.NoError(t, os.WriteFile(filepath.Join(filepath.Dir(manifest), "held-0.png"), encoded.Bytes(), 0o600))
	arguments = append(arguments, "-heldout", heldout, "-report", report)
	testcheck.NoError(t, runRoute(t.Context(), arguments))
	checkpoint := testcheck.Must(trainingprogram.ReadCheckpoint(out))(t)
	if want := testcheck.Must(artifact.IdentifyBytes(artifact.KindDataset, identity))(t); checkpoint.Dataset != want {
		t.Fatalf("checkpoint names dataset %s, want the manifest and pictures %s", checkpoint.Dataset, want)
	}
	adapter := testcheck.Must(peft.Load(adapterOut))(t)
	if len(adapter.Modules) == 0 {
		t.Fatal("the adapter holds no modules")
	}
	moved := false
	for _, module := range adapter.Modules {
		for _, value := range module.Up {
			moved = moved || value != 0
		}
	}
	if !moved {
		t.Fatal("training moved no up factor")
	}
	base := testcheck.Must(safetensors.OpenSource(filepath.Join(root, "transformer")))(t)
	defer base.Close()
	trained := testcheck.Must(safetensors.OpenSource(filepath.Join(served, "transformer")))(t)
	defer trained.Close()
	changed, kept := 0, 0
	for name, tensor := range base.Tensors {
		before := testcheck.Must(safetensors.ReadF32(tensor))(t)
		after := testcheck.Must(safetensors.ReadF32(trained.Tensors[name]))(t)
		same := len(before) == len(after)
		for index := 0; same && index < len(before); index++ {
			same = before[index] == after[index]
		}
		if same {
			kept++
		} else {
			changed++
		}
	}
	if changed == 0 || changed > len(adapter.Modules) || kept == 0 {
		t.Fatalf("%d tensors changed and %d kept, with %d modules", changed, kept, len(adapter.Modules))
	}
	if _, err := latentimage.ResolveProfile(served); err != nil {
		t.Fatal("the served directory does not resolve as the base does:", err)
	}
	if _, err := os.Stat(filepath.Join(out, trainingprogram.CheckpointWeights)); err != nil {
		t.Fatal("the checkpoint holds no factors:", err)
	}
	var reading mossHeldout
	testcheck.NoError(t, jsonfile.Decode(report, &reading))
	if len(reading.Base) != 1 || len(reading.Trained) != 1 || !(reading.Base[0] > 0) || reading.Base[0] == reading.Trained[0] {
		t.Fatalf("held-out reading %+v", reading)
	}
	t.Run("cancelled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		out := filepath.Join(checkpoints, "cancelled")
		cancelled := append([]string{}, arguments[:len(arguments)-10]...)
		cancelled = append(cancelled, "-out", out)
		if err := runRoute(ctx, cancelled); !errors.Is(err, context.Canceled) {
			t.Fatal("cancellation lost", err)
		}
		if _, err := os.Stat(out); err == nil {
			t.Fatal("a cancelled run published")
		}
	})
}
