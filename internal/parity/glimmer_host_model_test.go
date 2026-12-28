//go:build modeltest

package parity

import (
	"bytes"
	"fmt"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/checked"
	"overgo/internal/dataroot"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

func TestGlimmerHostAssets(t *testing.T) {
	x := readGlimmerHost(t)
	dir := testcheck.Must(dataroot.Resolve())(t).References("muse-glimmer", "b13584-host")
	read := func(name, digest string) []byte {
		t.Helper()
		return testcheck.Must(fixtureBytes(filepath.Join(dir, name), digest))(t)
	}
	for file, digest := range x.Recorder {
		read(file, digest)
	}
	gpu := readGlimmerCapture(t)
	device := testcheck.Must(dataroot.Resolve())(t).References("muse-glimmer", "b13584-cuda")
	for file, digest := range gpu.Recorder {
		testcheck.Must(fixtureBytes(filepath.Join(device, file), digest))(t)
	}
	load := func(sha string, shape ...int) []float32 {
		t.Helper()
		values := testcheck.Must((Tensor{Shape: shape, Sha256: sha}).Load(device, sha+".f32"))(t)
		if !checked.AllFinite32(values) {
			t.Fatalf("nonfinite capture %s", sha)
		}
		return values
	}
	for i, p := range x.Prompts {
		prompt := read(p.Name+".txt", p.Rendered)
		var ids []int
		testcheck.NoError(t, strictjson.DecodeBytes(read(p.Name+".json", p.IDs), &ids))
		if len(ids) != p.Tokens || ids[0] != 200000 || !bytes.Contains(prompt, []byte(fmt.Sprintf("Reasoning strength: %d.", p.Strength))) ||
			!bytes.Contains(prompt, []byte("Current date: "+x.Date+".")) || !bytes.HasSuffix(prompt, []byte("<|start|>assistant")) {
			t.Fatalf("wrong template or token sequence for %s", p.Name)
		}
		run := gpu.Prompts[i]
		if run.Rounds[0].Anchor != ids[len(ids)-1] {
			t.Fatalf("%s: draft starts with the wrong token", p.Name)
		}
		// Every input row (including the last prompt token), followed by
		// the greedy tokens except the last, which was never decoded.
		load(run.Inputs, len(ids)+len(run.Greedy)-1, len(gpu.Layers), 6656)
		logits := load(run.Logits, len(run.Greedy), gpu.Vocab)
		for row, want := range run.Greedy {
			scores := logits[row*gpu.Vocab:][:gpu.Vocab]
			if slices.Index(scores, slices.Max(scores)) != want {
				t.Fatalf("%s: argmax mismatch at token %d", p.Name, row)
			}
		}
	}
	for i, pic := range x.Images {
		if len(read(pic.Name+".rgb", pic.RGB)) != pic.Width*pic.Height*3 {
			t.Fatal(pic.Name + ": wrong input dimensions")
		}
		v := testcheck.Must(pic.Embedding.Load(dir, pic.Embedding.Sha256+".f32"))(t)
		img := gpu.Images[i]
		if delta := testcheck.MaxAbsDiff(v, load(img.Embedding, pic.Embedding.Shape...)); delta != img.MaxError {
			t.Fatalf("%s: measured projector difference %g, recorded %g", pic.Name, delta, img.MaxError)
		}
	}
}
