//go:build modeltest

package parity

import (
	"encoding/json"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

func TestDoryCaptureAssets(t *testing.T) {
	x, dims := readDoryCapture(t)
	dir := testcheck.Must(dataroot.Resolve())(t).References("dory2-c7a20095")
	for name, digest := range x.Recorder {
		testcheck.Must(fixtureBytes(filepath.Join(dir, name), digest))(t)
	}
	load := func(digest string, shape ...int) []float32 {
		t.Helper()
		v := testcheck.Must((Tensor{Shape: shape, Sha256: digest}).Load(dir, digest+".f32"))(t)
		if !checked.AllFinite32(v) {
			t.Fatalf("nonfinite tensor %s", digest)
		}
		return v
	}
	build := artifact.SHA256Hex(testcheck.Must(json.Marshal(x.Build))(t))
	for _, p := range x.Prompts {
		for _, r := range p.Runs {
			for _, digest := range []string{r.Input, r.Output, r.Block} {
				load(digest, len(p.IDs), dims.Hidden)
			}
			for pass := range r.Loops {
				load(r.Conditioning[pass], dims.Width)
				load(r.State[pass], len(p.IDs), dims.Hidden)
			}
			for _, f := range r.Forced {
				logits := load(f.SHA, x.Tokens, dims.Vocab)
				for row, id := range f.Argmax {
					values := logits[row*dims.Vocab : (row+1)*dims.Vocab]
					if slices.Index(values, slices.Max(values)) != id {
						t.Fatalf("%s: wrong argmax at %d loops on path %d row %d", p.Name, r.Loops, f.Path, row)
					}
				}
				if f.Path != r.Loops || r.Debug == "" {
					continue
				}
				root := filepath.Join(dir, r.Debug)
				path := filepath.Join(root, "host.json")
				testcheck.Must(fixtureBytes(path, r.Debug))(t)
				h := testcheck.Must(readRecord(path, x.Model))(t)
				if h.Build != build || h.Hardware != "host" || h.TemplateDate != x.Date || h.Prompt != p.Prompt ||
					!slices.Equal(h.TokenIDs, p.IDs) || len(h.Stages) != 1 || h.Stages[0].Name != "logits" {
					t.Fatalf("%s: wrong CLI record", p.Name)
				}
				stage := h.Stages[0]
				cmp := StageComparison{Name: stage.Name, Bound: Bound{Bits: true}}
				testcheck.NoError(t, cmp.Add(testcheck.Must(stage.Load(root, stage.Asset))(t), logits[:dims.Vocab]))
				if cmp.Outside != 0 {
					t.Fatalf("%s %s at %d loops: %s", p.Name, r.Cache, r.Loops, cmp)
				}
			}
		}
	}
}
