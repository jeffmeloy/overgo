//go:build modeltest

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataroot"
	"overgo/internal/hfbpe"
	"overgo/internal/modelrecipe"
	"overgo/internal/parity"
	"overgo/internal/pytorchzip"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// The upstream recorder repeats each case and compares every ID and byte
// before writing its index. Reconstruct the prompts, source channels and
// all eight Euler updates independently from the original files here.
func TestACEStepReferenceCapturePresent(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	model := roots.ResolveModelPath("Ace-Step1.5")
	base := roots.References("ace-step-2e59c9d0")
	dir := filepath.Join(base, "bf16")
	readPinned := func(path, sha string) []byte {
		t.Helper()
		raw := testcheck.Must(os.ReadFile(path))(t)
		if artifact.SHA256Hex(raw) != sha {
			t.Fatal("changed reference", path)
		}
		return raw
	}
	var ref struct {
		Source, Device, CUDA, Torch, Recorder string
		Load                                  float64
		Inputs                                map[string]string
		Runs                                  []struct {
			Name, Blueprint, LM, Text, Lyric string
			Seed, Peak                       int64
			Wall, RepeatWall                 float64
			LMIDs, TextIDs, LyricIDs, Codes  []int
			Steps                            []float32
			Tensors                          map[string]parity.Tensor
		}
	}
	testcheck.NoError(t, strictjson.DecodeBytes(readPinned(filepath.Join(dir, "capture.json"), "b8b9c653f97ba83aea300f438666197bf8c137e33fc01972fbe957857d610a92"), &ref))
	if ref.Source != "2e59c9d00d62c86ddb3d3b779203a20663f001f7" || ref.Device != "NVIDIA GeForce RTX 4090 D" || ref.Torch != "2.10.0+cu128" || ref.CUDA != "12.8" || ref.Load <= 0 || len(ref.Runs) != 2 {
		t.Fatal("unexpected ACE-Step reference build")
	}
	readPinned(filepath.Join(dir, "recorder.py"), ref.Recorder)
	for file, sha := range ref.Inputs {
		if !filepath.IsLocal(file) {
			t.Fatal("invalid input path", file)
		}
		readPinned(filepath.Join(base, file), sha)
	}
	inv := testcheck.Must(modelrecipe.ACEStepInventory(t.Context(), model, nil))(t)
	t.Logf("model %s, upstream %s, %s, load %.3fs", inv.Manifest.ID, ref.Source, ref.Device, ref.Load)
	lm := testcheck.Must(hfbpe.Load(filepath.Join(model, "acestep-5Hz-lm-1.7B")))(t)
	text := testcheck.Must(hfbpe.Load(filepath.Join(model, "Qwen3-Embedding-0.6B")))(t)
	source := filepath.Join(model, "acestep-v15-turbo", "silence_latent.pt")
	catalog := testcheck.Must(pytorchzip.ReadCatalog(source))(t)
	bindings := testcheck.Must(pytorchzip.CompileBindings(catalog.Tensors, []string{"tensor"}))(t)
	reader := testcheck.Must(pytorchzip.Open(source))(t)
	defer func() { testcheck.NoError(t, reader.Close()) }()
	silence := testcheck.Must(reader.ReadBinding(bindings[0]))(t)
	if !slices.Equal(bindings[0].Meta.Shape, []int64{1, 64, 15000}) {
		t.Fatal("wrong silence layout")
	}
	for i, r := range ref.Runs {
		t.Run(r.Name, func(t *testing.T) {
			if r.Name != [2]string{"vocal", "instrumental"}[i] || r.Seed != [2]int64{18277, 40219}[i] || r.Peak <= 0 || r.Wall <= 0 || r.RepeatWall <= 0 || !strings.HasSuffix(r.LM, "<think>\n"+r.Blueprint+"\n</think>\n\n") || !strings.Contains(r.Text, "duration: 30 seconds") || strings.Contains(r.Lyric, "[Instrumental]") != (i == 1) {
				t.Fatal("wrong case or blueprint")
			}
			for _, p := range []struct {
				tok    *hfbpe.Tokenizer
				prompt string
				ids    []int
			}{{lm, r.LM, r.LMIDs}, {text, r.Text, r.TextIDs}, {text, r.Lyric, r.LyricIDs}} {
				got := testcheck.Must(p.tok.Encode(p.prompt))(t)
				if len(got) == 0 || !slices.Equal(got, p.ids) {
					t.Fatal("different tokenization", p.prompt, got, p.ids)
				}
			}
			const frames, channels, samples = 30 * 25, 64, 30 * 48000
			if len(r.Codes) != 30*5 || len(r.Steps) != 8 {
				t.Fatal("wrong duration or Turbo step count")
			}
			for _, code := range r.Codes {
				id, ok := lm.SpecialID(fmt.Sprintf("<|audio_code_%d|>", code))
				if !ok || code < 0 || code >= 64000 || id != 151669+code {
					t.Fatal("invalid semantic code", code)
				}
			}
			load := func(name string, shape ...int) []float32 {
				t.Helper()
				pin := r.Tensors[name]
				if !slices.Equal(shape, pin.Shape) {
					t.Fatal(name, pin.Shape, shape)
				}
				delete(r.Tensors, name)
				values := testcheck.Must(pin.Load(dir, r.Name+"-"+name+".f32"))(t)
				if !checked.AllFinite32(values) {
					t.Fatal("non-finite", name)
				}
				return values
			}
			load("caption", 1, len(r.TextIDs), 1024)
			wantLyrics := testcheck.Must(safetensors.ReadTensorRowsF32(filepath.Join(model, "Qwen3-Embedding-0.6B"), "embed_tokens.weight", 1024, r.LyricIDs))(t)
			if !slices.Equal(load("lyric", 1, len(r.LyricIDs), 1024), wantLyrics) {
				t.Fatal("lyric embedding differs from the requested token rows")
			}
			leaders := load("leaders", len(r.Codes), 2)
			for j := range r.Codes {
				if leaders[2*j] < leaders[2*j+1] {
					t.Fatal("unordered code leaders", j)
				}
			}
			rows := len(r.TextIDs) + len(r.LyricIDs) + 1
			load("condition", 1, rows, 2048)
			for _, v := range load("mask", 1, rows) {
				if v != 1 {
					t.Fatal("masked conditioning row")
				}
			}
			hints := load("hints", 1, frames, channels)
			context := load("context", 1, frames, 2*channels)
			for j, h := range hints {
				frame, ch := j/channels, j%channels
				if i == 1 {
					h = dtype.RoundBF16(silence[ch*15000+frame])
				}
				pos := frame*2*channels + ch
				if context[pos] != h || context[pos+channels] != 1 {
					t.Fatal("wrong source or chunk mask", frame, ch)
				}
			}
			x := load("x0", 1, frames, channels)
			for step, at := range r.Steps {
				// Shift 3 maps u to 3u/(1+2u). Upstream rounds the time grid,
				// step size, product and difference separately to BF16.
				u := float32(8-step) / 8
				if at != dtype.RoundBF16(3*u/(1+2*u)) {
					t.Fatal("wrong time", step, at)
				}
				v := load(fmt.Sprintf("v%d", step), 1, frames, channels)
				next, name := float32(0), "final"
				if step+1 < len(r.Steps) {
					next, name = r.Steps[step+1], fmt.Sprintf("x%d", step+1)
				}
				y := load(name, 1, frames, channels)
				dt := dtype.RoundBF16(at - next)
				for k, a := range x {
					want := dtype.RoundBF16(a - dtype.RoundBF16(v[k]*dt))
					if y[k] != want {
						t.Fatal("Euler mismatch", step, k, y[k], want)
					}
				}
				x = y
			}
			pcm := load("pcm", 1, 2, samples)
			left, right := pcm[:samples], pcm[samples:]
			if len(r.Tensors) != 0 || slices.Equal(left, right) || slices.Min(left) == slices.Max(left) || slices.Min(right) == slices.Max(right) {
				t.Fatal("incomplete stereo reference or unused tensors")
			}
			t.Logf("codes %d, frames %d, stereo samples %d, peak %d bytes, %.3fs repeat %.3fs", len(r.Codes), frames, samples, r.Peak, r.Wall, r.RepeatWall)
		})
	}
}
