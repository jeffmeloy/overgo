//go:build modeltest

package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"io"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/latentvideo"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestMiniMaxH3PlatosKeyEncoder holds the Plato's Key encoder to ComfyUI-H3-Text-Encoders 8a38d362's recording of the
// same Qwen3.5-4B with the same key, called as BookStudio v14's graph calls it (experiments/h3-video/platos-key,
// golden.py beside it), on its two text prompts a and c and its Ref2VA prompt b, two pictures and an audio label at
// 960x544. The rows' tokens, the donor's tokens, the donor token each row reads, the tags, b's positions, the embedding
// of every token and row 0 (the sink) are the recording's bits, and the maps of the node's own states are within one F32
// rounding per level of their sum. A text prompt's deeper states and mapped rows, and b's vision tower rows and whole
// conditioning, are held to the node's own output by their pooled distance from it, against that of each of the
// recording's two other arithmetics: math attention, and math attention with every product's sum kept in F32.
func TestMiniMaxH3PlatosKeyEncoder(t *testing.T) {
	const width, target = 2560, 5120
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "platos-key")
	pinShotFixtures(t, map[string]string{
		filepath.Join(dir, "golden.py"):        "96257e8327feeda05b5227fdf428101e5a678d7bb020bcdc794d1ef93aaf4188",
		filepath.Join(dir, "pk4b.safetensors"): "4dd55788860109923676bfd0c211693ade901c7fe235402302c305ebf292600b",
	})
	recording := testcheck.Must(safetensors.OpenFile(filepath.Join(dir, "pk4b.safetensors")))(t)
	t.Cleanup(func() { testcheck.NoError(t, recording.Close()) })
	var record struct {
		Width    int
		Height   int
		Prompts  map[string]string
		Dispatch map[string][]string
		SHA256   map[string]string `json:"sha256"`
		Repeat   bool              `json:"exact_repeat_equal"`
	}
	for _, m := range recording.Metadata {
		testcheck.NoError(t, json.Unmarshal([]byte(m["record"]), &record))
	}
	floats := func(name string) []float32 {
		return testcheck.Must(safetensors.ReadF32(recording.Tensors[name]))(t)
	}
	ints := func(name string) []int {
		raw := testcheck.Must(io.ReadAll(recording.Tensors[name].Reader()))(t)
		values := make([]int, len(raw)/4)
		for i := range values {
			values[i] = int(int32(binary.LittleEndian.Uint32(raw[4*i:])))
		}
		return values
	}
	bookstudio := roots.References("bookstudio")
	files := latentimage.H3PlatosKeyFileset(bookstudio)
	// Each file the encoder reads is one the recorder hashed; the donor's weights are held by the states they give.
	stills := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-still")
	read := map[string]string{"key": files.Key, "pack/keys/h3_qwen32b_token0_sink.safetensors": files.Sink,
		"picture1": filepath.Join(stills, "red", "output.png"), "picture2": filepath.Join(stills, "separate-seed", "output.png")}
	for name := range record.SHA256 {
		if file, held := strings.CutPrefix(name, "donor/"); held && !strings.HasSuffix(file, ".safetensors") {
			read[name] = filepath.Join(files.Donor, file)
		} else if file, held := strings.CutPrefix(name, "qwen25_tokenizer/"); held {
			read[name] = filepath.Join(files.Tokenizer, file)
		}
	}
	for name, path := range read {
		if got := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex(); got != record.SHA256[name] {
			t.Fatalf("%s is not the file the recorder read", name)
		}
	}
	if !record.Repeat {
		t.Fatal("the recording did not repeat its exact states bit for bit")
	}
	key := testcheck.Must(latentimage.OpenH3PlatosKey(files))(t)
	t.Cleanup(func() { testcheck.NoError(t, key.Close()) })
	// The map's bound: one F32 rounding per level of its balanced 15,360-term sum, plus centering, product and the
	// target mean (TestPublishedPlatoKeysMatchReferenceConditioning).
	limit := roundoff.F32Epsilon * float64(bits.Len(6*width-1)+3)
	var pictures []image.Image
	for _, name := range []string{"picture1", "picture2"} {
		pictures = append(pictures, testcheck.Must(png.Decode(bytes.NewReader(testcheck.Must(os.ReadFile(read[name]))(t))))(t))
	}
	as := func(v []int32) []int {
		out := make([]int, len(v))
		for i, x := range v {
			out[i] = int(x)
		}
		return out
	}
	for _, p := range []string{"a", "c", "b"} {
		if !slices.Equal(record.Dispatch[p+".math"], []string{"aten::_scaled_dot_product_attention_math", "aten::scaled_dot_product_attention"}) ||
			!slices.Equal(record.Dispatch[p+".default"], []string{"aten::_scaled_dot_product_flash_attention", "aten::scaled_dot_product_attention"}) {
			t.Fatalf("prompt %s changed its attention kernels", p)
		}
		// b, the Ref2VA prompt, takes golden.py's pictures and one audio label, and its rows read their own donor tokens.
		request, refs, labels := latentimage.Request{Prompt: record.Prompts[p]}, []image.Image(nil), 0
		if p == "b" {
			request.Width, request.Height, refs, labels = record.Width, record.Height, pictures, 1
		}
		begin := time.Now()
		got := testcheck.Must(key.Encode(t.Context(), request, refs, labels))(t)
		t.Logf("prompt %s: %d rows from %d donor tokens in %s, card peak %d bytes", p, len(got.Rows), len(got.Donor), time.Since(begin), got.CardPeak)
		var last []int
		tags := ints(p + ".tags")
		if p == "b" {
			for i := range tags {
				last = append(last, i)
			}
			positions := ints("b.positions")
			for axis := range 3 {
				if !slices.EqualFunc(got.Positions[axis], positions[axis*len(tags):(axis+1)*len(tags)], func(a uint32, b int) bool { return int(a) == b }) {
					t.Fatalf("prompt b: axis %d's positions differ", axis)
				}
			}
		} else {
			last = ints(p + ".last")
		}
		if !slices.Equal(as(got.Rows), ints(p+".rows")) || !slices.Equal(as(got.Donor), ints(p+".donor")) || !slices.Equal(got.Last, last) || !slices.Equal(as(got.Tags), tags) {
			t.Fatalf("prompt %s: tokens, donor tokens, the token each row reads or tags differ", p)
		}
		var states [][]float32
		for k := range got.Taps {
			states = append(states, floats(fmt.Sprintf("%s.default.tap.%d", p, k)))
		}
		mapped, conditioning := floats(p+".default.mapped"), floats(p+".default.conditioning")
		// A picture's rows between its vision start and end are the vision tower's, handed on at BF16 as the
		// recording's are; every other row is a token's.
		var tower []float32
		for i := range tags {
			row := got.Taps[0][i*width : (i+1)*width]
			if i > 0 && i+1 < len(tags) && tags[i-1]+tags[i]+tags[i+1] == 0 {
				tower = append(tower, row...)
				if slices.ContainsFunc(row, func(v float32) bool { return dtype.RoundBF16(v) != v }) {
					t.Fatalf("prompt %s: the tower's row %d is not at BF16", p, i)
				}
			} else if !slices.Equal(row, states[0][i*width:(i+1)*width]) {
				t.Fatalf("prompt %s: token %d's embedding differs", p, i)
			}
		}
		if !slices.Equal(got.Hidden[:target], conditioning[:target]) {
			t.Fatalf("prompt %s: row 0 differs", p)
		}
		// A shot conditioned on b through this encoder reads the rows held here.
		if p == "b" {
			path := filepath.Join(t.TempDir(), "condition.safetensors")
			prompt := latentvideo.Ref2VAPrompt{Prompt: request.Prompt, Pictures: refs, Labels: labels, PlatosKey: true}
			ids, modalities, err := latentvideo.WriteRef2VACondition(t.Context(), bookstudio, path, image.Pt(request.Width, request.Height), prompt)
			testcheck.NoError(t, err)
			written := testcheck.Must(safetensors.OpenFile(path))(t)
			hidden := testcheck.Must(safetensors.ReadF32(written.Tensors["conditioning"]))(t)
			testcheck.NoError(t, written.Close())
			if !slices.Equal(ids, got.Rows) || !slices.Equal(modalities, got.Tags) || !slices.Equal(hidden, got.Hidden) || len(written.Tensors) != 2+len(refs) {
				t.Fatal("the shot's condition differs from the encoder's rows")
			}
		}
		// Two independent arithmetics, each as far from the default as a sibling, compose to root two of it.
		natives, names := slices.Concat(got.Taps[1:], [][]float32{got.Mapped}), []string{"tap.1", "tap.2", "tap.3", "tap.4", "tap.5", "mapped"}
		if p == "b" {
			// b holds what the tower hands on and what the encoder returns.
			natives, names = [][]float32{tower, got.Hidden}, []string{"merger", "conditioning"}
		}
		for k, native := range natives {
			for _, other := range []string{"math", "exact"} {
				shotApart(t, fmt.Sprintf("prompt %s %s against %s", p, names[k], other), native, floats(p+".default."+names[k]), floats(p+"."+other+"."+names[k]), math.Sqrt2)
			}
		}
		// The node maps every row with the text map, then a picture's rows again with the vision map.
		own, worst := testcheck.Must(key.Map(states, last, got.Tags))(t), 0.0
		for i := 0; i < len(mapped); i += target {
			if tags[i/target] == 0 {
				mapped = slices.Replace(mapped, i, i+target, conditioning[i:i+target]...)
			}
			var d, n float64
			for j, v := range mapped[i : i+target] {
				e := float64(own[i+j]) - float64(v)
				d, n = d+e*e, n+float64(v)*float64(v)
			}
			worst = max(worst, math.Sqrt(d/n))
		}
		t.Logf("prompt %s: the map of the node's own states sits at most %.3g from its map, bound %.3g", p, worst, limit)
		if !(worst <= limit) {
			t.Errorf("prompt %s: the map of the node's own states sits past its bound", p)
		}
	}
}
