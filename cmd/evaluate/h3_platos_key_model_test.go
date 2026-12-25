//go:build modeltest

package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/bits"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestMiniMaxH3PlatosKeyEncoder holds the Plato's Key encoder to ComfyUI-H3-Text-Encoders 8a38d362's recording of the
// same Qwen3.5-4B with the same key, called as BookStudio v14's graph calls it (experiments/h3-video/platos-key,
// golden.py beside it), on its two text prompts a and c. The rows' tokens, the donor's tokens, the donor token each row
// reads, the tags, the embedding and row 0 (the sink) are the recording's bits, and the map of the node's own states is
// within one F32 rounding per level of its sum. Each deeper state and the map's rows are held to the node's own output
// by their pooled distance from it, against that of each of the recording's two other arithmetics: math attention, and
// math attention with every product's sum kept in F32.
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
	files := latentimage.H3PlatosKeyFiles{
		Donor:     testutil.ModelArtifactDir(t, "Qwen3.5-4B"),
		Key:       filepath.Join(bookstudio, "text_encoders", "minimax_h3_32b_pk_lora_vision_qwen3.5_4b.safetensors"),
		Sink:      filepath.Join(bookstudio, "nodes", "ComfyUI-H3-Text-Encoders", "keys", "h3_qwen32b_token0_sink.safetensors"),
		Tokenizer: filepath.Join(bookstudio, "tokenizers", "qwen25_tokenizer"),
	}
	// Each file the encoder reads is one the recorder hashed; the donor's weights are held by the states they give.
	read := map[string]string{"key": files.Key, "pack/keys/h3_qwen32b_token0_sink.safetensors": files.Sink}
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
	for _, p := range []string{"a", "c"} {
		if !slices.Equal(record.Dispatch[p+".math"], []string{"aten::_scaled_dot_product_attention_math", "aten::scaled_dot_product_attention"}) ||
			!slices.Equal(record.Dispatch[p+".default"], []string{"aten::_scaled_dot_product_flash_attention", "aten::scaled_dot_product_attention"}) {
			t.Fatalf("prompt %s changed its attention kernels", p)
		}
		begin := time.Now()
		got := testcheck.Must(key.Encode(t.Context(), record.Prompts[p]))(t)
		t.Logf("prompt %s: %d rows from %d donor tokens in %s, card peak %d bytes", p, len(got.Rows), len(got.Donor), time.Since(begin), got.CardPeak)
		as := func(v []int32) []int {
			out := make([]int, len(v))
			for i, x := range v {
				out[i] = int(x)
			}
			return out
		}
		if !slices.Equal(as(got.Rows), ints(p+".rows")) || !slices.Equal(as(got.Donor), ints(p+".donor")) || !slices.Equal(got.Last, ints(p+".last")) || !slices.Equal(as(got.Tags), ints(p+".tags")) {
			t.Fatalf("prompt %s: tokens, donor tokens, the token each row reads or tags differ", p)
		}
		var states [][]float32
		for k := range got.Taps {
			states = append(states, floats(fmt.Sprintf("%s.default.tap.%d", p, k)))
		}
		mapped, conditioning := floats(p+".default.mapped"), floats(p+".default.conditioning")
		if !slices.Equal(got.Taps[0], states[0]) || !slices.Equal(got.Hidden[:target], conditioning[:target]) {
			t.Fatalf("prompt %s: the embedding or row 0 differs", p)
		}
		// Two independent arithmetics, each as far from the default as a sibling, compose to root two of it.
		for k, native := range slices.Concat(got.Taps[1:], [][]float32{got.Mapped}) {
			name := fmt.Sprintf("tap.%d", k+1)
			if k+1 == len(got.Taps) {
				name = "mapped"
			}
			for _, other := range []string{"math", "exact"} {
				shotApart(t, fmt.Sprintf("prompt %s %s against %s", p, name, other), native, floats(p+".default."+name), floats(p+"."+other+"."+name), math.Sqrt2)
			}
		}
		own, worst := testcheck.Must(key.Map(states, got.Last))(t), 0.0
		for i := 0; i < len(mapped); i += target {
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
