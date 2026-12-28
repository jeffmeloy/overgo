//go:build modeltest

package inference

import (
	"bytes"
	"encoding/json"
	"image/png"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"overgo/internal/media"
	"overgo/internal/modelapi"
	"overgo/internal/projector"
	"overgo/internal/roundoff"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// Keep token IDs fixed across a media substitution. A cache keyed by
// the placeholder tokens alone will incorrectly reuse the first answer.
func TestGemmaE4BMediaOnCard(t *testing.T) {
	ctx := t.Context()
	runner, path, profile, _ := openE4BMedia(t)
	open := func(cuda bool) modelapi.ProjectorSession {
		s := testcheck.Must(projector.OpenSession(ctx, path, projector.OpenOptions{CUDA: cuda, MediaPreprocess: &profile}))(t)
		t.Cleanup(func() { testcheck.NoError(t, s.Close()) })
		return s
	}
	host, card := open(false), open(true)
	read := func(t *testing.T, name string) []byte {
		return testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/"+name)))(t)
	}
	project := func(t *testing.T, build func(modelapi.ProjectorSession) modelapi.MultimodalPrompt) modelapi.MultimodalPrompt {
		t.Helper()
		testcheck.Must(card.DeviceMemoryStats(true))(t)
		start := time.Now()
		got := build(card)
		wall := time.Since(start)
		mem := testcheck.Must(card.DeviceMemoryStats(false))(t)
		if mem.PeakBytes == 0 || mem.CurrentBytes == 0 {
			t.Fatal("no device tower")
		}
		t.Logf("device projection %s peak %d bytes", wall, mem.PeakBytes)
		return got
	}
	t.Run("image", func(t *testing.T) {
		// Reuse the independent vision probes from adaptiveparity. A full
		// host tower comparison takes minutes per picture.
		var ref struct {
			Rows [][]float64 `json:"soft_tokens"`
		}
		testcheck.NoError(t, json.Unmarshal(read(t, "e4b_vision/g_vision_f32.json"), &ref))
		var initial modelapi.MultimodalPrompt
		for i, name := range []string{"e4b_vision/gemma4_mm_image.png", "e4b_protocol/flipped.png"} {
			picture := testcheck.Must(png.Decode(bytes.NewReader(read(t, name))))(t)
			got := project(t, func(s modelapi.ProjectorSession) modelapi.MultimodalPrompt {
				return testcheck.Must(s.BuildImagePrompt(ctx, runner, picture, "", "What is in this image? One word.", false))(t)
			})
			if i == 0 {
				if len(ref.Rows) != 4 || got.EmbeddingWidth < 8 || len(got.Embeddings) < 4*got.EmbeddingWidth {
					t.Fatal("missing vision probes")
				}
				for row, values := range ref.Rows {
					if len(values) != 8 {
						t.Fatal("missing vision channels")
					}
					for col, want := range values {
						checkE4BValue(t, got.Embeddings, row*got.EmbeddingWidth+col, want)
					}
				}
			}
			checkE4BRead(t, runner, initial, got)
			initial = got
		}
	})
	t.Run("audio", func(t *testing.T) {
		audio, _, err := media.DecodeAudio(ctx, read(t, "e4b_protocol/audio.wav"), 16000*8)
		testcheck.NoError(t, err)
		if audio.Format.SampleRate != 16000 || audio.Format.Channels != 1 {
			t.Fatal("expected 16 kHz speech")
		}
		var initial modelapi.MultimodalPrompt
		mid := len(audio.Samples) / 2
		for i := range 2 {
			build := func(s modelapi.ProjectorSession) modelapi.MultimodalPrompt {
				return testcheck.Must(s.BuildAudioPrompt(ctx, runner, audio.Samples[i*mid:][:mid], "", "Transcribe the speech exactly. Return only the transcript."))(t)
			}
			got := project(t, build)
			start := time.Now()
			want := build(host)
			t.Logf("host projection %s agreement %.3f dB", time.Since(start), testcheck.Must(testutil.LatentDecibels(got.Embeddings, want.Embeddings))(t))
			if !slices.Equal(got.TokenIDs, want.TokenIDs) || !slices.Equal(got.EmbeddingTokenIndices, want.EmbeddingTokenIndices) {
				t.Fatal("different audio prompt layout")
			}
			for j, value := range want.Embeddings {
				checkE4BValue(t, got.Embeddings, j, float64(value))
			}
			checkE4BRead(t, runner, initial, got)
			initial = got
		}
	})
}

// Use the same mixed relative error as the adaptive probes. Require each
// difference to fit one rounding to the BF16 projector's weight precision.
func checkE4BValue(t *testing.T, got []float32, index int, want float64) {
	if delta := math.Abs(float64(got[index])-want) / (1 + math.Abs(want)); !(delta <= roundoff.BF16) {
		t.Fatalf("embedding %d relative error %g", index, delta)
	}
}

func checkE4BRead(t *testing.T, runner *Runner, initial, got modelapi.MultimodalPrompt) {
	t.Helper()
	if initial.TokenIDs != nil && (!slices.Equal(initial.TokenIDs, got.TokenIDs) || slices.Equal(initial.Embeddings, got.Embeddings)) {
		t.Fatal("expected different media at the same token IDs")
	}
	ctx := t.Context()
	ids, inputs, err := modelapi.CompileProjectedInputs(got, runner.spec.EmbeddingLength)
	testcheck.NoError(t, err)
	options := func() modelapi.GenerateOptions {
		return modelapi.GenerateOptions{
			PromptTokenIDs: ids, ProjectedInputs: &inputs,
			Sampler:      testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t),
			DeviceGreedy: true, MaxNewTokens: 4, ContinueAfterEOG: true,
		}
	}
	generate := func(cache bool, hit int) []tokenizer.TokenID {
		t.Helper()
		var prefill modelapi.PromptEvaluation
		start := time.Now()
		opts := options()
		opts.CachePrompt = cache
		opts.OnPromptEvaluated = func(p modelapi.PromptEvaluation) { prefill = p }
		out, _, err := runner.Generate(ctx, "", opts)
		testcheck.NoError(t, err)
		t.Logf("cache %t rows %d/%d elapsed %s peak %d bytes", cache, prefill.Cached, prefill.Tokens, time.Since(start), testcheck.Must(runner.DeviceMemoryStats())(t).PeakBytes)
		if prefill.Tokens != len(ids) || prefill.Cached != hit || len(out) != len(ids)+4 {
			t.Fatal("unexpected projected prompt reuse or answer length")
		}
		if cache && (len(runner.held.promptCaches) == 0 || runner.held.promptCaches[0].Device == nil || !runner.held.promptCaches[0].HasProjection) {
			t.Fatal("projected prompt did not retain a device cache")
		}
		return slices.Clone(out[len(ids):])
	}
	// Compare with the original fallback on the same projected rows.
	h := heldForTest(runner)
	start := time.Now()
	hidden, kv, err := h.forwardCachedWithProjectedInputsLocked(ctx, ids, nil, inputs)
	testcheck.NoError(t, err)
	reference, _, _, err := h.generateCachedHost(ctx, slices.Clone(ids), hidden, kv, options(), false, 0, 0)
	testcheck.NoError(t, err)
	t.Logf("fallback %s", time.Since(start))
	first := generate(true, 0)
	boundary := int(got.EmbeddingTokenIndices[len(got.EmbeddingTokenIndices)-1]) + 1
	entry := runner.held.promptCaches[0]
	if len(entry.Boundaries) != 1 {
		t.Fatal("expected one media boundary")
	}
	prefix, full := entry.Boundaries[0], entry.Device
	if int(prefix.Tokens) != boundary || int(full.Tokens) != len(ids) || prefix.storage != full.storage ||
		prefix.Selection.Pointer != 0 || len(prefix.Logits) != 0 || prefix.owner != nil {
		t.Fatal("media boundary must share the prompt storage without retaining a second prediction")
	}
	for i := range full.Keys {
		if prefix.Keys[i].Pointer != full.Keys[i].Pointer || prefix.Values[i].Pointer != full.Values[i].Pointer ||
			prefix.Keys[i].Shape == full.Keys[i].Shape || prefix.Values[i].Shape == full.Values[i].Shape {
			t.Fatalf("layer %d did not retain independent views of the shared rows", i)
		}
	}
	repeat := generate(true, len(ids))
	cold := generate(false, 0)
	if !slices.Equal(reference[len(ids):], cold) {
		t.Errorf("fallback %v device %v", reference[len(ids):], cold)
	}
	if !slices.Equal(first, cold) || !slices.Equal(repeat, cold) {
		t.Fatal("cache changed greedy answer", first, repeat, cold)
	}
	// Extend the question without touching the media. Only the rows
	// through the last projected token may be shared across suffixes.
	ids = append(slices.Clone(ids), testcheck.Must(runner.TokenizeText("I see", false, false))(t)...)
	changed := generate(true, boundary)
	if uncached := generate(false, 0); !slices.Equal(changed, uncached) {
		t.Fatal("media boundary changed the answer", changed, uncached)
	}
}
