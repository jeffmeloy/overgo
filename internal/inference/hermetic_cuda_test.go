//go:build cudatest

package inference

import (
	"cmp"
	"context"
	"errors"
	"math"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/controlvector"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

func TestHermeticCUDAContinuousCacheParity(t *testing.T) {
	path := testutil.HermeticLlamaGGUF(t, hermeticContext)
	runner, err := openF32FixtureRunner(t, path, OpenOptions{})
	testcheck.NoError(t, err)
	defer runner.Close()
	deviceBatch := testcheck.Must(runner.NewContinuousBatch(ContinuousBatchOptions{
		MaxSequences: 2, Device: true,
	}))(t)
	defer deviceBatch.Close()
	hostBatch := testcheck.Must(runner.NewContinuousBatch(ContinuousBatchOptions{
		MaxSequences: 2,
	}))(t)
	defer hostBatch.Close()

	// A decode session is keyed by the past page it was compiled to read as
	// well as its target page, so replays happen only within one page
	// class. The replay counter is cumulative over a sequence's session
	// lineage: these nine decode steps compile at pasts 2, 3, 4, 5, 8, and
	// 9 (each a new page class) and replay at pasts 6 and 7 on the 8-token
	// page and at past 10 on the 16-token page, three replays; the
	// two-sequence cohort below then compiles at past 11 and replays at 12,
	// both on the 16-token page.
	const singleSequenceReplays = 3
	steps := [][]tokenizer.TokenID{{1, 4}, {5}, {6}, {7}, {4}, {5}, {6}, {7}, {4}, {5}}
	for step, tokens := range steps {
		device, deviceErr := deviceBatch.Step(t.Context(), []SequenceBatchInput{{ID: 1, Tokens: tokens}})
		host, hostErr := hostBatch.Step(t.Context(), []SequenceBatchInput{{ID: 1, Tokens: tokens}})
		if deviceErr != nil || hostErr != nil {
			t.Fatalf("step %d device/host errors = %v/%v", step, deviceErr, hostErr)
		}
		if len(device) != 1 || len(host) != 1 || device[0].Tokens != host[0].Tokens ||
			device[0].Position != host[0].Position || len(device[0].Logits) != len(host[0].Logits) {
			t.Fatalf("step %d states = %+v/%+v", step, device, host)
		}
		for index := range device[0].Logits {
			if delta := math.Abs(float64(device[0].Logits[index] - host[0].Logits[index])); delta > 2e-4 {
				t.Fatalf("step %d logit %d delta = %g", step, index, delta)
			}
		}
	}
	deviceBatch.mu.Lock()
	session := deviceBatch.sequences[1].device.session
	deviceBatch.mu.Unlock()
	if session == nil || session.replays != singleSequenceReplays || session.program.identity.output.mode != deviceOutputLogits {
		t.Fatalf("generic decode session = %+v", session)
	}
	beforeFailure := deviceBatch.Snapshot()
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := deviceBatch.Step(canceled, []SequenceBatchInput{{
		ID: 1, Tokens: []tokenizer.TokenID{7},
	}}); err == nil {
		t.Fatal("canceled device append succeeded")
	}
	if afterFailure := deviceBatch.Snapshot(); !reflect.DeepEqual(afterFailure, beforeFailure) {
		t.Fatalf("canceled append changed cache state: before=%+v after=%+v", beforeFailure, afterFailure)
	}
	// Sequence 2 appends the whole history of sequence 1 in one step.
	//   - both then stand at past 11, and sequence 2 holds no decode session
	if _, err := deviceBatch.Step(t.Context(), []SequenceBatchInput{
		{ID: 2, Tokens: slices.Concat(steps...)},
	}); err != nil {
		t.Fatal(err)
	}
	branched := testcheck.Must(deviceBatch.Step(t.Context(), []SequenceBatchInput{
		{ID: 1, Tokens: []tokenizer.TokenID{2}},
		{ID: 2, Tokens: []tokenizer.TokenID{3}},
	}))(t)
	if len(branched) != 2 || branched[0].Tokens != branched[1].Tokens ||
		branched[0].Position != branched[1].Position {
		t.Fatalf("cohort states = %+v", branched)
	}
	deviceBatch.mu.Lock()
	cohortSession := deviceBatch.sequences[1].device.session
	var cohortReplays uint64
	if cohortSession != nil {
		cohortReplays = cohortSession.replays
	}
	deviceBatch.mu.Unlock()
	if cohortSession == nil {
		t.Fatal("two-sequence cohort has no reusable session")
	}
	if _, err = deviceBatch.Step(t.Context(), []SequenceBatchInput{
		{ID: 1, Tokens: []tokenizer.TokenID{4}},
		{ID: 2, Tokens: []tokenizer.TokenID{5}},
	}); err != nil {
		t.Fatal(err)
	}
	deviceBatch.mu.Lock()
	first := deviceBatch.sequences[1].device
	second := deviceBatch.sequences[2].device
	deviceBatch.mu.Unlock()
	if first.session == nil || first.session != second.session || first.session != cohortSession ||
		first.session.replays != cohortReplays+1 ||
		first.sessionBranch != 0 || second.sessionBranch != 1 ||
		first.session.program.identity.branches != 2 {
		t.Fatalf("multi-branch decode sessions = %+v/%+v", first.session, second.session)
	}
}

// TestHermeticCUDADeviceCacheRoundTrip reads a prefilled device cache back to
// the host and puts it on the device again, for a dense model and for one whose
// last layers share earlier layers' KV. The read-back matches the host cache;
// save, load and upload return it bit for bit; the uploaded cache appends
// across its 8-token page with the original's logits bit for bit; and a prompt
// state saved from one runner and restored into a fresh one serves its prefix
// from the cache with the greedy tokens of an uncached run.
func TestHermeticCUDADeviceCacheRoundTrip(t *testing.T) {
	// Serial: each case holds the device for runners it opens one after another.
	prompt := []tokenizer.TokenID{1, 4, 5, 6, 7}
	appended := []tokenizer.TokenID{4, 5, 6, 7}
	const generated = 3
	for _, fixture := range []struct {
		name string
		path string
	}{
		{"llama", testutil.HermeticLlamaGGUF(t, hermeticContext)},
		{"shared-kv", testutil.HermeticGemma4SharedKVGGUF(t, sharedKVFixtureContext)},
	} {
		t.Run(fixture.name, func(t *testing.T) {
			open := func() *Runner {
				t.Helper()
				runner := testcheck.Must(openF32FixtureRunner(t, fixture.path, OpenOptions{}))(t)
				t.Cleanup(func() { _ = runner.Close() })
				return runner
			}
			runner := open()
			deviceCacheRoundTrip(t, runner, prompt, appended)

			greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
			generate := func(runner *Runner, ids []tokenizer.TokenID, evaluation *modelapi.PromptEvaluation) []tokenizer.TokenID {
				t.Helper()
				result, _, err := runner.Generate(t.Context(), "", modelapi.GenerateOptions{
					MaxNewTokens: generated, Sampler: greedy, PromptTokenIDs: ids, CachePrompt: true, ContinueAfterEOG: true,
					OnPromptEvaluated: func(measured modelapi.PromptEvaluation) { *evaluation = measured },
				})
				testcheck.NoError(t, err)
				return result
			}
			var evaluation modelapi.PromptEvaluation
			served := generate(runner, prompt, &evaluation)
			payload, count, err := runner.SavePromptState(t.Context())
			if err != nil || count != len(served)-1 {
				t.Fatalf("saved %d tokens of %v: %v", count, served, err)
			}
			restoredRunner := open()
			if restored, err := restoredRunner.RestorePromptState(t.Context(), payload); err != nil || restored != count {
				t.Fatalf("restored %d tokens, saved %d: %v", restored, count, err)
			}
			extended := slices.Concat(served[:count], appended)
			restoredIDs := generate(restoredRunner, extended, &evaluation)
			if evaluation.Cached != count {
				t.Fatalf("the restored run cached %d tokens, want %d", evaluation.Cached, count)
			}
			if freshIDs := generate(open(), extended, &evaluation); evaluation.Cached != 0 || !slices.Equal(restoredIDs, freshIDs) {
				t.Fatalf("restored run %v, uncached run %v cached %d", restoredIDs, freshIDs, evaluation.Cached)
			}
		})
	}
}

// deviceCacheRoundTrip prefills the prompt on the device and on the host, and
// holds the read-back, the saved round trip and the appends across a page.
func deviceCacheRoundTrip(t *testing.T, runner *Runner, prompt, appended []tokenizer.TokenID) {
	t.Helper()
	ctx := t.Context()
	runner.mu.Lock()
	defer runner.mu.Unlock()
	original := testcheck.Must(heldForTest(runner).forwardDeviceCachedModeLocked(ctx, deviceOutputLogits, prompt, nil, nil))(t)
	_, host, err := heldForTest(runner).forwardCachedLocked(ctx, prompt, nil)
	testcheck.NoError(t, err)
	downloaded := testcheck.Must(heldForTest(runner).downloadDeviceCache(ctx, original))(t)
	if downloaded.Tokens != host.Tokens || downloaded.Position != host.Position || len(downloaded.Layers) != len(host.Layers) {
		t.Fatalf("read-back holds %d tokens at %d in %d layers, host %d at %d in %d",
			downloaded.Tokens, downloaded.Position, len(downloaded.Layers), host.Tokens, host.Position, len(host.Layers))
	}
	for layer := range host.Layers {
		for _, pair := range [][2]reference.Value{
			{downloaded.Layers[layer].Key, host.Layers[layer].Key},
			{downloaded.Layers[layer].Value, host.Layers[layer].Value},
		} {
			if !pair[0].Shape.Equal(pair[1].Shape) || len(pair[0].Data) != len(pair[1].Data) {
				t.Fatalf("layer %d read-back shape %v, host %v", layer, pair[0].Shape.Slice(), pair[1].Shape.Slice())
			}
			for index := range pair[1].Data {
				if delta := math.Abs(float64(pair[0].Data[index] - pair[1].Data[index])); delta > 2e-4 {
					t.Fatalf("layer %d element %d read-back %g host %g", layer, index, pair[0].Data[index], pair[1].Data[index])
				}
			}
		}
	}
	saved := testcheck.Must(runner.SaveCache(downloaded))(t)
	loaded := testcheck.Must(runner.LoadCache(saved))(t)
	uploaded := testcheck.Must(heldForTest(runner).uploadDeviceCache(ctx, loaded))(t)
	capacity := uint64(cachePageCapacity(uint32(len(prompt)), runner.spec.ContextLength, runner.program.Decode.Session))
	if extent, _, _ := tensor.FinalExtent(uploaded.storage.keys[0].Shape); extent != capacity {
		t.Fatalf("uploaded key storage holds %d tokens, the page holds %d", extent, capacity)
	}
	again := testcheck.Must(heldForTest(runner).downloadDeviceCache(ctx, uploaded))(t)
	if resaved, err := runner.SaveCache(again); err != nil || !slices.Equal(resaved, saved) {
		t.Fatalf("the uploaded cache reads back other bytes: %v", err)
	}
	for step, token := range appended {
		var next [2]*deviceKVCache
		for index, past := range []*deviceKVCache{original, uploaded} {
			if next[index], err = heldForTest(runner).forwardDeviceCachedModeLocked(ctx, deviceOutputLogits, []tokenizer.TokenID{token}, past, nil); err != nil {
				t.Fatalf("append %d: %v", step, err)
			}
			_ = past.Release()
		}
		original, uploaded = next[0], next[1]
		if !slices.EqualFunc(original.Logits, uploaded.Logits, func(left, right float32) bool {
			return math.Float32bits(left) == math.Float32bits(right)
		}) || len(original.Logits) == 0 {
			t.Fatalf("append %d at %d tokens: uploaded logits %v, original %v", step, original.Tokens, uploaded.Logits, original.Logits)
		}
	}
	if original.Tokens <= uint32(capacity) {
		t.Fatalf("the appends end at %d tokens, inside the %d-token page", original.Tokens, capacity)
	}
	_ = original.Release()
	_ = uploaded.Release()
}

// TestHermeticCUDACapacityCachePageBoundary drives the capacity decode session
// across a KV-cache page boundary (page=4: boundary at pastTokens=4) and beyond,
// comparing the device append path against the proven-correct host concat path at
// every step. The steps reach pastTokens 2..7 so the session is replayed while the
// storage lives in a GROWN page (Cap=8) -- the exact condition that exposed the
// keyShape/keyCapacity off-by-one on the 12B.
func TestHermeticCUDACapacityCachePageBoundary(t *testing.T) {
	path := testutil.HermeticLlamaGGUF(t, hermeticContext)
	runner := testcheck.Must(openF32FixtureRunner(t, path, OpenOptions{}))(t)
	defer runner.Close()
	deviceBatch := testcheck.Must(runner.NewContinuousBatch(ContinuousBatchOptions{
		MaxSequences: 1, Device: true,
	}))(t)
	defer deviceBatch.Close()
	hostBatch := testcheck.Must(runner.NewContinuousBatch(ContinuousBatchOptions{
		MaxSequences: 1,
	}))(t)
	defer hostBatch.Close()

	// prefill 2 -> decode single tokens; cache.Tokens after each step = 2,3,4,5,6,7,8.
	// pastTokens=4 crosses page 0->1 (Cap 4->8); pastTokens=5,6,7 replay inside the
	// grown page -- where the stale source capacity struck.
	steps := [][]tokenizer.TokenID{{1, 4}, {5}, {6}, {7}, {4}, {5}, {6}}
	for step, tokens := range steps {
		device, deviceErr := deviceBatch.Step(t.Context(), []SequenceBatchInput{{ID: 1, Tokens: tokens}})
		host, hostErr := hostBatch.Step(t.Context(), []SequenceBatchInput{{ID: 1, Tokens: tokens}})
		if deviceErr != nil || hostErr != nil {
			t.Fatalf("step %d device/host errors = %v/%v", step, deviceErr, hostErr)
		}
		if len(device) != 1 || len(host) != 1 || device[0].Tokens != host[0].Tokens ||
			device[0].Position != host[0].Position || len(device[0].Logits) != len(host[0].Logits) {
			t.Fatalf("step %d states = %+v/%+v", step, device, host)
		}
		for index := range device[0].Logits {
			if delta := math.Abs(float64(device[0].Logits[index] - host[0].Logits[index])); delta > 2e-4 {
				t.Fatalf("step %d (tokens=%d) logit %d device=%g host=%g delta=%g",
					step, device[0].Tokens, index, device[0].Logits[index], host[0].Logits[index], delta)
			}
		}
	}
}

// The ordinary device forward on either side of a capture must see exactly
// the same logits. The separate cache path supplies pre-layer rows and the
// final residual before output normalization.
func TestServedGraphTapsMatchTheHostPath(t *testing.T) {
	for _, fixture := range []struct {
		name string
		file func(*testing.T) string
	}{
		{"dense", func(t *testing.T) string { return testutil.HermeticLlamaGGUF(t, hermeticContext) }},
		{"hybrid", writeHermeticQwen35GGUF},
		{"sliding", func(t *testing.T) string { return testutil.HermeticGemma4CellsGGUF(t, 1024) }},
	} {
		t.Run(fixture.name, func(t *testing.T) {
			r := testcheck.Must(openF32FixtureRunner(t, fixture.file(t), OpenOptions{F32Cache: true}))(t)
			defer r.Close()
			if !r.persistentDeviceCache() {
				t.Fatal("lost device-cache coverage")
			}
			ctx := t.Context()
			h := heldForTest(r)
			ids := []tokenizer.TokenID{1, 4, 5}
			logits := func() []float32 {
				cache := testcheck.Must(h.forwardDeviceCachedModeLocked(ctx, deviceOutputLogits, ids, nil, nil))(t)
				data := slices.Clone(cache.Logits)
				testcheck.NoError(t, cache.Release())
				if len(data) == 0 {
					t.Fatal("no logits")
				}
				return data
			}
			before := logits()
			last := len(r.weights.Layers)
			taps := []int32{int32(last), 0}
			for i := 1; i < last; i++ {
				taps = append(taps, int32(i))
			}
			capture := testcheck.Must(newLayerInputCapture(taps, last+1))(t)
			hidden, _, err := h.forwardCachedProjectedChunkModeLocked(ctx, ids, nil, modelapi.ProjectedInputs{}, false, capture)
			testcheck.NoError(t, err)
			capture.set(last, hidden)
			want := testcheck.Must(capture.result(int(r.spec.EmbeddingLength), len(ids)))(t)
			got := testcheck.Must(r.ExtractLayerInputs(ctx, ids, taps))(t)
			if got.Shape != want.Shape {
				t.Fatalf("tap shape %v, want %v", got.Shape, want.Shape)
			}
			sameBits := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
			if !slices.EqualFunc(got.Data, want.Data, sameBits) {
				t.Fatalf("served rows differ by %g", testcheck.MaxAbsDiff(got.Data, want.Data))
			}
			// Replace one text embedding with another and stop after its
			// lookup. No later layer or cache should be required for this tap.
			if fixture.name == "dense" {
				width := int(r.spec.EmbeddingLength)
				rows := capture.values[0].Data
				inputs := modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{{TokenIndex: 0, Embedding: slices.Clone(rows[width : 2*width])}}}
				early := testcheck.Must(r.ExtractProjectedLayerInputs(ctx, ids, inputs, []int32{0}))(t)
				if !slices.EqualFunc(early.Data[:width], rows[width:2*width], sameBits) || !slices.EqualFunc(early.Data[width:], rows[width:], sameBits) {
					t.Fatal("tapped the wrong projected rows")
				}
			}
			if !slices.EqualFunc(before, logits(), sameBits) {
				t.Fatal("tapping changed logits")
			}
			if _, err := r.ExtractLayerInputs(ctx, ids, []int32{int32(last + 1)}); err == nil {
				t.Fatal("accepted tap past output")
			}
		})
	}
}

// A private request must not hide the prior allocation from prefill eviction
// or a capacity retry. Keep the old owner in the test to check its release.
func TestRequestStateRespectsDeviceCacheCapacity(t *testing.T) {
	path := testutil.HermeticLlamaGGUF(t, hermeticContext)
	cfg := controlvector.Config{Mode: "add", Strength: 1, First: 1, Last: 1, Maps: []controlvector.Map{{Model: "llama", Layers: 1, Width: 8, Mode: "add", Directions: map[int][]float32{1: {1, 0, 0, 0, 0, 0, 0, 0}}}}}
	control := testcheck.Must(controlvector.Compile(cfg, "llama", 1, 8))(t)
	for _, tc := range []struct {
		name     string
		slots    int
		pressure bool
	}{
		{"evict", 1, false}, {"reclaim", 2, true}, {"reuse", 2, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := testcheck.Must(openF32FixtureRunner(t, path, OpenOptions{PromptCacheEntries: tc.slots}))(t)
			defer r.Close()
			h := heldForTest(r)
			opts := modelapi.GenerateOptions{PromptTokenIDs: []tokenizer.TokenID{1, 4}, MaxNewTokens: 1, ContinueAfterEOG: true, CachePrompt: true}
			_, _, err := r.Generate(t.Context(), "", opts)
			testcheck.NoError(t, err)
			old := h.promptCaches[0]
			owner := old.Device
			if owner == nil || owner.storage == nil {
				t.Fatal("no resident prompt")
			}
			opts.Control = control
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			observed := false
			opts.OnPromptEvaluated = func(p modelapi.PromptEvaluation) {
				observed = true
				if p.Cached != 0 || p.RequestState == "" || len(h.promptCaches) != tc.slots {
					t.Errorf("wrong prompt or pool size: %+v, slots %d", p, len(h.promptCaches))
				}
				if tc.pressure {
					yielded, err := h.yieldPromptCaches(h.promptCaches[0].Device)
					if err != nil || !yielded {
						t.Errorf("previous allocation cannot yield: %v", err)
					}
				}
				if (owner.storage == nil) != (tc.slots == 1 || tc.pressure) {
					t.Error("prior device storage outside pool budget")
				}
			}
			opts.OnToken = func(modelapi.TokenEvent) error {
				cancel()
				return ctx.Err()
			}
			_, _, err = r.Generate(ctx, "", opts)
			if !observed || !errors.Is(err, context.Canceled) || r.currentAdapterSignature() != old.AdapterSignature {
				t.Fatalf("failed to restore request state: %v", err)
			}
			for _, entry := range h.promptCaches {
				if entry.Device == nil || entry.Device.storage == nil {
					t.Fatal("restored a freed cache")
				}
			}
			if tc.slots == 2 && !tc.pressure && h.promptCaches[0] != old {
				t.Fatal("cancellation displaced surviving entry")
			}
			opts.Control = nil
			opts.OnToken = nil
			cached := -1
			opts.OnPromptEvaluated = func(p modelapi.PromptEvaluation) { cached = p.Cached }
			_, _, err = r.Generate(t.Context(), "", opts)
			testcheck.NoError(t, err)
			if cached < 0 || (cached > 0) != (tc.slots == 2 && !tc.pressure) {
				t.Fatalf("wrong post-cancellation reuse: %d", cached)
			}
			if tc.slots == 1 {
				// Stop exactly at the prefill boundary, before the new cache
				// can displace its predecessor by being stored.
				pending := h.promptCaches[0].Device
				r.loraAdapters = []loadedLoRA{{adapter: &model.LoRAAdapter{Path: "test"}, scale: 1}}
				restore := testcheck.Must(h.bindRequestState(t.Context(), modelapi.GenerateOptions{
					CachePrompt: true, LoRAConfigured: true, LoRA: []modelapi.LoRAScale{{ID: 0, Scale: 0.5}},
				}))(t)
				err = h.releaseEvictedPromptCaches()
				restore(&err)
				testcheck.NoError(t, err)
				if pending.storage != nil || r.loraAdapters[0].scale != 1 {
					t.Fatal("LoRA prefill kept the evicted device cache or changed the default scale")
				}
			}
		})
	}
}

// Placeholder IDs alone identify neither the media nor where the tower put it.
func TestProjectedPrefixByPosition(t *testing.T) {
	for _, backend := range []string{"host", "dense", "hybrid"} {
		t.Run(backend, func(t *testing.T) {
			var r *Runner
			if backend == "host" {
				r = openPromptCacheHostRunner(t)
			} else {
				path := testutil.HermeticLlamaGGUF(t, hermeticContext)
				if backend == "hybrid" {
					path = writeHermeticQwen35GGUF(t)
				}
				r = testcheck.Must(openF32FixtureRunner(t, path, OpenOptions{F32Cache: true}))(t)
				defer r.Close()
				if !r.persistentDeviceCache() {
					t.Fatal("no device cache")
				}
			}
			h := heldForTest(r)
			ids := []tokenizer.TokenID{1, 4, 4, 5}
			row := make([]float32, r.spec.EmbeddingLength)
			row[0] = 1
			inputs := &modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{{TokenIndex: 1, Embedding: row}}}
			check := func(want int, cancel bool) {
				t.Helper()
				var cold []tokenizer.TokenID
				for _, keep := range []bool{false, true} {
					ctx, stop := context.WithCancel(t.Context())
					defer stop()
					read := -1
					got, _, err := r.Generate(ctx, "", modelapi.GenerateOptions{
						PromptTokenIDs: ids, ProjectedInputs: inputs, MaxNewTokens: 3, ContinueAfterEOG: true,
						Sampler: testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t), CachePrompt: keep, DeviceGreedy: true,
						OnPromptEvaluated: func(p modelapi.PromptEvaluation) { read = p.Cached },
						OnToken: func(modelapi.TokenEvent) error {
							if keep && cancel {
								stop()
							}
							return ctx.Err()
						},
					})
					if !keep {
						testcheck.NoError(t, err)
						cold = got
						continue
					}
					if read != want {
						t.Fatalf("cached %d rows, want %d (cancel %t)", read, want, cancel)
					}
					if cancel {
						if !errors.Is(err, context.Canceled) {
							t.Fatalf("cancel returned %v", err)
						}
						continue
					}
					testcheck.NoError(t, err)
					if len(got) <= len(ids) || !slices.Equal(got, cold) {
						t.Fatalf("cached %v, cold %v", got, cold)
					}
				}
			}
			check(0, false)
			check(len(ids), false)
			ids[3] = 6
			check(2, true)
			check(len(ids), false)
			if _, _, err := r.SavePromptState(t.Context()); !errors.Is(err, modelapi.ErrPromptStateRefused) {
				t.Fatalf("exported projected cache: %v", err)
			}
			row[0] = -1
			check(0, false)
			inputs.EmbeddingOverrides[0].TokenIndex = 2
			check(0, false)
			ids[3] = 5
			check(3, false)
			if backend == "hybrid" {
				inputs.MultiAxisPositions = &modelapi.MultiAxisPositions{{0, 1, 1, 2}, {0, 1, 1, 2}, {0, 1, 1, 2}, {0, 1, 1, 2}}
				check(0, false)
				check(len(ids), false)
				inputs.MultiAxisPositions[1][2] = 2
				check(0, false)
				inputs.MultiAxisPositions[1][3] = 3
				check(3, false)
			}
			if backend != "host" {
				owned := h.promptCaches[0].deviceCaches()
				if len(owned) == 0 || !testcheck.Must(h.yieldPromptCaches(nil))(t) {
					t.Fatal("projected cache did not yield")
				}
				for _, cache := range owned {
					if cache.storage != nil {
						t.Fatal("retained device storage after yielding")
					}
				}
				check(0, false)
			}
			inputs = nil
			check(0, false)
		})
	}
}

// Compare the final visit with the ordinary served span, and earlier
// visits with the standalone residual taps. A stream mean is a deliberately
// wrong head input for the gated fixture.
func TestLayerReadoutRanksTheEmittedToken(t *testing.T) {
	for _, fixture := range []struct {
		name string
		file func(*testing.T) string
	}{
		{"dense", func(t *testing.T) string { return testutil.QuantizedLlamaGGUF(t, 3) }},
		{"gated", writeHermeticFlashNextGGUF},
	} {
		t.Run(fixture.name, func(t *testing.T) {
			ctx := t.Context()
			r := testcheck.Must(openF32FixtureRunner(t, fixture.file(t), OpenOptions{F32Cache: true}))(t)
			defer r.Close()
			if !r.persistentDeviceCache() {
				t.Fatal("readout did not use the served device graph")
			}
			h := heldForTest(r)
			ids := []tokenizer.TokenID{1, 4, 5, 6, 7}
			span := testcheck.Must(h.forwardDeviceCachedModeLocked(ctx, deviceOutputLogitsSpan, ids, nil, nil))(t)
			rows := span.SpanLogits
			testcheck.NoError(t, span.Release())
			structure, got, err := r.ExtractLayerReadout(ctx, ids, 1)
			testcheck.NoError(t, err)
			if len(rows) != len(ids) || len(got.Emitted) != len(ids) || len(got.Layers) != len(r.weights.Layers) || got.Visits != len(got.Layers) {
				t.Fatalf("missing positions or layers: %+v", got)
			}
			for p, row := range rows {
				if got.Emitted[p] != greedyToken(t, row) || got.ControlPositions[p] != (p+1)%len(ids) {
					t.Fatalf("position %d target or control: %+v", p, got)
				}
			}
			for i, layer := range got.Layers {
				if layer.Layer != i || layer.Pass != 1 || len(layer.Tokens) != len(ids) {
					t.Fatalf("visit %d: %+v", i, layer)
				}
				last := i+1 == len(got.Layers)
				var tapped reference.Value
				if !last {
					state := testcheck.Must(r.ExtractLayerInputs(ctx, ids, []int32{int32(i + 1)}))(t)
					if i == 0 && !reflect.DeepEqual(state, structure) {
						t.Fatal("readout changed the structure tap")
					}
					hidden := testcheck.Must(h.runOutputNorm(ctx, state))(t)
					tapped = testcheck.Must(h.projectAllLogits(ctx, hidden))(t)
				}
				var hits, control int
				different := false
				for p, tok := range layer.Tokens {
					if tok.Top == got.Emitted[p] {
						hits++
					}
					if layer.Tokens[(p+1)%len(ids)].Top == got.Emitted[p] {
						control++
					}
					row := rows[p]
					if !last {
						row = tapped.RowView(uint64(p)).Data
					}
					target := int(got.Emitted[p])
					order := make([]int, len(row))
					for id := range row {
						order[id] = id
					}
					slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(row[b], row[a]) })
					// Normalize the independently tapped row in vocabulary order.
					peak := float64(row[order[0]])
					var sum float64
					for _, x := range row {
						sum += math.Exp(float64(x) - peak)
					}
					wantLogP := float64(row[target]) - (peak + math.Log(sum))
					matches := tok.Top == tokenizer.TokenID(order[0]) && tok.Rank == 1+slices.Index(order, target) && tok.LogProbability == wantLogP
					if !matches && (last || !r.spec.GatedHyper()) {
						t.Fatalf("layer %d position %d token %d: %+v, order %v log probability %g", i, p, target, tok, order, wantLogP)
					}
					different = different || !matches
				}
				if !last && r.spec.GatedHyper() && !different {
					t.Fatalf("layer %d read the stream mean", i)
				}
				if layer.Agreement != float64(hits)/float64(len(ids)) || layer.ControlAgreement != float64(control)/float64(len(ids)) {
					t.Fatalf("layer %d hits %d control %d: %+v", i, hits, control, layer)
				}
			}
		})
	}
}
