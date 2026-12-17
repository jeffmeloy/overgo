//go:build cudatest

package inference

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// prefixPressure supplies just the memory owner to the small fixture whose banks are already on the device.
type prefixPressure struct {
	executor.ExpertBanks
	refuse error
}

func (*prefixPressure) IsExpertBank(string) bool                                  { return false }
func (*prefixPressure) HeldHostExperts() bool                                     { return true }
func (*prefixPressure) ExpertMemory(*device.State) (uint64, error)                { return 0, nil }
func (*prefixPressure) AdvanceExperts(context.Context, *device.State, bool) error { return nil }
func (*prefixPressure) StartExpertCopies(context.Context, *device.State) error    { return nil }
func (p *prefixPressure) ReserveExpertMemory(_ *device.State, _ uint64) error     { return p.refuse }

// TestHeldPrefixRefusesBeforeReading warms every prompt allocation, then refuses the room for the continuation alone.
func TestHeldPrefixRefusesBeforeReading(t *testing.T) {
	r := testcheck.Must(openNativeFixtureRunner(t, writeHermeticFlashNextGGUF(t), OpenOptions{}))(t)
	defer r.Close()
	h := heldForTest(r)
	ctx := t.Context()
	owner := &prefixPressure{}
	testcheck.NoError(t, h.cuda.SetExpertBanks(owner))
	defer func() { testcheck.NoError(t, h.cuda.SetExpertBanks(nil)) }()
	plan := testcheck.Must(compileDeviceOutputPlan(deviceOutputLogits, 0, r.spec.VocabularySize))(t)
	plan.promptExperts = true
	read := func() error {
		rows, err := h.forwardDeviceCachedBranchedBatchLocked(ctx, []deviceBatchAppend{{Tokens: []tokenizer.TokenID{4, 9, 17}}}, plan)
		if err != nil {
			return err
		}
		return rows[0].Release(ctx)
	}
	testcheck.NoError(t, read())
	owner.refuse = errors.New("no room beside the prefix")
	testcheck.NoError(t, read())
	r.card.holdExperts = true
	if err := read(); !errors.Is(err, owner.refuse) {
		t.Fatalf("read a held prefix without room to resume it: %v", err)
	}
	owner.refuse = nil
	testcheck.NoError(t, read())
}

func TestDeviceBoundedPrefill(t *testing.T) {
	for _, fixture := range []struct {
		name string
		path func(*testing.T) string
	}{{"dense", func(t *testing.T) string { return testutil.HermeticLlamaGGUF(t, hermeticContext) }}, {"recurrent", writeHermeticQwen35GGUF}} {
		t.Run(fixture.name, func(t *testing.T) {
			runner, err := openF32FixtureRunner(t, fixture.path(t), OpenOptions{})
			testcheck.NoError(t, err)
			defer runner.Close()
			ctx := t.Context()
			plan := testcheck.Must(compileDeviceOutputPlan(deviceOutputGreedy, 0, runner.spec.VocabularySize))(t)
			tokens := []tokenizer.TokenID{1, 4, 5, 6, 7}
			whole := testcheck.Must(heldForTest(runner).forwardDeviceCachedBranchedBatchLocked(ctx, []deviceBatchAppend{{Tokens: tokens}}, plan))(t)
			defer whole[0].Release(context.Background())
			// A prompt's read appends at most the runner's chunk bound a chunk: three chunks launch more than one, to
			// the same state.
			launches := func(chunk int) (*deviceKVCache, uint64) {
				t.Helper()
				runner.promptChunkTokens = chunk
				before := testcheck.Must(runner.DeviceExecutionStats())(t)
				read := testcheck.Must(heldForTest(runner).forwardDeviceCachedBatchLocked(ctx, []deviceBatchAppend{{Tokens: tokens}}, plan))(t)
				after := testcheck.Must(runner.DeviceExecutionStats())(t)
				return read[0], after.KernelLaunches + after.GraphLaunches - before.KernelLaunches - before.GraphLaunches
			}
			split, chunked := launches(2)
			defer split.Release(context.Background())
			compare := func(left, right *deviceKVCache) {
				t.Helper()
				if left.Tokens != right.Tokens || left.Position != right.Position {
					t.Fatalf("cache positions differ: %d/%d and %d/%d", left.Tokens, left.Position, right.Tokens, right.Position)
				}
				l := testcheck.Must(heldForTest(runner).downloadDeviceCache(ctx, left))(t)
				r := testcheck.Must(heldForTest(runner).downloadDeviceCache(ctx, right))(t)
				for i, layer := range l.Layers {
					pairs := [][2]reference.Value{{layer.Key, r.Layers[i].Key}, {layer.Value, r.Layers[i].Value}}
					for name, state := range layer.States {
						pairs = append(pairs, [2]reference.Value{state.Value, r.Layers[i].States[name].Value})
					}
					for _, pair := range pairs {
						if !pair[0].Shape.Equal(pair[1].Shape) || !slices.EqualFunc(pair[0].Data, pair[1].Data, func(a, b float32) bool { return math.Abs(float64(a-b)) <= 2e-4 }) {
							t.Fatalf("layer %d split state differs from whole prefill", i)
						}
					}
				}
			}
			compare(split, whole[0])
			if split.Selected != whole[0].Selected {
				t.Fatalf("split selection = %d, whole = %d", split.Selected, whole[0].Selected)
			}
			unbounded, once := launches(len(tokens))
			defer unbounded.Release(context.Background())
			compare(split, unbounded)
			if chunked <= once || split.Selected != unbounded.Selected {
				t.Fatalf("a bound of two read in %d launches against %d whole, selecting %d against %d", chunked, once, split.Selected, unbounded.Selected)
			}
			// A prompt read in chunks sizes its storage for the whole prompt at its first chunk, and a later chunk
			// writes into it rather than into a new storage beside it.
			reserve := uint32(len(tokens))
			first := testcheck.Must(heldForTest(runner).forwardDeviceCachedBranchedBatchLocked(ctx, []deviceBatchAppend{{Tokens: tokens[:2], Reserve: reserve}}, plan))(t)
			defer first[0].Release(context.Background())
			second := testcheck.Must(heldForTest(runner).forwardDeviceCachedBranchedBatchLocked(ctx, []deviceBatchAppend{{Tokens: tokens[2:4], Past: first[0], Reserve: reserve}}, plan))(t)
			defer second[0].Release(context.Background())
			if first[0].storedCapacity() < reserve || second[0].storage != first[0].storage {
				t.Fatalf("the first chunk holds %d tokens and the second chunk shares its storage: %t", first[0].storedCapacity(), second[0].storage == first[0].storage)
			}
			// A refused later chunk releases its intermediate cache and preserves the supplied prefix.
			refs := split.storage.refs
			_, err = heldForTest(runner).prefillDeviceCachedLocked(ctx, deviceBatchAppend{Tokens: []tokenizer.TokenID{4, 5, 9999}, Past: split}, plan, 2)
			if err == nil || split.storage.refs != refs {
				t.Fatalf("late refusal = %v, prefix references = %d, want %d", err, split.storage.refs, refs)
			}
			compare(split, whole[0])
			canceled, cancel := context.WithCancel(ctx)
			cancel()
			if _, err = heldForTest(runner).prefillDeviceCachedLocked(canceled, deviceBatchAppend{Tokens: tokens, Past: split}, plan, 2); !errors.Is(err, context.Canceled) {
				t.Fatalf("cancellation = %v", err)
			}
			var continued [2]*deviceKVCache
			for i, past := range []*deviceKVCache{split, whole[0]} {
				continued[i] = testcheck.Must(heldForTest(runner).forwardDeviceCachedModeLocked(ctx, deviceOutputLogits, []tokenizer.TokenID{3}, past, nil))(t)
				defer continued[i].Release(context.Background())
			}
			compare(continued[0], continued[1])
			if !slices.EqualFunc(continued[0].Logits, continued[1].Logits, func(a, b float32) bool { return math.Abs(float64(a-b)) <= 2e-4 }) {
				t.Fatal("split continuation logits differ")
			}
		})
	}
}

// TestQSAStageReservationOnDevice compares complete Flash Next executions. The same
// prefix feeds two different suffixes, each followed by a changed decode.
func TestQSAStageReservationOnDevice(t *testing.T) {
	const ring, prefix = 6144, 6171
	path := writeFlashNextFixture(t, strataFlashNext)
	tokens := make([]tokenizer.TokenID, prefix)
	for i := range tokens {
		tokens[i] = 3 + tokenizer.TokenID(i%int(flashNextVocab-3))
	}
	run := func(stream bool) [][]float32 {
		t.Helper()
		r := testcheck.Must(openF32FixtureRunner(t, path, OpenOptions{}))(t)
		defer r.Close()
		if stream {
			r.qsaRing = ring
		}
		ctx := t.Context()
		r.mu.Lock()
		defer r.mu.Unlock()
		h := heldForTest(r)
		var results [][]float32
		step := func(ids []tokenizer.TokenID, past *deviceKVCache) *deviceKVCache {
			t.Helper()
			next := testcheck.Must(h.forwardDeviceCachedModeLocked(ctx, deviceOutputLogits, ids, past, nil))(t)
			if len(next.Logits) == 0 {
				t.Fatal("missing logits")
			}
			results = append(results, slices.Clone(next.Logits))
			return next
		}
		base := step(tokens, nil)
		defer base.Release(context.Background())
		if (base.storage.qsa.slots != 0) != stream || (h.qsaStage != nil) != stream {
			t.Fatal("the initial dense prompt must stage exactly when streamed")
		}
		if stream {
			bytes := qsaStageBytes(base.storage.qsa.capacity)
			stage := h.qsaStage.buffer
			shape := tensor.MustShape(bytes / f32Bytes)
			if region := testcheck.Must(stage.Value(shape))(t); region.CapacityBytes != bytes {
				t.Fatalf("stage holds %d B, charged %d B", region.CapacityBytes, bytes)
			}
			before := testcheck.Must(h.worker.MemoryStats())(t)
			testcheck.NoError(t, h.releaseQSAStage(ctx))
			if _, err := stage.Value(shape); err == nil || h.qsaStage != nil {
				t.Fatal("stage lease survived release")
			}
			after := testcheck.Must(h.worker.MemoryStats())(t)
			t.Logf("stage lease %d B at %d cells, driver peak including initial read %d B, driver drop on return to pool %d B", bytes, base.storage.qsa.capacity, before.PeakBytes, before.CurrentBytes-after.CurrentBytes)
		}
		for _, suffix := range [][]tokenizer.TokenID{{4, 5}, {9, 8}, {7, 6, 5}, {6, 7}} {
			held := h.qsaStage
			chunk := step(suffix, base)
			if stream && ((len(suffix) == 2 && h.qsaStage != held) || (len(suffix) == 3 && h.qsaStage == nil)) {
				t.Fatalf("unexpected stage for %d rows with %d slots", len(suffix), base.storage.qsa.slots)
			}
			held = h.qsaStage
			next := step([]tokenizer.TokenID{suffix[0] + 1}, chunk)
			if h.qsaStage != held {
				t.Fatal("decode allocated staging")
			}
			testcheck.NoError(t, next.Release(ctx))
			testcheck.NoError(t, chunk.Release(ctx))
		}
		return results
	}
	want, got := run(false), run(true)
	for i, logits := range want {
		if !slices.Equal(driver.Bytes(logits), driver.Bytes(got[i])) {
			t.Fatalf("streamed logits differ at step %d", i)
		}
	}
}
