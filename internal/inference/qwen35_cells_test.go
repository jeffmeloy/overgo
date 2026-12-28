//go:build cudatest

package inference

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// The miniature qwen35's attention geometry: heads of 256, four query heads over one K/V head, Qwen3.5-9B's
// instantiation (tensor.CellAttentionGeometries).
const (
	qwen35CellsWidth   = uint64(256)
	qwen35CellsHeads   = uint64(4)
	qwen35CellsKVHeads = uint64(1)
	// qwen35CellsContext holds the prompt and its decode.
	qwen35CellsContext = uint32(1024)
)

// TestQwen35CellsMatchF32Decoding holds a qwen35 runner over attention cells (cells-qwen35: its gated attention's K/V
// as Strata's int8 cells) to the same model over its F32 cache, on the hermetic hybrid at an instantiated geometry:
// three gated-delta layers and a gated attention layer of 256-wide heads, four query heads a K/V head. A 40-token
// prompt is read and 20 tokens decode, the cells' runner fed the F32 runner's greedy tokens: each step's logits within
// 2% of the F32 logits' spread, the codes' rounding being all that moves them. Over the cells the model's own
// next-token layer drafts losslessly: a drafted request emits the plain request's tokens.
func TestQwen35CellsMatchF32Decoding(t *testing.T) {
	// Serial: device fixtures share the one card.
	// The hybrid's random weights keep its recurrent state finite through about 65 tokens; the prompt and its decode stay
	// within them.
	const promptTokens, steps = 40, 20
	path := writeHermeticQwen35GGUFShaped(t, "d", qwen35CellsContext, qwen35CellsWidth, qwen35CellsHeads, qwen35CellsKVHeads)
	open := cacheRunnerOpener(t, path)
	cells, f32 := open(false), open(true)
	if !slices.Equal(cells.cellLayers, []bool{false, false, false, true}) || f32.cellLayers != nil {
		t.Fatalf("the hybrid holds cells %v, its F32 runner %v; want its attention layer's alone", cells.cellLayers, f32.cellLayers)
	}
	prompt := make([]tokenizer.TokenID, promptTokens)
	for index := range prompt {
		prompt[index] = tokenizer.TokenID(3 + (index*7+index/5)%5)
	}
	// run reads the prompt, then feeds each step the token feed gives it, keeping each step's logits.
	run := func(runner *Runner, feed func(step int, logits []float32) tokenizer.TokenID) [][]float32 {
		t.Helper()
		runner.mu.Lock()
		defer runner.mu.Unlock()
		ctx := t.Context()
		var past *deviceKVCache
		defer func() {
			if past != nil {
				_ = past.Release()
			}
		}()
		tokens := prompt
		var logits [][]float32
		for step := range steps + 1 {
			next, err := heldForTest(runner).forwardDeviceCachedModeLocked(ctx, deviceOutputLogits, tokens, past, nil)
			if err != nil {
				t.Fatalf("step %d: %v", step, err)
			}
			if past != nil {
				_ = past.Release()
			}
			past = next
			logits = append(logits, slices.Clone(next.Logits))
			tokens = []tokenizer.TokenID{feed(step, next.Logits)}
		}
		return logits
	}
	var fed []tokenizer.TokenID
	f32Logits := run(f32, func(_ int, logits []float32) tokenizer.TokenID {
		fed = append(fed, tokenizer.TokenID(slices.Index(logits, slices.Max(logits))))
		return fed[len(fed)-1]
	})
	cellLogits := run(cells, func(step int, _ []float32) tokenizer.TokenID { return fed[step] })
	for step := range f32Logits {
		reference, got := f32Logits[step], cellLogits[step]
		spread := float64(slices.Max(reference) - slices.Min(reference))
		difference := 0.0
		for index := range reference {
			difference = max(difference, math.Abs(float64(got[index]-reference[index])))
		}
		if !(difference <= 0.02*spread) {
			t.Fatalf("step %d: the cells' logits stand %.3g from the F32 cache's, past 2%% of their spread %.3g", step, difference, spread)
		}
	}

	greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
	drafted := 0
	options := modelapi.GenerateOptions{
		MaxNewTokens: 24, Sampler: greedy, DeviceGreedy: true, PromptTokenIDs: prompt[:8], SpeculativeDecode: true, ContinueAfterEOG: true,
		OnDraftSpan: func(drafts, _ int) { drafted += drafts },
	}
	speculated, _, err := cells.Generate(t.Context(), "", options)
	testcheck.NoError(t, err)
	plain := options
	plain.SpeculativeDecode, plain.PlainDecode, plain.OnDraftSpan = false, true, nil
	decoded, _, err := cells.Generate(t.Context(), "", plain)
	testcheck.NoError(t, err)
	if drafted == 0 || !slices.Equal(speculated, decoded) {
		t.Fatalf("over the cells %d drafts emit %v, plain decoding %v", drafted, speculated, decoded)
	}
}

// The first decode builds one graph. Replays must refresh both branches'
// positions independently, including when the shorter prompt comes last.
func TestUnequalCellBranchesReplay(t *testing.T) {
	path := writeHermeticQwen35GGUFShaped(t, "d", qwen35CellsContext, qwen35CellsWidth, qwen35CellsHeads, qwen35CellsKVHeads)
	r := cacheRunnerOpener(t, path)(false)
	if r.cellLayers == nil {
		t.Fatal("expected attention cells")
	}
	batch := func(width int) *ContinuousBatch {
		b := testcheck.Must(r.NewContinuousBatch(ContinuousBatchOptions{Device: true, MaxSequences: width}))(t)
		t.Cleanup(func() { testcheck.NoError(t, b.Close()) })
		return b
	}
	together := batch(2)
	alone := []*ContinuousBatch{batch(1), batch(1)}
	inputs := []SequenceBatchInput{
		{ID: 1, Tokens: []tokenizer.TokenID{1, 3, 4, 5, 6, 7, 4, 5, 6, 7, 3, 4}},
		{ID: 2, Tokens: []tokenizer.TokenID{1, 6, 5, 4, 3, 6, 7, 4, 3}},
	}
	var session *deviceDecodeSession
	for step := range 4 {
		outputs := testcheck.Must(together.Step(t.Context(), inputs))(t)
		for i, in := range inputs {
			want := testcheck.Must(alone[i].Step(t.Context(), []SequenceBatchInput{in}))(t)[0]
			got := outputs[i]
			if got.Position != want.Position || len(got.Logits) == 0 || !slices.Equal(got.Logits, want.Logits) {
				t.Fatalf("step %d sequence %d differs at positions %d/%d: %v vs %v", step, in.ID, got.Position, want.Position, got.Logits, want.Logits)
			}
			inputs[i].Tokens = []tokenizer.TokenID{tokenizer.TokenID(3 + i + step)}
		}
		if step == 0 {
			continue
		}
		first, second := together.sequences[1].device, together.sequences[2].device
		if step == 1 {
			session = first.session
		}
		if session == nil || first.session != session || second.session != session || session.replays != uint64(step-1) {
			t.Fatalf("step %d failed to reuse the two-branch session", step)
		}
	}
}

// A short ragged prefill and unequal decode share one graph. Dropping
// the first row leaves the other addressable by the ordinary branch.
func TestPackedCellRowsReplay(t *testing.T) {
	path := writeHermeticQwen35GGUFShaped(t, "d", qwen35CellsContext, qwen35CellsWidth, qwen35CellsHeads, qwen35CellsKVHeads)
	r := cacheRunnerOpener(t, path)(false)
	batch := func(pack bool) *ContinuousBatch {
		b := testcheck.Must(r.NewContinuousBatch(ContinuousBatchOptions{MaxSequences: 2, Device: true, PackCellRows: pack}))(t)
		t.Cleanup(func() { testcheck.NoError(t, b.Close()) })
		return b
	}
	for _, long := range []bool{false, true} {
		b, control := batch(true), batch(false)
		inputs := []SequenceBatchInput{{ID: 1, Tokens: []tokenizer.TokenID{1, 3, 4}}, {ID: 2, Tokens: []tokenizer.TokenID{5, 6}}}
		if long {
			inputs[0].Tokens = slices.Repeat(inputs[0].Tokens, 4)
		}
		var session *deviceDecodeSession
		var pools *deviceCacheStorage
		for step := range 6 {
			if step == 5 {
				for _, arm := range []*ContinuousBatch{b, control} {
					testcheck.NoError(t, arm.Remove(t.Context(), 1))
				}
				inputs = inputs[1:]
			}
			got := testcheck.Must(b.Step(t.Context(), inputs))(t)
			want := testcheck.Must(control.Step(t.Context(), inputs))(t)
			for i, v := range got {
				if v.PackedCells != (step < 5 && (!long || step > 0)) || want[i].PackedCells || len(v.Logits) == 0 || !slices.Equal(v.Logits, want[i].Logits) || v.Position != want[i].Position {
					t.Fatalf("long=%t step %d sequence %d packed=%t logits=%v, want %v", long, step, v.ID, v.PackedCells, v.Logits, want[i].Logits)
				}
				inputs[i].Tokens = []tokenizer.TokenID{tokenizer.TokenID(3 + (step+i)%5)}
			}
			if step == 1 {
				session, pools = b.cellSession, b.sequences[1].device.storage.cells.parent
			}
			if step >= 1 && step < 5 && (pools == nil || session == nil || b.cellSession != session || b.sequences[1].device.storage.cells.parent != pools || b.sequences[2].device.storage.cells.parent != pools) {
				t.Fatalf("step %d did not reuse the graph and shared pools", step)
			}
		}
	}
}
