//go:build cudatest

package executor

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestAttentionInRegistersAgreesWithTheNativeKernel holds attention_registers_bf16_f32 (moss-attention) to the native
// BF16 kernel it stands in for, bit for bit: the same BF16-rounded queries, keys and values, with and without a key
// bias, over query and key counts that leave partial tiles and grouped key heads, and random heads at MOSS's size
// whose scores spread as real ones do, each geometry run by the kernel it names. The native kernel is PyTorch's
// memory-efficient attention's arithmetic, which MOSS's frozen checkpoints hold its sampling to, and a kernel that
// differed from it at F32's rounding of a row's sum (the native kernel's to 116 dB on random heads) put a quarter of
// MOSS's first prediction outside them over a pass's 42 layers (moss-checkpoint-regression). The patterned values
// repeat every 19, so every key tile reaches its row's maximum: a maximum taken per 64-key tile agreed with the native
// kernel's per 128-key panel to 135 dB on them and to 82 dB on random heads.
func TestAttentionInRegistersAgreesWithTheNativeKernel(t *testing.T) {
	cuda := newFixtureExecutor(t)
	census := map[string]int{}
	testcheck.NoError(t, cuda.worker.Do(t.Context(), func(state *device.State) error {
		state.Trace = &device.LaunchTrace{Census: census}
		return nil
	}))
	t.Cleanup(func() {
		_ = cuda.worker.Do(context.WithoutCancel(t.Context()), func(state *device.State) error {
			state.Trace = nil
			return nil
		})
	})
	const width = 128
	for _, geometry := range []struct {
		name                   string
		queryHeads, keyHeads   uint64
		queryTokens, keyTokens uint64
		keyBias                bool
		// spread, where set, draws the queries and keys at random with that deviation, their scores spreading by its
		// square, and the values with deviation one.
		spread float64
	}{
		{"even tiles", 4, 4, 128, 256, false, 0},
		{"partial tiles, grouped heads", 6, 2, 197, 333, false, 0},
		{"key bias", 2, 2, 70, 129, true, 0},
		{"random heads at MOSS's size", 24, 24, 4118, 4118, false, 2},
	} {
		t.Run(geometry.name, func(t *testing.T) {
			run := func(registers bool) ([]float32, string) {
				builder := tensor.NewBuilder()
				query := floatInput(builder, "q", width, geometry.queryHeads, geometry.queryTokens)
				key := floatInput(builder, "k", width, geometry.keyHeads, geometry.keyTokens)
				value := floatInput(builder, "v", width, geometry.keyHeads, geometry.keyTokens)
				feeds := map[*tensor.Tensor]reference.Value{
					query: patternedValue(query.Shape, 1, 0.05, 0), key: patternedValue(key.Shape, 2, 0.05, 0), value: patternedValue(value.Shape, 3, 1, 0),
				}
				if geometry.spread > 0 {
					feeds[query], feeds[key], feeds[value] = randomValue(query.Shape, 1, geometry.spread), randomValue(key.Shape, 2, geometry.spread), randomValue(value.Shape, 3, 1)
				}
				options := tensor.AttentionOptions{Scale: 1 / float32(math.Sqrt(width)), ScoresInRegisters: registers}
				if geometry.keyBias {
					bias := floatInput(builder, "bias", geometry.keyTokens)
					feeds[bias] = patternedValue(bias.Shape, 4, 2, -1)
					options.KeyBias = bias
				}
				attention := builder.AttentionWithOptions(builder.BF16RoundNative(query), builder.BF16RoundNative(key), builder.BF16RoundNative(value), options)
				testcheck.NoError(t, builder.Err())
				clear(census)
				got := testcheck.Must(cuda.Execute(context.WithoutCancel(t.Context()), []*tensor.Tensor{attention}, feeds))(t)
				kernel := "attention_native_bf16_f32"
				if registers {
					kernel = "attention_registers_bf16_f32"
				}
				if census[kernel] == 0 {
					t.Fatalf("%s did not run: %v", kernel, census)
				}
				return got[attention].Data, kernel
			}
			native, _ := run(false)
			registers, _ := run(true)
			compareBits(t, registers, native)
		})
	}
}

// randomValue is shape's values drawn from a normal distribution of deviation spread, the same for the same seed.
func randomValue(shape tensor.Shape, seed uint64, spread float64) reference.Value {
	elements, _ := shape.Elements()
	draws := rand.New(rand.NewPCG(seed, elements))
	data := make([]float32, int(elements))
	for index := range data {
		data[index] = float32(draws.NormFloat64() * spread)
	}
	value, _ := reference.NewValue(shape, data)
	return value
}

// A uniform score row reads only values within the inclusive radius, even
// when that row has no visible keys in the first or final 128-key panel.
func TestNativeBF16SymmetricWindow(t *testing.T) {
	const width, rows, radius = 128, 301, 3
	b := tensor.NewBuilder()
	q := floatInput(b, "q", width, 2, rows)
	k := floatInput(b, "k", width, 1, rows)
	v := floatInput(b, "v", width, 1, rows)
	read := b.AttentionWithOptions(b.BF16RoundNative(q), b.BF16RoundNative(k), b.BF16RoundNative(v),
		tensor.AttentionOptions{Scale: 1, SymmetricWindow: true, Window: 2 * radius})
	testcheck.NoError(t, b.Err())
	graph := testcheck.Must(Compile(read))(t)
	if f := graph.nodes[graph.orderIndexes[read]].fusion; f == nil || f.kind != compiledFusionBF16Attention || f.bf16Attention().window != 2*radius {
		t.Fatal("symmetric attention did not take the BF16 path")
	}
	values := make([]float32, width*rows)
	for i := range values {
		values[i] = float32(i / width % 11)
	}
	feeds := map[*tensor.Tensor]reference.Value{
		q: {Shape: q.Shape, Data: make([]float32, 2*width*rows)},
		k: {Shape: k.Shape, Data: make([]float32, width*rows)},
		v: {Shape: v.Shape, Data: values},
	}
	got := testcheck.Must(newFixtureExecutor(t).Execute(t.Context(), []*tensor.Tensor{read}, feeds))(t)[read].Data
	for row := range rows {
		lo, hi := max(0, row-radius), min(rows, row+radius+1)
		var sum float32
		for j := lo; j < hi; j++ {
			sum += values[j*width]
		}
		want := sum * (1 / float32(hi-lo))
		for _, x := range got[2*width*row : 2*width*(row+1)] {
			if x != want {
				t.Fatalf("row %d: got %g, want %g", row, x, want)
			}
		}
	}
}
