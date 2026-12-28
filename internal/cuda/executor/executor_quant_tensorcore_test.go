//go:build cudatest

package executor

import (
	"math"
	"math/rand/v2"
	"testing"

	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestExecutorQuantizedTensorCoreMulMatMatchesReference: past the column
// floor, a quantized weight prefills through f16 staging and the
// tensor-core GEMM, and agrees with the F32 reference over the same
// dequantized weight for every type with a dequantize kernel, the ternary
// Q1_0 included. Below the floor the span kernels still serve, checked on
// the same graph.
func TestExecutorQuantizedTensorCoreMulMatMatchesReference(t *testing.T) {
	const (
		inner   = uint64(512)
		rows    = uint64(24)
		columns = uint64(96)
	)
	leftShape := tensor.MustShape(inner, rows)
	rightValue := patternedValue(tensor.MustShape(inner, columns), 7, 0.05, 0.02)
	rng := rand.New(rand.NewPCG(17, 23))
	for _, dataType := range []dtype.Type{dtype.Q8_0, dtype.Q1_0, dtype.Q4K, dtype.Q5K, dtype.Q6K, dtype.IQ4NL, dtype.IQ4XS} {
		t.Run(dataType.String(), func(t *testing.T) {
			var storage []byte
			if dataType == dtype.Q8_0 || dataType == dtype.Q1_0 {
				// Q1_0 carries one sign bit and a shared scale per block, so the
				// quantizer decides the weight and the reference must dequantize
				// the same bytes.
				var err error
				storage, err = quant.Quantize(dataType, patternedValue(leftShape, 11, 0.03, -0.1).Data)
				testcheck.NoError(t, err)
			} else {
				// Every byte pattern is a valid K-quant or IQ4 block; random
				// blocks exercise the scale, minimum and group-scale unpacking. The block's
				// half-precision super-scales are pinned small so the
				// dequantized weights stay of order one and the absolute
				// tolerance reads as a relative one.
				bytes := testcheck.Must(leftShape.Bytes(dataType))(t)
				storage = make([]byte, bytes)
				for index := range storage {
					storage[index] = byte(rng.IntN(256))
				}
				blockBytes, scaleOffsets := kQuantBlockScales(dataType)
				for block := 0; block+blockBytes <= len(storage); block += blockBytes {
					for _, offset := range scaleOffsets {
						// f16 0x1000 is 2^-11.
						storage[block+offset], storage[block+offset+1] = 0x00, 0x10
					}
				}
			}
			dequantized := testcheck.Must(quant.Dequantize(dataType, storage, inner*rows))(t)
			build := func(builder *tensor.Builder, left, right *tensor.Tensor) *tensor.Tensor {
				return builder.MulMat(left, right)
			}
			tensorCore := func(builder *tensor.Builder) {
				builder.SetMulMatCompute(tensor.MulMatComputeNativeTensorCore)
			}
			// The staged path rounds the dequantized weight and the
			// activation to f16 (eleven significant bits each) and
			// accumulates in F32; against the reference's F32 dot products
			// it holds the measured half-staged bound on weights of order
			// one. Below the floor the span kernels serve as before; they
			// quantize the activation to eight bits and are held by their
			// own tests.
			checkResidentBinaryGraphWithPolicy(t, dataType, leftShape, storage, dequantized, rightValue, build, accuracyHalfStaged, tensorCore)
		})
	}
}

// kQuantBlockScales: a K-quant or IQ4 block's byte size and the offsets of
// its half-precision super-scales (scale and, where present, minimum).
func kQuantBlockScales(dataType dtype.Type) (int, []int) {
	switch dataType {
	case dtype.Q4K:
		return 144, []int{0, 2}
	case dtype.Q5K:
		return 176, []int{0, 2}
	case dtype.Q6K:
		return 210, []int{208}
	case dtype.IQ4NL:
		return 18, []int{0}
	case dtype.IQ4XS:
		return 136, []int{0}
	}
	return 0, nil
}

// TestMMQPrompt checks partial product tiles and prompt tails without model weights.
func TestMMQPrompt(t *testing.T) {
	for _, tc := range []struct {
		kind    dtype.Type
		k, m, n uint64
	}{
		{dtype.Q8_0, 32, 3, 1}, {dtype.Q8_0, 544, 129, 65}, {dtype.Q8_0, 768, 63, 131},
		// One full tile, then a partial row block with a three-column span tail.
		{dtype.Q6K, 512, 16, 16}, {dtype.Q6K, 768, 20, 35},
	} {
		k, m, n := tc.k, tc.m, tc.n
		// Signed integer rows with peaks of 0, 127 or 254 quantize exactly. Use a
		// different peak per block and include zero blocks and negative lanes.
		x := patternedValue(tensor.MustShape(k, n), 5, 1, 0)
		for j := 0; j < len(x.Data); j += 32 {
			block := x.Data[j : j+32]
			block[0] = -127
			for i := range block {
				block[i] *= float32((j/32 + 1) % 3)
			}
		}
		shape := tensor.MustShape(k, m)
		var raw []byte
		switch tc.kind {
		case dtype.Q8_0:
			raw = make([]byte, k*m/32*34)
			for j := 0; j < len(raw); j += 34 {
				raw[j+1] = 0x3c // FP16 scale 1
				for i := range 32 {
					raw[j+2+i] = byte((i+j)%17 - 8)
				}
			}
		case dtype.Q6K:
			raw = make([]byte, k*m/256*210)
			for j := 0; j < len(raw); j += 210 {
				for i := range 192 {
					raw[j+i] = byte(i*73 + j)
				}
				for i := range 16 {
					raw[j+192+i] = byte((i+j)%9 - 4)
				}
				raw[j+209] = 0x3c // FP16 scale 1
			}
		}
		w := testcheck.Must(quant.Dequantize(tc.kind, raw, k*m))(t)
		checkResidentBinaryGraphWithPolicy(t, tc.kind, shape, raw, w, x,
			func(b *tensor.Builder, l, r *tensor.Tensor) *tensor.Tensor { return b.MulMat(l, r) },
			0, func(b *tensor.Builder) { b.SetMulMatCompute(tensor.MulMatComputeMMQ) })
	}
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeMMQ)
	feeds := map[*tensor.Tensor]reference.Value{}
	input := func(name string, dims ...uint64) *tensor.Tensor {
		x := b.Input(name, dtype.F32, tensor.MustShape(dims...))
		feeds[x] = patternedValue(x.Shape, len(feeds), .03125, .125)
		return x
	}
	var checks []graphOutputCheck
	// Four-byte-aligned views do not necessarily admit vector loads.
	for _, width := range []uint64{128, 4100} {
		a := b.FlatSlice(input("x", width*3+1), 1, width, 3)
		bias := b.FlatSlice(input("bias", width*3+2), 2, width, 3)
		w := input("scale", width)
		for _, h := range []*tensor.Tensor{a, b.Add(a, bias)} {
			y := b.WeightedRMSNorm(h, w, 1e-6)
			checks = append(checks, graphOutputCheck{output: y, tolerance: 2e-5})
		}
	}
	const tokens = 65
	q := b.FlatSlice(input("query", 128*2*tokens+1), 1, 128, 2, tokens)
	k := b.FlatSlice(input("key", 128*tokens+1), 1, 128, 1, tokens)
	v := b.FlatSlice(input("value", 128*tokens+3), 3, 128, 1, tokens)
	rot := b.RoPEWithOptions(q, tensor.RoPEOptions{
		Layout: tensor.RoPELayoutNeoX, Positions: fixturePositions(tokens),
		RotaryDimensions: 128, FrequencyBase: 1e6, FrequencyScale: 1,
	})
	out := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Causal: true, Scale: float32(1 / math.Sqrt(128))})
	checks = append(checks, graphOutputCheck{output: rot, tolerance: 2e-5}, graphOutputCheck{output: out, tolerance: accuracyAttention})
	checkCUDAGraph(t, feeds, checks...)
}
