package hostexpert

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"overgo/internal/quant"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// Flash-Next's expert widths: a token's 2,560 values and an expert's 640.
const (
	testHidden       = 2560
	testIntermediate = 640
)

// The formats of Flash-Next's expert layers: most IQ3_S gate and up with
// IQ4_NL down, one IQ4_XS gate and up, five Q8_0 down.
var testFormats = []Formats{
	{dtype.IQ3S, dtype.IQ3S, dtype.IQ4NL},
	{dtype.IQ4XS, dtype.IQ4XS, dtype.Q8_0},
}

func silu(gate, up float32) float32 {
	return float32(gate/float32(1+math.Exp(-float64(gate)))) * up
}

// testExperts makes len(counts) experts stored as formats with random
// weights, and the routed tokens' Q8_K activations split in two, counts[e] tokens to
// expert e.
func testExperts(t testing.TB, formats Formats, counts []int) []Expert {
	t.Helper()
	draws := rand.New(rand.NewPCG(uint64(len(counts)), uint64(formats.Gate)))
	// encode draws random blocks of format, every byte of which is a valid code, index, sign or scale, and sets
	// each block's f16 scale to scale: quantizing random weights as IQ3_S takes minutes at these widths.
	encode := func(format dtype.Type, values int, scale float32) []byte {
		traits, _ := format.Traits()
		blocks := make([]byte, uint64(values)/traits.BlockSize*traits.TypeSize)
		for index := range blocks {
			blocks[index] = byte(draws.Uint32())
			if format == dtype.Q8_0 && int8(blocks[index]) == math.MinInt8 {
				blocks[index] = 0
			}
		}
		for at := 0; at < len(blocks); at += int(traits.TypeSize) {
			binary.LittleEndian.PutUint16(blocks[at:], quant.Float32ToFloat16(scale))
		}
		return blocks
	}
	experts := make([]Expert, len(counts))
	for index, count := range counts {
		work := Expert{
			Gate: encode(formats.Gate, testHidden*testIntermediate, 0.001),
			Up:   encode(formats.Up, testHidden*testIntermediate, 0.001),
			Down: encode(formats.Down, testIntermediate*testHidden, 0.002),
		}
		for range count {
			input := make([]float32, testHidden)
			for value := range input {
				input[value] = float32(draws.NormFloat64())
			}
			activation := make([]byte, Q8KBytes(testHidden))
			testcheck.NoError(t, quantizeSplitQ8K(input, activation))
			work.Activations = append(work.Activations, activation)
			work.Out = append(work.Out, make([]float32, testHidden))
		}
		experts[index] = work
	}
	return experts
}

// TestLayerMatchesTheSerialLayer holds a layer of five experts with 1 to 7
// tokens each, and one decode token's expert, in each of Flash-Next's
// formats, spread across eight workers and across the core pool's, waiting
// and spinning, to the same rows
// computed one after another: each row's arithmetic is the same, so the bits
// are.
func TestLayerMatchesTheSerialLayer(t *testing.T) {
	plain, cores := NewPool(8), NewCorePool()
	defer plain.Close()
	defer cores.Close()
	for run := range 2 * 2 * len(testFormats) * 2 {
		workers := plain
		if run >= 2*len(testFormats)*2 {
			workers, run = cores, run-2*len(testFormats)*2
		}
		formats, counts, spin := testFormats[run/2%len(testFormats)], []int{1, 2, 3, 4, 7}, run%2 == 1
		if run >= 2*len(testFormats) {
			counts = []int{1}
		}
		workers.Spin(spin)
		experts := testExperts(t, formats, counts)
		testcheck.NoError(t, workers.Layer(experts, formats, testHidden, testIntermediate, silu))
		for index, work := range experts {
			tokens := len(work.Activations)
			out := make([][]float32, tokens)
			for token, activations := range work.Activations {
				half := len(activations) / splitParts
				gate := [][]float32{make([]float32, testIntermediate), make([]float32, testIntermediate)}
				up := [][]float32{make([]float32, testIntermediate), make([]float32, testIntermediate)}
				parts := [][]byte{activations[:half], activations[half:]}
				testcheck.NoError(t, rowsOf[formats.Gate](work.Gate, testHidden, parts, gate, 0, testIntermediate, new(kernelScratch)))
				testcheck.NoError(t, rowsOf[formats.Up](work.Up, testHidden, parts, up, 0, testIntermediate, new(kernelScratch)))
				for row := range testIntermediate {
					gate[0][row] = silu(gate[0][row]+gate[1][row], up[0][row]+up[1][row])
				}
				quantized := make([]byte, splitParts*testIntermediate/blockValues*q80BlockBytes)
				testcheck.NoError(t, quantizeSplitQ80(gate[0], quantized))
				down := [][]float32{make([]float32, testHidden), make([]float32, testHidden)}
				quantizedHalf := len(quantized) / splitParts
				testcheck.NoError(t, rowsOf[formats.Down](work.Down, testIntermediate, [][]byte{quantized[:quantizedHalf], quantized[quantizedHalf:]}, down, 0, testHidden, new(kernelScratch)))
				for row := range testHidden {
					down[0][row] += down[1][row]
				}
				out[token] = down[0]
			}
			for token := range tokens {
				if !slices.Equal(work.Out[token], out[token]) {
					t.Fatalf("%v expert %d token %d: the pool's products differ from the serial ones", formats, index, token)
				}
			}
		}
	}
}

// BenchmarkDecodeExpert times one decode token's expert of Flash-Next's
// common layer on 16 spinning workers, a different one of 256 each time, so
// its weights come from memory as an expert on host's do (about 57 us on the
// 9950X, 36 us for one in cache).
func BenchmarkDecodeExpert(b *testing.B) {
	const pool = 256
	counts := make([]int, pool)
	for index := range counts {
		counts[index] = 1
	}
	experts := testExperts(b, testFormats[0], counts)
	workers := NewPool(16)
	defer workers.Close()
	workers.Spin(true)
	next := 0
	for b.Loop() {
		testcheck.NoError(b, workers.Layer(experts[next%pool:next%pool+1], testFormats[0], testHidden, testIntermediate, silu))
		next++
	}
}

// BenchmarkLayer times Flash-Next's common expert layer, IQ3_S gate and up
// with IQ4_NL down, for a prompt's host experts, 120 of 18 tokens each, and a
// decode token's, 3 of one, across 16 and 32 workers.
func BenchmarkLayer(b *testing.B) {
	for _, shape := range []struct {
		name    string
		experts int
		tokens  int
	}{{"prompt", 120, 18}, {"decode", 3, 1}} {
		counts := make([]int, shape.experts)
		for index := range counts {
			counts[index] = shape.tokens
		}
		experts := testExperts(b, testFormats[0], counts)
		for _, workers := range []int{16, 32} {
			b.Run(shape.name+"/"+map[int]string{16: "16", 32: "32"}[workers], func(b *testing.B) {
				workers := NewPool(workers)
				defer workers.Close()
				for b.Loop() {
					testcheck.NoError(b, workers.Layer(experts, testFormats[0], testHidden, testIntermediate, silu))
				}
			})
		}
	}
}
