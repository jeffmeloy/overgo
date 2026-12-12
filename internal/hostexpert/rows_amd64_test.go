//go:build amd64

package hostexpert

import (
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// kernelCase is a row kernel with weights and activations of Flash-Next's expert shape: a gate format's rows of the
// hidden width against Q8_K halves of a token's activations, a down format's of the intermediate width against Q8_0
// halves, tokensPerKernel halves each.
type kernelCase struct {
	name                                              string
	kernel                                            rowKernel
	weights                                           []byte
	depth, rows, values, weightBytes, activationBytes int
	activations                                       [][]byte
	scratch                                           *kernelScratch
}

// kernelCases are the kernels the row functions take on this processor, the IQ3_S kernel in each lane width the
// processor runs, and each format's scalar formula.
func kernelCases(t testing.TB) []kernelCase {
	t.Helper()
	weights := map[dtype.Type][]byte{}
	var gateHalves, downHalves [][]byte
	for _, formats := range testFormats {
		work := testExperts(t, formats, []int{splitParts})[0]
		weights[formats.Gate], weights[formats.Down] = work.Gate, work.Down
		gateHalves = nil
		for _, activations := range work.Activations {
			half := len(activations) / splitParts
			gateHalves = append(gateHalves, activations[:half], activations[half:])
		}
	}
	draws := rand.New(rand.NewPCG(testHidden, testIntermediate))
	for range splitParts {
		input := make([]float32, testIntermediate)
		for index := range input {
			input[index] = float32(draws.NormFloat64())
		}
		quantized := make([]byte, splitParts*testIntermediate/blockValues*q80BlockBytes)
		testcheck.NoError(t, quantizeSplitQ80(input, quantized))
		half := len(quantized) / splitParts
		downHalves = append(downHalves, quantized[:half], quantized[half:])
	}
	type namedKernel struct {
		name   string
		format dtype.Type
		kernel rowKernel
	}
	kernels := []namedKernel{
		{"iq4_xs", dtype.IQ4XS, iq4XSKernel()},
		{"iq4_xs/scalar", dtype.IQ4XS, scalarKernel(iq4XSDot)},
		{"iq3_s/avx2", dtype.IQ3S, vectorKernel(iq3SDots4, iq3SDots2, iq3SDots1, iq3SDot)},
		{"iq3_s/scalar", dtype.IQ3S, scalarKernel(iq3SDot)},
		{"iq4_nl", dtype.IQ4NL, iq4NLKernel()},
		{"iq4_nl/scalar", dtype.IQ4NL, scalarKernel(iq4NLDot)},
		{"q8_0", dtype.Q8_0, q80Kernel()},
		{"q8_0/scalar", dtype.Q8_0, scalarKernel(q80Dot)},
	}
	if avx512() {
		kernels = append(kernels, namedKernel{"iq3_s/avx512", dtype.IQ3S, vectorKernel(iq3SDots4Z, iq3SDots2Z, iq3SDots1Z, iq3SDot)})
	}
	cases := make([]kernelCase, 0, len(kernels))
	for _, kernel := range kernels {
		traits, _ := kernel.format.Traits()
		form := kernelCase{scratch: new(kernelScratch), name: kernel.name, kernel: kernel.kernel, weights: weights[kernel.format], depth: testHidden, rows: testIntermediate,
			values: int(traits.BlockSize), weightBytes: int(traits.TypeSize), activationBytes: q8KBlockBytes, activations: gateHalves}
		if slices.Contains(downFormats, kernel.format) {
			form.depth, form.rows, form.activationBytes, form.activations = testIntermediate, testHidden, q80BlockBytes, downHalves
		}
		cases = append(cases, form)
	}
	return cases
}

// run computes the case's rows against activations into out.
func (c kernelCase) run(activations [][]byte, out [][]float32) error {
	return rows(c.weights, c.depth, c.values, c.weightBytes, c.activationBytes, activations, out, 0, c.rows, c.kernel, c.scratch)
}

// outputs is tokens rows of the case's products.
func (c kernelCase) outputs(tokens int) [][]float32 {
	out := make([][]float32, tokens)
	for token := range out {
		out[token] = make([]float32, c.rows)
	}
	return out
}

// TestARowKernelAllocatesNothing holds the row functions to no allocation for each kernel and each group of one to
// tokensPerKernel tokens: a kernel's pointers to the tokens' activations and its products are the task's scratch.
// Arrays on the stack passed by pointer through the kernels' function values were moved to the heap on every call, one
// weight row a group: 520 million of the 556 million objects a Flash-Next decode test made.
func TestARowKernelAllocatesNothing(t *testing.T) {
	for _, kernel := range kernelCases(t) {
		for tokens := 1; tokens <= tokensPerKernel; tokens++ {
			out := kernel.outputs(tokens)
			var failure error
			if allocations := testing.AllocsPerRun(2, func() { failure = kernel.run(kernel.activations[:tokens], out) }); allocations != 0 {
				t.Errorf("%s, %d tokens: %v allocations computing %d rows", kernel.name, tokens, allocations, kernel.rows)
			}
			testcheck.NoError(t, failure)
		}
	}
}

// BenchmarkRows times each kernel over a Flash-Next expert matrix, its gate's 640 rows of 2,560 values or its down's
// 2,560 rows of 640, against groups of one to four halves of tokens, in rows a second.
func BenchmarkRows(b *testing.B) {
	for _, kernel := range kernelCases(b) {
		for tokens := 1; tokens <= tokensPerKernel; tokens++ {
			b.Run(kernel.name+"/"+strconv.Itoa(tokens), func(b *testing.B) {
				out := kernel.outputs(tokens)
				b.ReportAllocs()
				for b.Loop() {
					testcheck.NoError(b, kernel.run(kernel.activations[:tokens], out))
				}
				b.ReportMetric(float64(b.N*kernel.rows)/b.Elapsed().Seconds(), "rows/s")
			})
		}
	}
}

// TestATwoRowGroupMatchesTheFourRowKernel holds each format's two-row kernel, which a split decode token's two rows
// take (host-expert-pairs), to the four-row kernel's products of the same two rows, to the bit, in each format and
// lane width the processor runs (kernelCases): the pool's layer and its serial one group a token's rows differently, and both must
// give the same products. A decode token's expert had taken the four-row kernel with two repeats, 71 us where its one
// row had taken 54.
func TestATwoRowGroupMatchesTheFourRowKernel(t *testing.T) {
	t.Parallel()
	for _, kernel := range kernelCases(t) {
		first, second := kernel.activations[0], kernel.activations[1]
		two, four := kernel.outputs(splitParts), kernel.outputs(tokensPerKernel)
		testcheck.NoError(t, kernel.run([][]byte{first, second}, two))
		testcheck.NoError(t, kernel.run([][]byte{first, second, first, first}, four))
		for part := range splitParts {
			for row := range kernel.rows {
				if math.Float32bits(two[part][row]) != math.Float32bits(four[part][row]) {
					t.Fatalf("%s: the two-row kernel's product of row %d is %g, the four-row kernel's %g", kernel.name, row, two[part][row], four[part][row])
				}
			}
		}
	}
}
