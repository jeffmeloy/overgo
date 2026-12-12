//go:build amd64

package hostexpert

import "sync"

// The AVX2 kernels (rows_amd64.s): a row's blocks against the activations of
// tokensPerKernel tokens, of two (a split token's rows, quantizeSplitQ8K) or of one, Strata's iq_avx2 scheme. Each 32-value
// chunk of codes is looked up in the codebook once, its magnitudes multiplied
// by the activations carrying its signs, IQ4_XS's sub-block scale folded into
// the integer sums, and a block's float scales applied once a block.
//
//go:noescape
func iq4XSDots4(row *byte, blocks int, activations *[tokensPerKernel]*byte, results *[tokensPerKernel]float32)

//go:noescape
func iq4XSDots2(row *byte, blocks int, activations *[tokensPerKernel]*byte, results *[tokensPerKernel]float32)

//go:noescape
func iq4XSDots1(row *byte, blocks int, activation *byte) float32

//go:noescape
func iq4NLDots4(row *byte, blocks int, activations *[tokensPerKernel]*byte, results *[tokensPerKernel]float32)

//go:noescape
func iq4NLDots2(row *byte, blocks int, activations *[tokensPerKernel]*byte, results *[tokensPerKernel]float32)

//go:noescape
func iq4NLDots1(row *byte, blocks int, activation *byte) float32

//go:noescape
func iq3SDots4(row *byte, blocks int, activations *[tokensPerKernel]*byte, results *[tokensPerKernel]float32)

//go:noescape
func iq3SDots2(row *byte, blocks int, activations *[tokensPerKernel]*byte, results *[tokensPerKernel]float32)

//go:noescape
func iq3SDots1(row *byte, blocks int, activation *byte) float32

// iq3SDots4Z and iq3SDots1Z are the IQ3_S kernels in 512-bit lanes (rows_avx512_amd64.s), where the processor runs
// them: a 64-value chunk decoded once and its signs a mask, Strata's iq_avx512 scheme.
//
//go:noescape
func iq3SDots4Z(row *byte, blocks int, activations *[tokensPerKernel]*byte, results *[tokensPerKernel]float32)

//go:noescape
func iq3SDots2Z(row *byte, blocks int, activations *[tokensPerKernel]*byte, results *[tokensPerKernel]float32)

//go:noescape
func iq3SDots1Z(row *byte, blocks int, activation *byte) float32

//go:noescape
func q80Dots4(row *byte, blocks int, activations *[tokensPerKernel]*byte, results *[tokensPerKernel]float32)

//go:noescape
func q80Dots2(row *byte, blocks int, activations *[tokensPerKernel]*byte, results *[tokensPerKernel]float32)

//go:noescape
func q80Dots1(row *byte, blocks int, activation *byte) float32

// cpuid and xgetbv read the processor's features and the state the system
// saves for it.
func cpuid(leaf, subleaf uint32) (eax, ebx, ecx, edx uint32)

func xgetbv() (eax, edx uint32)

// The feature bits the kernels need: CPUID leaf 1's FMA, OSXSAVE, AVX and
// F16C in ECX; leaf 7's AVX2 in EBX; and XCR0's SSE and AVX state.
const (
	leafFeatures         = 1
	leafExtendedFeatures = 7
	ecxFMA               = 1 << 12
	ecxOSXSAVE           = 1 << 27
	ecxAVX               = 1 << 28
	ecxF16C              = 1 << 29
	ebxAVX2              = 1 << 5
	xcr0SSEAVX           = 0b110
	// ebxAVX512F and ebxAVX512BW are leaf 7's 512-bit lanes and their byte and word instructions, and xcr0AVX512
	// the opmask and upper ZMM state the system must save with SSE's and AVX's.
	ebxAVX512F  = 1 << 16
	ebxAVX512BW = 1 << 30
	xcr0AVX512  = 0b1110_0110
)

// avx512 reports whether the processor and the system run the 512-bit kernels.
var avx512 = sync.OnceValue(func() bool {
	if !avx2() {
		return false
	}
	if state, _ := xgetbv(); state&xcr0AVX512 != xcr0AVX512 {
		return false
	}
	_, extended, _, _ := cpuid(leafExtendedFeatures, 0)
	return extended&(ebxAVX512F|ebxAVX512BW) == ebxAVX512F|ebxAVX512BW
})

// avx2 reports whether the processor and the system run the kernels.
var avx2 = sync.OnceValue(func() bool {
	if maximum, _, _, _ := cpuid(0, 0); maximum < leafExtendedFeatures {
		return false
	}
	_, _, features, _ := cpuid(leafFeatures, 0)
	needed := uint32(ecxFMA | ecxOSXSAVE | ecxAVX | ecxF16C)
	if features&needed != needed {
		return false
	}
	if state, _ := xgetbv(); state&xcr0SSEAVX != xcr0SSEAVX {
		return false
	}
	_, extended, _, _ := cpuid(leafExtendedFeatures, 0)
	return extended&ebxAVX2 != 0
})

var (
	iq4XSKernel = sync.OnceValue(func() rowKernel {
		return vectorKernel(iq4XSDots4, iq4XSDots2, iq4XSDots1, iq4XSDot)
	})
	iq4NLKernel = sync.OnceValue(func() rowKernel {
		return vectorKernel(iq4NLDots4, iq4NLDots2, iq4NLDots1, iq4NLDot)
	})
	iq3SKernel = sync.OnceValue(iq3SVector)
	q80Kernel  = sync.OnceValue(func() rowKernel {
		return vectorKernel(q80Dots4, q80Dots2, q80Dots1, q80Dot)
	})
)

// iq3SVector is the IQ3_S kernel in 512-bit lanes where the processor runs them, whose grid lookups bound the AVX2
// kernel's rate, and the AVX2 kernel elsewhere.
func iq3SVector() rowKernel {
	if avx512() {
		return vectorKernel(iq3SDots4Z, iq3SDots2Z, iq3SDots1Z, iq3SDot)
	}
	return vectorKernel(iq3SDots4, iq3SDots2, iq3SDots1, iq3SDot)
}

// vectorKernel is the AVX2 kernel where the processor runs it and the scalar formula elsewhere. A group of two, a
// split decode token's rows, takes the two-row kernel, which decodes each weight block once for both where the
// four-row one computed two repeats beside them (host-expert-pairs); a group of three repeats its first token in the
// empty place. The tokens' activations and products are the task's scratch: arrays on the stack, passed by pointer
// through the function values, were moved to the heap on every call.
func vectorKernel(four, two func(*byte, int, *[tokensPerKernel]*byte, *[tokensPerKernel]float32), one func(*byte, int, *byte) float32,
	dot func(row, activations []byte, blocks int) float32) rowKernel {
	if !avx2() {
		return scalarKernel(dot)
	}
	return func(row []byte, blocks int, activations [][]byte, scratch *kernelScratch) {
		if len(activations) == 1 {
			scratch.results[0] = one(&row[0], blocks, &activations[0][0])
			return
		}
		for index := range scratch.pointers {
			scratch.pointers[index] = &activations[min(index, len(activations)-1)][0]
		}
		if len(activations) == splitParts {
			two(&row[0], blocks, &scratch.pointers, &scratch.results)
			return
		}
		four(&row[0], blocks, &scratch.pointers, &scratch.results)
	}
}
