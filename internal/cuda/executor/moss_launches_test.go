package executor

import (
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestAMOSSBlocksElementwiseChainsLaunchOnce holds the elementwise chains a MOSS block makes around its multiplies, built
// as the denoiser builds them (latentimage rotaryGraph.norm, modulate, rotate and joint), to one launch each
// (moss-fusion/neighbors): a block norm with its rounded weight, modulation scale and shift, and a head's norm with its
// weight; a gated residual sum; and a head's norm with its rotation. Each had been a launch a step, every step reading
// and writing the whole activation: the elementwise kernels took 45 ms of a depth control pass's 162 ms at 1024 x 576.
func TestAMOSSBlocksElementwiseChainsLaunchOnce(t *testing.T) {
	t.Parallel()
	const width, tokens, head, heads, epsilon = 96, 24, 128, 3, 1e-6
	chains := map[string]struct {
		build    func(b *tensor.Builder) []*tensor.Tensor
		launches int
	}{
		"a block norm and a head norm": {func(b *tensor.Builder) []*tensor.Tensor {
			round := b.BF16RoundNative
			stream := floatInput(b, "stream", width, tokens)
			weight, scale, shift := floatInput(b, "weight", width), floatInput(b, "scale", width), floatInput(b, "shift", width)
			queries, queryWeight := floatInput(b, "queries", head, heads, tokens), floatInput(b, "query_weight", head)
			normed := round(b.RMSNormNativeMean(stream, epsilon))
			modulated := round(b.Add(round(b.Multiply(round(b.Multiply(normed, weight)), scale)), shift))
			return []*tensor.Tensor{modulated, round(b.Multiply(round(b.RMSNormNativeMean(queries, epsilon)), queryWeight))}
		}, 2},
		"a gated residual sum": {func(b *tensor.Builder) []*tensor.Tensor {
			round := b.BF16RoundNative
			stream, update := floatInput(b, "stream", width, tokens), floatInput(b, "update", width, tokens)
			gate := floatInput(b, "gate", width)
			return []*tensor.Tensor{round(b.Add(stream, round(b.Multiply(update, gate))))}
		}, 1},
		"a head norm and its rotation": {func(b *tensor.Builder) []*tensor.Tensor {
			round := b.BF16RoundNative
			shape := tensor.MustShape(head, heads, tokens)
			query, weight := b.Input("query", dtype.F32, shape), floatInput(b, "weight", head)
			cosine, sine := floatInput(b, "cosine", head, 1, tokens), floatInput(b, "sine", head, 1, tokens)
			normed := round(b.Multiply(round(b.RMSNormNativeMean(query, epsilon)), weight))
			return []*tensor.Tensor{rotatedHeads(b, normed, cosine, sine, head, heads, tokens)}
		}, 1},
	}
	for name, chain := range chains {
		compiled := testcheck.Must(Compile(chain.build(tensor.NewBuilder())...))(t)
		if len(compiled.launches) != chain.launches {
			t.Errorf("%s compiles to %d launches; want %d", name, len(compiled.launches), chain.launches)
		}
	}
}

// TestAMOSSBlocksQueryAndKeyProductsNormAndRotateInTheirEpilogue holds a MOSS block's q and k chains, built as the
// denoiser builds them (latentimage rotaryGraph.joint, norm and rotate), to one launch each (moss-elementwise): an int8
// ConvRot projection of the block's modulated norm, whose heads are normalized with their weight and rotated, runs as
// the product alone, its epilogue scaling, normalizing and rotating each head before it writes it. Each chain had been
// two launches, the product's epilogue writing the heads and a kernel reading them back to normalize and rotate them:
// 10.5 ms of a depth control pass's 14.5 ms of elementwise kernels at 1024 x 576.
func TestAMOSSBlocksQueryAndKeyProductsNormAndRotateInTheirEpilogue(t *testing.T) {
	t.Parallel()
	const inner, head, heads, tokens, epsilon = 256, 128, 2, 24, 1e-6
	b := tensor.NewBuilder()
	round := b.BF16RoundNative
	stream := floatInput(b, "stream", inner, tokens)
	vector := func(name string, width uint64) *tensor.Tensor {
		return floatInput(b, name, width)
	}
	modulated := round(b.Add(round(b.Multiply(round(b.Multiply(round(b.RMSNormNativeMean(stream, epsilon)), vector("norm1", inner))),
		vector("scale", inner))), vector("shift", inner)))
	cosine, sine := floatInput(b, "cosine", head, 1, tokens), floatInput(b, "sine", head, 1, tokens)
	chain := func(name string) *tensor.Tensor {
		projected := b.MulMat(b.Input(name+".weight", dtype.I8ConvRot, tensor.MustShape(inner, head*heads)), modulated)
		normed := round(b.Multiply(round(b.RMSNormNativeMean(b.Reshape(projected, head, heads, tokens), epsilon)), vector(name+"_norm", head)))
		return rotatedHeads(b, normed, cosine, sine, head, heads, tokens)
	}
	compiled := testcheck.Must(Compile(chain("q"), chain("k")))(t)
	if len(compiled.launches) != 2 {
		t.Errorf("a block's q and k chains compile to %d launches; want 2, each projection's epilogue normalizing and rotating its heads", len(compiled.launches))
	}
}

// TestANormTwoRotationsReadIsComputedForBoth holds a MOSS head norm with its weight that two rotary embeddings read, each
// with its own tables (SQA-433), to three launches: the norm, stored, and each rotation of it. Neither rotation folds
// the norm in, which would leave the other reading heads no launch computes.
func TestANormTwoRotationsReadIsComputedForBoth(t *testing.T) {
	t.Parallel()
	const width, heads, tokens, epsilon = 128, 3, 12, 1e-6
	b := tensor.NewBuilder()
	round := b.BF16RoundNative
	query, weight := floatInput(b, "query", width, heads, tokens), floatInput(b, "weight", width)
	normed := round(b.Multiply(round(b.RMSNormNativeMean(query, epsilon)), weight))
	rotated := func(name string) *tensor.Tensor {
		cosine := floatInput(b, name+".cosine", width, 1, tokens)
		sine := floatInput(b, name+".sine", width, 1, tokens)
		return rotatedHeads(b, normed, cosine, sine, width, heads, tokens)
	}
	compiled := testcheck.Must(Compile(rotated("a"), rotated("b")))(t)
	if len(compiled.launches) != 3 {
		t.Errorf("a norm two rotations read compiles to %d launches; want 3, the norm stored and each rotation of it", len(compiled.launches))
	}
}

// rotatedHeads is normed's heads of width head turned by a rotary embedding's tables as the MOSS denoiser builds it: each
// head's second half negated ahead of its first, the heads times cosine added to that times sine, every product and
// the sum rounded.
func rotatedHeads(b *tensor.Builder, normed, cosine, sine *tensor.Tensor, head, heads, tokens uint64) *tensor.Tensor {
	round := b.BF16RoundNative
	part := func(start uint64) *tensor.Tensor {
		return b.Reshape(b.GroupSlice(normed, start, head/2, tensor.SingletonExtent, head/2), head/2, heads, tokens)
	}
	turned := b.Concat(b.Scale(part(head/2), -tensor.UnitScale), part(0), tensor.FirstOffset)
	return round(b.Add(round(b.Multiply(normed, cosine)), round(b.Multiply(turned, sine))))
}
