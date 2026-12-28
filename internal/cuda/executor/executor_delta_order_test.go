//go:build cudatest

package executor

import (
	"context"
	"math/big"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestThePromptDeltaRecurrenceMatchesStratas holds the key-head recurrence a prompt takes to the bits of Strata's order
// (gdn_rec_kh_kernel): a token's key product summed a row group at a time, each group's rows in one fused multiply-add
// chain, the groups added in order, then each state row updated by its decay's fused multiply-add onto the product of
// its key and the token's delta. Under unit decays, which the fast exponential gives exactly, every step is
// reproducible on the host, so the state after a prompt of three value heads a key head over a partial staged block is
// compared bit for bit; decaying the state in a pass of its own, as the kernel had, adds each update in one rounding
// and leaves other bits.
func TestThePromptDeltaRecurrenceMatchesStratas(t *testing.T) {
	// Serial: device fixtures share the one card.
	const width, keyHeads, heads, tokens, groups = 128, 1, 3, 17, 4
	builder := tensor.NewBuilder()
	q := floatInput(builder, "q", width, keyHeads, tokens, 1)
	k := floatInput(builder, "k", width, keyHeads, tokens, 1)
	v := floatInput(builder, "v", width, heads, tokens, 1)
	gate := floatInput(builder, "gate", 1, heads, tokens, 1)
	beta := floatInput(builder, "beta", 1, heads, tokens, 1)
	state := floatInput(builder, "state", width, width, heads, 1)
	output := builder.GatedDeltaNet(q, k, v, gate, beta, state)
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		q:     patternedValue(q.Shape, 7, 0.008, -0.015),
		k:     patternedValue(k.Shape, 11, 0.006, -0.01),
		v:     patternedValue(v.Shape, 13, 0.09, 0.03),
		gate:  {Shape: gate.Shape, Data: make([]float32, heads*tokens)},
		beta:  patternedValue(beta.Shape, 3, 0.03, 0.4),
		state: patternedValue(state.Shape, 17, 0.004, -0.007),
	}
	got := testcheck.Must(newFixtureExecutor(t).Execute(context.WithoutCancel(t.Context()), []*tensor.Tensor{output}, feeds))(t)
	// fused is one rounding of a*b+c, exact before it.
	fused := func(a, b, c float32) float32 {
		product := new(big.Float).SetPrec(big.MaxPrec).Mul(big.NewFloat(float64(a)), big.NewFloat(float64(b)))
		sum, _ := product.Add(product, big.NewFloat(float64(c))).Float32()
		return sum
	}
	keys, values, betas := feeds[k].Data, feeds[v].Data, feeds[beta].Data
	want := append([]float32(nil), feeds[state].Data...)
	rows := width / groups
	for head := range heads {
		for column := range width {
			s := want[(head*width+column)*width:][:width]
			for token := range tokens {
				key := keys[token*width:][:width]
				dot := float32(0)
				for group := range groups {
					product := float32(0)
					for row := group * rows; row < (group+1)*rows; row++ {
						product = fused(s[row], key[row], product)
					}
					dot += product
				}
				delta := (values[(token*heads+head)*width+column] - dot) * betas[token*heads+head]
				for row := range width {
					s[row] = fused(1, s[row], float32(key[row]*delta))
				}
			}
		}
	}
	attention := width * heads * tokens
	compareBits(t, got[output].Data[attention:], want)
}

// checkDeltaProduct checks the square path, the 64 by 32 three-update
// state, and a row wider than the register kernel with per-column decay.
func checkDeltaProduct(t *testing.T) {
	const keyHeads, heads, tokens, sequences = 2, 4, 3, 2
	for _, dims := range [][4]uint64{{4, 4, 1, 1}, {4, 4, 3, 1}, {64, 32, 3, 1}, {257, 3, 2, 257}} {
		kw, vw, updates, gw := dims[0], dims[1], dims[2], dims[3]
		builder := tensor.NewBuilder()
		q := floatInput(builder, "q", kw, keyHeads, tokens, sequences)
		k := floatInput(builder, "k", kw, keyHeads, tokens*updates, sequences)
		v := floatInput(builder, "v", vw, heads, tokens*updates, sequences)
		gate := floatInput(builder, "gate", gw, heads, tokens, sequences)
		beta := floatInput(builder, "beta", 1, heads, tokens*updates, sequences)
		state := floatInput(builder, "state", kw, vw, heads, sequences)
		prompt := builder.GatedDeltaNetRepeatInterleave(q, k, v, gate, beta, state)
		testcheck.NoError(t, builder.Err())
		feeds := map[*tensor.Tensor]reference.Value{
			q:     patternedValue(q.Shape, 7, 1.0/128, 0),
			k:     patternedValue(k.Shape, 11, 1.0/128, 0),
			v:     patternedValue(v.Shape, 13, 1.0/16, 0),
			gate:  patternedValue(gate.Shape, 5, 1.0/128, -.125),
			beta:  patternedValue(beta.Shape, 3, 1.0/64, .5),
			state: patternedValue(state.Shape, 17, 1.0/64, 0),
		}
		if kw == vw {
			// With unit decay, one-hot keys and beta 1/2, each update
			// adds at most one fractional bit to the initial six. Q has
			// seven fractional bits and the four-term dot fits in F32.
			clear(feeds[gate].Data)
			clear(feeds[k].Data)
			for i := range uint64(len(feeds[k].Data)) / kw {
				feeds[k].Data[i*kw+i%kw] = 1
			}
			for i := range feeds[beta].Data {
				feeds[beta].Data[i] = .5
			}
			checkCUDAGraph(t, feeds, bitExactGraphCheck(prompt))
			continue
		}
		// Four active columns span lanes and include the last shard.
		for _, node := range []*tensor.Tensor{q, k} {
			for i := range feeds[node].Data {
				switch uint64(i) % kw {
				case 0, 1, kw / 2, kw - 1:
				default:
					feeds[node].Data[i] = 0
				}
			}
		}
		outputs := []*tensor.Tensor{prompt}
		row := vw * heads
		for seq := range uint64(sequences) {
			prior := builder.FlatSlice(state, seq*kw*row, kw, vw, heads, 1)
			for token := range uint64(tokens) {
				step := func(node *tensor.Tensor) *tensor.Tensor {
					d := node.Shape.Dims
					n := d[2] / tokens
					return builder.FlatSlice(node, (seq*tokens+token)*d[0]*d[1]*n, d[0], d[1], n, 1)
				}
				decode := builder.GatedDeltaNetRepeatInterleave(step(q), step(k), step(v), step(gate), step(beta), prior)
				prior = builder.FlatSlice(decode, row, kw, vw, heads, 1)
				outputs = append(outputs, decode)
			}
		}
		testcheck.NoError(t, builder.Err())
		// Each side rounds four dot terms, subtraction, beta, product and
		// sum per update. Count the decay product and up to two ulps
		// (four roundings) for CUDA __expf on |gate| < 1/4 per token,
		// then the query dot, reciprocal root and scale product. Absolute
		// terms stay below 1: start < .15 and add at most (.57+.3)*.65*
		// .071 per update for nine updates, since |Q|₁ and |K|₁ < .3.
		const dot, decay, read = 4, 1 + 4, 4 + 4 + 1
		count := 2 * (tokens*(decay+int(updates)*(dot+4)) + read)
		bound := testcheck.MixedRoundingBound(count, 2*(tokens+2), 1)
		got := checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, bound)...)
		all := got[prompt].Data
		for i, step := range outputs[1:] {
			at := uint64(i) * row
			compareBits(t, got[step].Data[:row], all[at:at+row])
			if (i+1)%tokens == 0 {
				at = (tokens*sequences + uint64(i/tokens)*kw) * row
				compareBits(t, got[step].Data[row:], all[at:at+kw*row])
			}
		}
	}
}
