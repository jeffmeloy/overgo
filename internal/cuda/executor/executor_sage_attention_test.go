//go:build cudatest

package executor

import (
	"bytes"
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"
	"os"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/kernel"
	"overgo/internal/processmeasure"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/workflowclock"
)

// The 8-bit attention's tolerances (eight-bit-attention/kernel). Against exact attention in F64, a cosine similarity of
// at least 0.999. Against its own algorithm computed in F64 (the same INT8 Q and smoothed K per 64-token block, the
// same online softmax over 64-key tiles, P times 448 and V per channel rounded to FP8 E4M3), a relative L1 error of at
// most 0.001: a kernel computing that algorithm departs from it only by its F32 arithmetic and by its FP22 tensor-core
// accumulator over one key tile, near 2^-13 of an output, while a fault of layout or scale moves whole terms. The
// relative L1 error against exact attention is not held here: E4M3's three mantissa bits set it, which the held-out
// suite judges, and SageAttention2 (arXiv 2411.10958) prints no figure for INT8 Q.K with FP8 P.V to hold it to.
const (
	sageMinimumCosine        = 0.999
	sageMaximumAlgorithmL1   = 0.001
	sageWidth, sageBlock     = 128, 64
	sageProbabilityRange     = 448.0
	sageQuantisedRange       = 127.0
	sageSampledRowsEveryNth  = 5
	sageMaskedTrailingTokens = 40
)

// sageGeometry is one attention's shape: query and key/value heads, query and key/value tokens, sequences, and whether
// a key bias masks padded keys.
type sageGeometry struct {
	queryHeads, keyValueHeads, queryTokens, keyValueTokens, sequences uint32
	masked                                                            bool
}

// shape is the geometry as the launch takes it.
func (geometry sageGeometry) shape() eightBitGeometry {
	return eightBitGeometry{queryHeads: geometry.queryHeads, keyValueHeads: geometry.keyValueHeads,
		queryTokens: geometry.queryTokens, keyValueTokens: geometry.keyValueTokens, sequences: geometry.sequences}
}

// TestEightBitAttentionMatchesTheReferenceWithinItsTolerance holds the 8-bit attention (eight-bit-attention/kernel) to
// exact attention and to its own algorithm, both in F64, over the head layouts of the models it serves, each at head
// width 128: Wan's self- and cross-attention, two sequences as its guidance runs them, and a few query rows over the
// 32760 keys of its 81-frame 832x480 clip, where an accumulator that loses a little at every key tile would lose most;
// Krea's 48 query heads over 12 key/value heads with a key bias masking padded keys; MOSS's 24 heads; SenseNova's 32
// query heads over 8. Token counts that are no multiple of 64 hold the partial blocks, and K carries a mean per
// channel, which its smoothing takes away. Over the outputs of every fifth query row, the cosine similarity to exact
// attention and the relative L1 error to the algorithm meet the tolerances.
func TestEightBitAttentionMatchesTheReferenceWithinItsTolerance(t *testing.T) {
	cuda := newFixtureExecutor(t)
	for name, geometry := range map[string]sageGeometry{
		"Wan self-attention":  {queryHeads: 12, keyValueHeads: 12, queryTokens: 1000, keyValueTokens: 1000, sequences: 2},
		"Wan cross-attention": {queryHeads: 12, keyValueHeads: 12, queryTokens: 1000, keyValueTokens: 512, sequences: 2},
		"Wan's whole clip":    {queryHeads: 12, keyValueHeads: 12, queryTokens: 128, keyValueTokens: 32760, sequences: 1},
		"Krea":                {queryHeads: 48, keyValueHeads: 12, queryTokens: 512, keyValueTokens: 600, sequences: 1, masked: true},
		"MOSS":                {queryHeads: 24, keyValueHeads: 24, queryTokens: 1024, keyValueTokens: 1024, sequences: 1},
		"SenseNova":           {queryHeads: 32, keyValueHeads: 8, queryTokens: 515, keyValueTokens: 515, sequences: 1},
	} {
		t.Run(name, func(t *testing.T) { sageAgreement(t, cuda, geometry) })
	}
}

func sageAgreement(t *testing.T, cuda *Executor, geometry sageGeometry) {
	draws := rand.New(rand.NewPCG(uint64(geometry.queryHeads), uint64(geometry.keyValueTokens)))
	queryCount := int(geometry.sequences * geometry.queryTokens * geometry.queryHeads * sageWidth)
	keyCount := int(geometry.sequences * geometry.keyValueTokens * geometry.keyValueHeads * sageWidth)
	query, key, value := make([]float32, queryCount), make([]float32, keyCount), make([]float32, keyCount)
	for index := range query {
		query[index] = float32(draws.NormFloat64())
	}
	for index := range key {
		channel := index % sageWidth
		key[index] = float32(draws.NormFloat64()) + float32(channel%7) - 3
		value[index] = float32(draws.NormFloat64())
	}
	bias := make([]float32, geometry.keyValueTokens)
	if geometry.masked {
		for token := range bias {
			if token >= len(bias)-sageMaskedTrailingTokens {
				bias[token] = -1e9
			}
		}
	}
	scale := float32(1 / math.Sqrt(sageWidth))

	buffers := newStrataDevice(t, cuda)
	defer buffers.release(t)
	queryBuffer, keyBuffer, valueBuffer := buffers.upload(t, float32Bytes(query)), buffers.upload(t, float32Bytes(key)), buffers.upload(t, float32Bytes(value))
	var biasBuffer driver.DevicePtr
	if geometry.masked {
		biasBuffer = buffers.upload(t, float32Bytes(bias))
	}
	outputBuffer := buffers.zeros(t, queryCount*4)
	staging := buffers.zeros(t, int(geometry.shape().stagingBytes()))
	buffers.run(t, func(state *device.State, functions functionSet) error {
		return launchEightBitAttentionKernels(state, functions, queryBuffer, keyBuffer, valueBuffer, biasBuffer, outputBuffer, staging,
			geometry.shape(), scale)
	})
	output := float32s(buffers.read(t, outputBuffer, queryCount*4))

	algorithm := newSageAlgorithm(query, key, value, bias, geometry, scale)
	exact, quantised := make([]float64, sageWidth), make([]float64, sageWidth)
	var toExact, toAlgorithm, algorithmToExact sageAgreementOf
	for sequence := range geometry.sequences {
		for row := uint32(0); row < geometry.queryTokens; row += sageSampledRowsEveryNth {
			for head := range geometry.queryHeads {
				algorithm.exact(sequence, row, head, exact)
				algorithm.quantised(sequence, row, head, quantised)
				queryAt := ((sequence*geometry.queryTokens+row)*geometry.queryHeads + head) * sageWidth
				for channel := range uint32(sageWidth) {
					got := float64(output[queryAt+channel])
					toExact.add(got, exact[channel])
					toAlgorithm.add(got, quantised[channel])
					algorithmToExact.add(quantised[channel], exact[channel])
				}
			}
		}
	}
	t.Logf("against exact attention: the kernel a cosine similarity of %.6f and a relative L1 error of %.4f, its algorithm %.6f and %.4f; against its algorithm, a relative L1 error of %.6f",
		toExact.cosine(), toExact.relative(), algorithmToExact.cosine(), algorithmToExact.relative(), toAlgorithm.relative())
	if !(toExact.cosine() >= sageMinimumCosine) {
		t.Errorf("the 8-bit attention reads a cosine similarity of %.6f to exact attention; the tolerance is %g", toExact.cosine(), sageMinimumCosine)
	}
	if !(toAlgorithm.relative() <= sageMaximumAlgorithmL1) {
		t.Errorf("the 8-bit attention departs from its own algorithm computed in F64 by a relative L1 error of %.6f; the tolerance is %g",
			toAlgorithm.relative(), sageMaximumAlgorithmL1)
	}
}

// sageAgreementOf gathers two outputs' agreement over many values: their dot product and norms for the cosine
// similarity, and their absolute difference over the reference's magnitude for the relative L1 error.
type sageAgreementOf struct{ dot, gotNorm, wantNorm, difference, magnitude float64 }

func (agreement *sageAgreementOf) add(got, want float64) {
	agreement.dot += got * want
	agreement.gotNorm += got * got
	agreement.wantNorm += want * want
	agreement.difference += math.Abs(got - want)
	agreement.magnitude += math.Abs(want)
}

func (agreement sageAgreementOf) cosine() float64 {
	return agreement.dot / math.Sqrt(agreement.gotNorm*agreement.wantNorm)
}

func (agreement sageAgreementOf) relative() float64 {
	return agreement.difference / agreement.magnitude
}

// sageAlgorithm holds an attention's inputs and their quantisation as the kernel's launches make it, for exact
// attention and the 8-bit algorithm computed in F64.
type sageAlgorithm struct {
	geometry                                        sageGeometry
	query, key, value, bias                         []float32
	scale                                           float64
	queryCodes, keyCodes                            []int8
	valueCodes, queryScales, keyScales, valueScales []float32
	scores                                          []float64
}

func newSageAlgorithm(query, key, value, bias []float32, geometry sageGeometry, scale float32) *sageAlgorithm {
	keyMean := make([]float32, geometry.sequences*geometry.keyValueHeads*sageWidth)
	for sequence := range geometry.sequences {
		for head := range geometry.keyValueHeads {
			for channel := range uint32(sageWidth) {
				sum := 0.0
				for token := range geometry.keyValueTokens {
					sum += float64(key[((sequence*geometry.keyValueTokens+token)*geometry.keyValueHeads+head)*sageWidth+channel])
				}
				keyMean[(sequence*geometry.keyValueHeads+head)*sageWidth+channel] = float32(sum / float64(geometry.keyValueTokens))
			}
		}
	}
	algorithm := &sageAlgorithm{geometry: geometry, query: query, key: key, value: value, bias: bias, scale: float64(scale),
		scores: make([]float64, geometry.keyValueTokens)}
	algorithm.queryCodes, algorithm.queryScales = sageQuantiseBlocks(query, nil, geometry.queryHeads, geometry.queryTokens, geometry.sequences)
	algorithm.keyCodes, algorithm.keyScales = sageQuantiseBlocks(key, keyMean, geometry.keyValueHeads, geometry.keyValueTokens, geometry.sequences)
	algorithm.valueCodes, algorithm.valueScales = sageQuantiseChannels(value, geometry.keyValueHeads, geometry.keyValueTokens, geometry.sequences)
	return algorithm
}

// sageQuantiseBlocks is sage_quantize_i8_f32: each 64-token block of each head as INT8 against its absolute maximum
// over 127, the head's channel means subtracted first where mean is given.
func sageQuantiseBlocks(x, mean []float32, heads, tokens, sequences uint32) ([]int8, []float32) {
	blocks := (tokens + sageBlock - 1) / sageBlock
	codes, scales := make([]int8, len(x)), make([]float32, sequences*heads*blocks)
	for sequence := range sequences {
		for head := range heads {
			shifted := func(token, channel uint32) float32 {
				at := ((sequence*tokens+token)*heads + head) * sageWidth
				if mean == nil {
					return x[at+channel]
				}
				return x[at+channel] - mean[(sequence*heads+head)*sageWidth+channel]
			}
			for block := range blocks {
				first, last := block*sageBlock, min(block*sageBlock+sageBlock, tokens)
				maximum := float32(0)
				for token := first; token < last; token++ {
					for channel := range uint32(sageWidth) {
						maximum = max(maximum, float32(math.Abs(float64(shifted(token, channel)))))
					}
				}
				scale := max(maximum, 1e-20) / sageQuantisedRange
				scales[(sequence*heads+head)*blocks+block] = scale
				for token := first; token < last; token++ {
					for channel := range uint32(sageWidth) {
						code := math.RoundToEven(float64(shifted(token, channel) / scale))
						codes[((sequence*tokens+token)*heads+head)*sageWidth+channel] = int8(max(-sageQuantisedRange, min(sageQuantisedRange, code)))
					}
				}
			}
		}
	}
	return codes, scales
}

// sageQuantiseChannels is sage_quantize_v_fp8_f32: each channel of each head's values as FP8 E4M3 against its absolute
// maximum over 448, the codes kept in the values' own layout as the values they stand for.
func sageQuantiseChannels(value []float32, heads, tokens, sequences uint32) ([]float32, []float32) {
	codes, scales := make([]float32, len(value)), make([]float32, sequences*heads*sageWidth)
	for sequence := range sequences {
		for head := range heads {
			for channel := range uint32(sageWidth) {
				maximum := float32(0)
				for token := range tokens {
					maximum = max(maximum, float32(math.Abs(float64(value[((sequence*tokens+token)*heads+head)*sageWidth+channel]))))
				}
				scale := max(maximum, 1e-20) / sageProbabilityRange
				scales[(sequence*heads+head)*sageWidth+channel] = scale
				for token := range tokens {
					at := ((sequence*tokens+token)*heads+head)*sageWidth + channel
					codes[at] = float32(sageE4M3(float64(value[at] / scale)))
				}
			}
		}
	}
	return codes, scales
}

// sageE4M3 rounds x to the nearest FP8 E4M3 value, ties to even, saturating at 448, as __nv_cvt_float_to_fp8 does with
// __NV_SATFINITE: three mantissa bits, the smallest normal 2^-6 and subnormals in steps of 2^-9.
func sageE4M3(x float64) float64 {
	magnitude := math.Abs(x)
	if magnitude >= sageProbabilityRange {
		return math.Copysign(sageProbabilityRange, x)
	}
	_, exponent := math.Frexp(magnitude)
	step := math.Ldexp(1, max(exponent-4, -9))
	return math.Copysign(math.RoundToEven(magnitude/step)*step, x)
}

// exact writes into out exact attention's output for one query row of one head, in F64.
func (algorithm *sageAlgorithm) exact(sequence, row, head uint32, out []float64) {
	geometry := algorithm.geometry
	keyHead := head / (geometry.queryHeads / geometry.keyValueHeads)
	queryAt := ((sequence*geometry.queryTokens+row)*geometry.queryHeads + head) * sageWidth
	maximum := math.Inf(-1)
	for token := range geometry.keyValueTokens {
		keyAt := ((sequence*geometry.keyValueTokens+token)*geometry.keyValueHeads + keyHead) * sageWidth
		score := 0.0
		for channel := range uint32(sageWidth) {
			score += float64(algorithm.query[queryAt+channel]) * float64(algorithm.key[keyAt+channel])
		}
		algorithm.scores[token] = score*algorithm.scale + float64(algorithm.bias[token])
		maximum = max(maximum, algorithm.scores[token])
	}
	total := 0.0
	clear(out)
	for token := range geometry.keyValueTokens {
		weight := math.Exp(algorithm.scores[token] - maximum)
		total += weight
		valueAt := ((sequence*geometry.keyValueTokens+token)*geometry.keyValueHeads + keyHead) * sageWidth
		for channel := range uint32(sageWidth) {
			out[channel] += weight * float64(algorithm.value[valueAt+channel])
		}
	}
	for channel := range out {
		out[channel] /= total
	}
}

// quantised writes into out the 8-bit algorithm's output for one query row of one head, in F64: scores from the INT8
// codes and their block scales, the softmax online over 64-key tiles in base 2, each tile's probabilities times 448
// rounded to E4M3 against the running maximum and multiplied with V's E4M3 codes, the sum of the unrounded
// probabilities dividing at the end, with V's channel scales.
func (algorithm *sageAlgorithm) quantised(sequence, row, head uint32, out []float64) {
	geometry := algorithm.geometry
	keyHead := head / (geometry.queryHeads / geometry.keyValueHeads)
	queryBlocks := (geometry.queryTokens + sageBlock - 1) / sageBlock
	keyBlocks := (geometry.keyValueTokens + sageBlock - 1) / sageBlock
	queryAt := ((sequence*geometry.queryTokens+row)*geometry.queryHeads + head) * sageWidth
	queryScale := float64(algorithm.queryScales[(sequence*geometry.queryHeads+head)*queryBlocks+row/sageBlock])
	maximum, sum := math.Inf(-1), 0.0
	clear(out)
	for block := range keyBlocks {
		first, last := block*sageBlock, min(block*sageBlock+sageBlock, geometry.keyValueTokens)
		scoreScale := queryScale * float64(algorithm.keyScales[(sequence*geometry.keyValueHeads+keyHead)*keyBlocks+block]) * algorithm.scale
		next := maximum
		for token := first; token < last; token++ {
			keyAt := ((sequence*geometry.keyValueTokens+token)*geometry.keyValueHeads + keyHead) * sageWidth
			product := int32(0)
			for channel := range uint32(sageWidth) {
				product += int32(algorithm.queryCodes[queryAt+channel]) * int32(algorithm.keyCodes[keyAt+channel])
			}
			algorithm.scores[token] = (float64(product)*scoreScale + float64(algorithm.bias[token])) / math.Ln2
			next = max(next, algorithm.scores[token])
		}
		correction := math.Exp2(maximum - next)
		sum *= correction
		for channel := range out {
			out[channel] *= correction
		}
		for token := first; token < last; token++ {
			probability := math.Exp2(algorithm.scores[token] - next)
			sum += probability
			code := sageE4M3(probability * sageProbabilityRange)
			valueAt := ((sequence*geometry.keyValueTokens+token)*geometry.keyValueHeads + keyHead) * sageWidth
			for channel := range uint32(sageWidth) {
				out[channel] += code * float64(algorithm.valueCodes[valueAt+channel])
			}
		}
		maximum = next
	}
	for channel := range uint32(sageWidth) {
		out[channel] *= float64(algorithm.valueScales[(sequence*geometry.keyValueHeads+keyHead)*sageWidth+channel]) / (sum * sageProbabilityRange)
	}
}

// TestWanSchedulingVerdictUsesMeasuredShapesAndParity checks the measured schedule on
// the self and text layouts that actually ran. Timing decides the schedule offline.
func TestWanSchedulingVerdictUsesMeasuredShapesAndParity(t *testing.T) {
	name := kernelFunctionNames[kernelAttentionSage128F32]
	// Output parity alone cannot tell a synchronous kernel from an overlapped
	// one. Each product must have a copy group issued since the last wait.
	_, start, found := bytes.Cut(kernel.OpsF32PTX, []byte(".entry "+name+"("))
	body, _, closed := bytes.Cut(start, []byte("\n}"))
	if !found || !closed {
		t.Fatalf("missing PTX body for %s", name)
	}
	for _, product := range []string{".s32.s8.s8.s32", ".f32.e4m3.e4m3.f32"} {
		before, _, present := bytes.Cut(body, []byte(product))
		wait := bytes.LastIndex(before, []byte("cp.async.wait_group"))
		commit := bytes.LastIndex(before, []byte("cp.async.commit_group"))
		if !present || wait < 0 || commit <= wait || !bytes.Contains(before[wait:commit], []byte(".shared.global")) {
			t.Fatalf("%s has no outstanding copy during %s", name, product)
		}
	}
	raw := testcheck.Must(os.ReadFile("../../scorecard/wan_site_time.jsonl"))(t)
	seen := make(map[processmeasure.AttentionShape]bool)
	cuda := newFixtureExecutor(t)
	for line := range bytes.Lines(raw) {
		var timing workflowclock.Timing
		testcheck.NoError(t, strictjson.DecodeBytes(line, &timing))
		for _, run := range timing.Runs {
			for _, section := range run.Sections {
				for _, launch := range section.Launches {
					if launch.Kernel != name || launch.Phase != processmeasure.LaunchPhaseKernel {
						continue
					}
					if launch.Attention == nil || launch.Launches <= 0 || launch.Milliseconds <= 0 || !timing.Committed {
						t.Fatalf("unmeasured launch at %s: %+v", timing.At, launch)
					}
					shape := *launch.Attention
					if seen[shape] {
						continue
					}
					seen[shape] = true
					t.Run(fmt.Sprintf("q%d-k%d", shape.QueryTokens, shape.KeyTokens), func(t *testing.T) {
						checkWanSchedule(t, cuda, shape)
					})
				}
			}
		}
	}
	// Three distinct clip lengths, each with a self and a text operator.
	if len(seen) != 6 {
		t.Fatalf("unexpected Wan layout coverage: %v", seen)
	}
}

// checkWanSchedule uses two opposite sign vectors per head. With K = V and
// scores of ±128 the unselected weight underflows, so every output must be
// its query. Alternating the sign order across blocks exposes stale tiles.
func checkWanSchedule(t *testing.T, cuda *Executor, shape processmeasure.AttentionShape) {
	g := eightBitGeometry{shape.QueryHeads, shape.KeyValueHeads, shape.QueryTokens, shape.KeyTokens, shape.Sequences}
	if shape.Width != sageWidth || shape.KeyBias || shape.Causal || shape.BlockMask || g.sequences != 1 ||
		g.queryHeads == 0 || g.queryHeads != g.keyValueHeads || g.keyValueTokens < 2 || g.keyValueTokens%2 != 0 || g.keyValueTokens > g.queryTokens {
		t.Fatalf("unexpected Wan layout: %+v", shape)
	}
	want := make([]float32, g.queryTokens*g.queryHeads*sageWidth)
	for row := range g.queryTokens {
		for head := range g.queryHeads {
			for channel := range uint32(sageWidth) {
				sign := (row ^ (row / sageBlock) ^ uint32(bits.OnesCount32(head&channel))) & 1
				want[(row*g.queryHeads+head)*sageWidth+channel] = 1 - 2*float32(sign)
			}
		}
	}
	buffers := newStrataDevice(t, cuda)
	defer buffers.release(t)
	// The text keys and values use a prefix of the same read-only tensor.
	x := buffers.upload(t, driver.Bytes(want))
	got := make([]float32, len(want))
	output := buffers.upload(t, driver.Bytes(got))
	stage := buffers.zeros(t, int(g.stagingBytes()))
	buffers.run(t, func(state *device.State, functions functionSet) error {
		return launchEightBitAttentionKernels(state, functions, x, x, x, 0, output, stage, g, 1)
	})
	buffers.do(t, func(state *device.State) error {
		return state.Driver.MemcpyDtoH(driver.Bytes(got), output)
	})
	// Each key pair contributes one unit of mass and one signed 448².
	// Tile sums are exact (at most 32 × 49 × 2^12), as is the integer
	// denominator on these layouts. Allow one F32 addition per further
	// tile, one ulp each for the V scale and reciprocal, and two products.
	tiles := int((g.keyValueTokens + sageBlock - 1) / sageBlock)
	testcheck.RequireRounded(t, "Wan attention", got, want, tiles-1+2*2+2, 0, 1)
}

// TestWanPVPartialBoundsAndRoundingMatchTheDeclaredReference checks the two
// half rounding models and the P and V contributions each rescaling can lose.
func TestWanPVPartialBoundsAndRoundingMatchTheDeclaredReference(t *testing.T) {
	const (
		peak    = sageProbabilityRange
		halfMax = 65504
		tile    = sageBlock * peak * peak
	)
	// The largest power-of-two reduction still too small is 128. At 256 the
	// product fits but a 1/2048 contribution now rounds to zero in E4M3.
	reduction := math.Exp2(math.Ceil(math.Log2(tile / halfMax)))
	if tile/reduction > halfMax || 2*tile/reduction <= halfMax || sageE4M3(peak/2048/reduction) != 0 || sageE4M3(peak/2048) == 0 {
		t.Fatal("the peak and small V witnesses no longer distinguish the accumulation policies")
	}
	// With V still scaled to 448, 2.25 is the largest E4M3 P scale that
	// fits one tile in half. Rounding to half is monotone: all-positive
	// peaks bound every signed sum. Model one rounding per 32-key product
	// and, separately, one per addition. Neither predicts hardware rounding.
	half := func(x float32) float32 { return strataF32FromF16(strataF16FromF32(x)) }
	pScale := float32(sageE4M3(halfMax / (sageBlock * peak)))
	const chunk = sageBlock / 2
	product := pScale * peak
	first := half(chunk * product)
	full := half(first + chunk*product)
	var serial float32
	for range sageBlock {
		serial = half(serial + product)
	}
	if pScale != 2.25 || full != 64512 || serial != 65024 || !math.IsInf(float64(half(full+product)), 1) ||
		!math.IsInf(float64(half(float32(sageE4M3(float64(pScale)+0.25)*sageBlock*peak))), 1) {
		t.Fatalf("half peak with two products %g, serial %g, next term %g", full, serial, half(full+product))
	}
	// The FP32 fold must happen before a third product and restore the
	// actual P scale. A later online maximum halves the preceding tile.
	if folded := (full/2 + full) / ((sageBlock/2 + sageBlock) * pScale); folded != peak {
		t.Fatalf("fold restored %g instead of %g", folded, peak)
	}
	// At this scale a probability of 2^-12 falls below half the smallest
	// E4M3 subnormal. The existing scale represents the same term exactly.
	if sageE4M3(float64(pScale)*sageLowProbability) != 0 || sageE4M3(peak*sageLowProbability)/peak != sageLowProbability {
		t.Fatal("P scales no longer distinguish the small probability")
	}
}

const sageLowProbability = 1.0 / 4096

// TestAdaAttentionTileScheduleAndPartialBounds checks every row of a partial query tile and
// a one-key tail against the deployed kernel, including both discarded half-scale witnesses.
func TestAdaAttentionTileScheduleAndPartialBounds(t *testing.T) {
	cuda := newFixtureExecutor(t)
	geometry := eightBitGeometry{queryHeads: 2, keyValueHeads: 1, queryTokens: 2*sageBlock + 1, keyValueTokens: 2*sageBlock + 1, sequences: 1}
	buffers := newStrataDevice(t, cuda)
	defer buffers.release(t)
	rows := geometry.queryTokens * geometry.queryHeads
	query := buffers.zeros(t, int(rows)*sageWidth*4)
	key := buffers.zeros(t, int(geometry.keyValueTokens)*sageWidth*4)
	value := make([]float32, geometry.keyValueTokens*sageWidth)
	for i := range value {
		token, channel := i/sageWidth, i%sageWidth
		v := float32(math.Ldexp(1, channel%17-8))
		if token >= sageBlock && token < 2*sageBlock {
			v = -v
		}
		if token == 2*sageBlock {
			v /= 2048
		}
		value[i] = v
	}
	values := buffers.upload(t, float32Bytes(value))
	// Statistics precede packing on the same stream and reuse the V storage.
	// Poison that storage and guard both ends of the declared reservation.
	guard := bytes.Repeat([]byte{0xa5}, int(eightBitAligned))
	size := geometry.stagingBytes()
	base := buffers.upload(t, bytes.Repeat([]byte{0xa5}, int(size)+2*len(guard)))
	stage := base + driver.DevicePtr(len(guard))
	bias := make([]float32, geometry.keyValueTokens)
	mask := buffers.zeros(t, len(bias)*4)
	poison := make([]float32, rows*sageWidth)
	for i := range poison {
		poison[i] = float32(math.NaN())
	}
	out := buffers.zeros(t, len(poison)*4)
	check := func(name string, row []float32, factor float64) {
		t.Helper()
		buffers.write(t, mask, float32Bytes(bias))
		buffers.write(t, out, float32Bytes(poison))
		trace := &device.LaunchTrace{Census: make(map[string]int)}
		buffers.run(t, func(state *device.State, functions functionSet) error {
			previous := state.Trace
			state.Trace = trace
			defer func() { state.Trace = previous }()
			return launchEightBitAttentionKernels(state, functions, query, key, values, mask, out, stage, geometry, 1)
		})
		for id, want := range map[kernelFunctionID]int{
			kernelSageBlockStatsF32: 1, kernelSageChannelStatsF32: 1, kernelSageQuantizeI8F32: 2,
			kernelSageQuantizeVFp8F32: 1, kernelAttentionSage128F32: 1,
		} {
			if trace.Census[kernelFunctionNames[id]] != want {
				t.Fatalf("%s: %s expected %d launches, got %v", name, kernelFunctionNames[id], want, trace.Census)
			}
		}
		for _, ptr := range []driver.DevicePtr{base, stage + driver.DevicePtr(size)} {
			if !bytes.Equal(buffers.read(t, ptr, len(guard)), guard) {
				t.Fatalf("%s: staging write outside %d bytes", name, size)
			}
		}
		for i, y := range float32s(buffers.read(t, out, len(poison)*4)) {
			want := float64(row[i%sageWidth]) * factor
			if !(math.Abs(float64(y)-want) <= math.Abs(want)*sageMaximumAlgorithmL1) {
				t.Fatalf("%s row %d channel %d got %g want %g", name, i/sageWidth, i%sageWidth, y, want)
			}
		}
	}
	for _, tc := range []struct {
		name       string
		start, end int
		factor     float64
	}{
		{"peak", 0, sageBlock, 1},
		{"masked prefix", sageBlock, 2 * sageBlock, -1},
		{"cancellation", 0, 2 * sageBlock, 0},
		{"small tail", 2 * sageBlock, len(bias), 1.0 / 2048},
		{"fully masked", 0, 0, 0},
	} {
		for i := range bias {
			bias[i] = 0
			if i < tc.start || i >= tc.end {
				bias[i] = float32(math.Inf(-1))
			}
		}
		check(tc.name, value, tc.factor)
	}
	// The only nonzero value is at the low-probability key. Put it
	// before and after the maximum to check both online rescaling and
	// direct probability packing on the deployed kernel.
	last := len(bias) - 1
	const low = sageLowProbability
	for _, small := range []int{0, last} {
		clear(value)
		for i := range bias {
			bias[i] = float32(math.Inf(-1))
		}
		bias[small], bias[last-small] = float32(math.Log(low)), 0
		for d := range sageWidth {
			value[small*sageWidth+d] = 1
		}
		buffers.write(t, values, float32Bytes(value))
		check("small probability", value[small*sageWidth:], low/(1+low))
	}
}
