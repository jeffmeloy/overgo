//go:build cudatest

package executor

import (
	"math"
	"math/rand/v2"
	"testing"

	"overgo/internal/cuda/executor/attentiontest"
	"overgo/internal/testcheck"
)

func TestWanScaleCalibrationSeparatesFitAndHeldOutCaptures(t *testing.T) {
	if uint32(attentiontest.Tile) != eightBitBlock || uint32(attentiontest.Width) != eightBitWidth {
		t.Fatal("replay no longer matches the launched tile")
	}
	// The optimum flips on the two held-out workflows. Pooling across
	// that boundary or trading a guided loss for output accuracy must fail.
	var fit, held attentiontest.Loss
	fit.Output[attentiontest.Global], fit.Guided[attentiontest.Global] = 4, 4
	fit.Output[attentiontest.Local], fit.Guided[attentiontest.Local] = 2, 4
	for trial := attentiontest.Mean; trial < attentiontest.Count; trial++ {
		fit.Guided[trial] = 5
	}
	held = fit
	// The pooled loss (2+5) still beats the global loss (4+4).
	// A check of the average alone would accept the losing workflow.
	held.Output[attentiontest.Local] = 5
	held.Guided[attentiontest.Mean] = 1
	pick := attentiontest.Select(fit, fit)
	if pick != attentiontest.Local || held.Improves(pick) || attentiontest.Select(held, held) != attentiontest.Mean ||
		attentiontest.Select(fit, held) != attentiontest.Global || attentiontest.Select(held, fit) != attentiontest.Global {
		t.Fatal("a failed capture must veto the fit choice")
	}

	const n = 2*sageBlock + 1
	q, k, v := make([]attentiontest.Vector, 1), make([]attentiontest.Vector, n), make([]attentiontest.Vector, n)
	mask := make([]bool, n)
	for i := range mask {
		mask[i] = true
	}
	q[0][0] = 1
	k[n-1][0] = 16
	v[n-1][0] = 128
	for i := range v {
		v[i][1] = 3
	}
	zeroRows, _ := attentiontest.Replay(q, k, v, []int{0}, mask)
	zero := zeroRows[0]
	for _, s := range zero {
		if s.Output != [sageWidth]float64{} || s.ValueOnly != [sageWidth]float64{} || s.Ranked {
			t.Fatal("empty row gained mass")
		}
	}
	// An empty first tile, a constant second one and a spike in the
	// single-token tail force online rescaling of both mass and numerator.
	for i := sageBlock; i < n; i++ {
		mask[i] = false
	}
	rows, _ := attentiontest.Replay(q, k, v, []int{0}, mask)
	got := rows[0]
	want := 128 / (1 + sageBlock*math.Exp(-16/math.Sqrt(sageWidth)))
	// The closed form multiplies by the tile width where the reference
	// adds the same exponential once for every visible key.
	testcheck.RequireRounded(t, "masked reference", got[attentiontest.Exact].Output[:1], []float64{want}, 0, n, want)
	// The only nonzero query and key have one active channel. After
	// rotation, all channels have equal magnitude, so quantization is
	// exact up to F32 arithmetic and the spike still leads the ranking.
	for trial := attentiontest.Global; trial < attentiontest.Count; trial++ {
		s := got[trial]
		if !s.Ranked || s.Tau != 1 || s.TopMass != 1 || !(s.Variation <= testcheck.MixedRoundingBound(sageWidth, n, 1)) {
			t.Fatalf("%s changed the spike distribution: TV %g, overlap %g, tau %g", attentiontest.Names[trial], s.Variation, s.TopMass, s.Tau)
		}
	}
	for trial := attentiontest.Mean; trial <= attentiontest.Median; trial++ {
		s := got[trial]
		// Each visible tile is constant. Its center carries all the
		// mass. Allow one F32 reduction per tile and the final divide.
		testcheck.RequireRounded(t, "online spike", s.Output[:1], []float64{want}, n, n, want)
		testcheck.RequireRounded(t, "constant channel", s.Output[1:2], []float64{3}, n, n, 3)
		if s.Variation != got[attentiontest.Global].Variation {
			t.Fatalf("%s lost constant V, tail or fixed scores: %v", attentiontest.Names[trial], s.Output[:2])
		}
	}
	// A large first-tile outlier forces the small second tile to
	// underflow only for the incumbent global scale.
	v[0][2] = 1 << 20
	for i := sageBlock; i < n; i++ {
		v[i][2] = 1
	}
	rows, _ = attentiontest.Replay(q, k, v, []int{0}, mask)
	got = rows[0]
	testcheck.RequireRounded(t, "tile reconstruction", got[attentiontest.Local].ValueOnly[2:3], []float64{1}, 2, 2*n, 1)
	if got[attentiontest.Global].ValueOnly[2] != 0 {
		t.Fatal("global and tile scale groups were lost")
	}

	// Hold the online incumbent to the executor's independent F64 Sage reference.
	draws := rand.New(rand.NewPCG(n, sageWidth))
	buffers := make([][]float32, 3)
	for slot, data := range [][]attentiontest.Vector{q, k, v} {
		for i := range data {
			for ch := range data[i] {
				data[i][ch] = float32(draws.NormFloat64())
			}
			buffers[slot] = append(buffers[slot], data[i][:]...)
		}
	}
	ref := newSageAlgorithm(buffers[0], buffers[1], buffers[2], make([]float32, n), sageGeometry{1, 1, 1, n, 1, false}, float32(1/math.Sqrt(sageWidth)))
	rows, _ = attentiontest.Replay(q, k, v, []int{0}, nil)
	got = rows[0]
	var exact [sageWidth]float64
	ref.quantised(0, 0, 0, exact[:])
	var agreement sageAgreementOf
	for ch, x := range exact {
		agreement.add(got[attentiontest.Global].Output[ch], x)
	}
	// One dot of head width followed by a softmax and a value
	// reduction over the keys, comparing the F32 and F64 replays.
	ops := sageWidth + 2*n
	if !(agreement.relative() <= testcheck.MixedRoundingBound(ops, ops, 1)) {
		t.Fatalf("incumbent relative L1 %g", agreement.relative())
	}
	checkWanPartialAlignment(t)
}

// checkWanPartialAlignment replays a uniform-softmax device probe. With
// 448² first, the 15 remaining products in that group contribute in
// multiples of 8, then the normalized accumulator raises the unit to 16.
// The final -448² exposes the small terms without the leading product.
func checkWanPartialAlignment(t *testing.T) {
	const peak = sageProbabilityRange
	v := make([]attentiontest.Vector, sageBlock)
	for i := range v {
		v[i] = attentiontest.Vector{1.0 / 64, 1.0 / 32, -1.0 / 32, 1.0 / 16}
	}
	for ch := range 4 {
		v[0][ch], v[sageBlock-1][ch] = peak, -peak
	}
	_, estimate := attentiontest.Replay(make([]attentiontest.Vector, 1), make([]attentiontest.Vector, sageBlock), v, []int{0}, nil)
	// +7 disappears, +14 leaves 14*8, -14 rounds down to -16*8.
	// +28 contributes 14*24+16 in the first group and 47*16 after.
	want := []float64{0, 112, -128, 1104}
	for ch, x := range want {
		if got := math.Round(estimate[0][ch] * peak * sageBlock); got != x {
			t.Fatalf("partial alignment channel %d: recovered %g, want %g", ch, got, x)
		}
	}
}

func TestWanQueryWeightedKeyErrorAccountsForGuidanceAndSignalCost(t *testing.T) {
	// The exact maximum fixes the scale at one. The residuals on the
	// first pair either reinforce or cancel despite equal query norms.
	queries := []attentiontest.Vector{{1, 1}, {1, -1}}
	keys := []attentiontest.Vector{{0.25, 0.25, 127}, {-0.25, -0.25, -127}}
	e := attentiontest.Sensitivity(queries, keys)
	for i, q := range queries {
		if e.Estimate(q) != 0.125/sageWidth || e.Measured[i] != []float64{0.25 / sageWidth, 0}[i] {
			t.Fatalf("query %d: diagonal %g, measured %g", i, e.Estimate(q), e.Measured[i])
		}
	}
	var a, b attentiontest.Row
	a[attentiontest.Global].Output[0], b[attentiontest.Global].Output[0] = 1, -1
	var loss attentiontest.Loss
	loss.Add(&a, &b, 4)
	if loss.Guided[attentiontest.Global] != 49 || loss.Output[attentiontest.Global] != 2 {
		t.Fatal("guidance must combine signed errors")
	}
	// K's sum and V's maximum are already staged, but K's rounding
	// residual is unknown until the next pass has calculated the scale.
	layout := eightBitGeometry{queryHeads: 1, keyValueHeads: 1, queryTokens: sageBlock, keyValueTokens: 2 * sageBlock, sequences: 1}
	staged := layout.stagingParts()
	profileBytes := uint64(len(e.Diagonal)) * uint64(f32Bytes)
	if profileBytes != staged[6] || staged[5] != profileBytes {
		t.Fatalf("unexpected F32 profile size %d vs staging %v", profileBytes, staged)
	}
	t.Logf("extra F32 profile %d B per head, %d residual squares to fit, %d weighted terms per query, %d cross terms for full covariance", profileBytes, staged[1], sageWidth, sageWidth*(sageWidth-1)/2)
}
