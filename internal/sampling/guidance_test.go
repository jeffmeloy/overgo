package sampling

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestTheGuiderTakesCFGZeroAndAGuidanceInterval holds a guider's step to the guidance it was given. The zero guidance guides every
// step as the reference does. CFG-Zero* gives its first steps no velocity, reading neither output, and rescales the
// unconditioned output by its projection onto the conditioned one, s = <c, u> / <u, u>, before guiding with it. A
// guidance interval leaves a step outside it unguided, the conditioned output passed through with no unconditioned pass.
// Guidance no generation can run is refused.
func TestTheGuiderTakesCFGZeroAndAGuidanceInterval(t *testing.T) {
	t.Parallel()
	conditional, unconditional := []float32{1, 2, 3}, []float32{2, 0, 1}
	reference := Guider{Scale: 5}
	want := make([]float32, len(conditional))
	testcheck.NoError(t, reference.Combine(want, conditional, unconditional))
	got := make([]float32, len(conditional))
	testcheck.NoError(t, reference.At(0, 0.9).Combine(got, conditional, unconditional))
	if !slices.Equal(got, want) || !reference.At(0, 0.9).Unconditional() {
		t.Fatalf("the zero guidance guides a step to %v, want the reference's %v", got, want)
	}

	zeroStar := Guider{Scale: 5, Guidance: Guidance{ZeroSteps: 1, Projected: true}}
	first := zeroStar.At(0, 1)
	testcheck.NoError(t, first.Combine(got, conditional, nil))
	if !first.Zeroed() || first.Unconditional() || slices.ContainsFunc(got, func(value float32) bool { return value != 0 }) {
		t.Fatalf("CFG-Zero*'s first step gives %v, zeroed %t, reading the unconditioned output %t; want no velocity and no pass", got, first.Zeroed(), first.Unconditional())
	}
	second := zeroStar.At(1, 0.9)
	testcheck.NoError(t, second.Combine(got, conditional, unconditional))
	projection := (1.0*2 + 2*0 + 3*1) / (2.0*2 + 0 + 1*1 + projectionFloor)
	for index := range got {
		rescaled := projection * float64(unconditional[index])
		if expected := rescaled + 5*(float64(conditional[index])-rescaled); math.Abs(float64(got[index])-expected) > 1e-6 {
			t.Fatalf("CFG-Zero* guides element %d to %v, want %v from the projection %v", index, got[index], expected, projection)
		}
	}

	interval := Guider{Scale: 5, Guidance: Guidance{Interval: NoiseInterval{Low: 0.2, High: 0.8}}}
	for sigma, guided := range map[float64]bool{0.95: false, 0.5: true, 0.1: false} {
		at := interval.At(3, sigma)
		testcheck.NoError(t, at.Combine(got, conditional, map[bool][]float32{true: unconditional}[guided]))
		if at.Unconditional() != guided || !guided && !slices.Equal(got, conditional) {
			t.Fatalf("a step at noise %v reads the unconditioned output %t and gives %v; want %t", sigma, at.Unconditional(), got, guided)
		}
	}

	for _, invalid := range []Guidance{
		{ZeroSteps: -1},
		{Interval: NoiseInterval{Low: 0.8, High: 0.2}},
		{Interval: NoiseInterval{Low: 0.2, High: 1.5}},
		{Projected: true, ProjectedDenoised: true},
		{SkipLayer: SkipLayerGuidance{Blocks: "9,a", Scale: 3}},
		{SkipLayer: SkipLayerGuidance{Blocks: "9,10", Scale: -1}},
		{SkipLayer: SkipLayerGuidance{Blocks: "9,10", Scale: 3, StartPercent: 0.8, EndPercent: 0.2}},
		{TemporalAttention: TemporalAttentionMultiply{CrossStructural: -0.1}},
	} {
		if invalid.Validate() == nil {
			t.Errorf("guidance %+v was admitted", invalid)
		}
	}
}

func TestOfficialWanGuidanceForms(t *testing.T) {
	t.Parallel()

	// 1. SkipLayerGuidance: percent-to-sigma band + velocity combine.
	slg := SkipLayerGuidance{Blocks: "10, 9", Scale: 3, StartPercent: 0.01, EndPercent: 0.8, Shift: 8}
	testcheck.NoError(t, slg.Validate())
	testcheck.NoError(t, slg.ValidateLayers(30))
	if slg.ValidateLayers(10) == nil {
		t.Fatalf("skip-layer block 10 was admitted for 10 layers")
	}
	if got := testcheck.Must(slg.BlocksAt(1.0))(t); got != nil {
		t.Fatalf("sigma=1.0 should be outside [0.01, 0.8], got %v", got)
	}
	if got := testcheck.Must(slg.BlocksAt(0.9))(t); !slices.Equal(got, []int{9, 10}) {
		t.Fatalf("sigma=0.9 blocks=%v, want [9 10]", got)
	}
	if got := testcheck.Must(slg.BlocksAt(0.5))(t); got != nil {
		t.Fatalf("sigma=0.5 should be outside shift=8 end=0.8 band, got %v", got)
	}
	out := []float32{1, -2, 3}
	cond := []float32{2, 1, 0}
	skipped := []float32{0.5, -1, 1}
	testcheck.NoError(t, slg.ApplyVelocity(out, cond, skipped))
	wantSLG := []float32{1 + 3*(2-0.5), -2 + 3*(1-(-1)), 3 + 3*(0-1)}
	for i := range wantSLG {
		if math.Abs(float64(out[i]-wantSLG[i])) > 1e-6 {
			t.Fatalf("SLG velocity[%d]=%v, want %v", i, out[i], wantSLG[i])
		}
	}

	// 2. ProjectedDenoised matches ComfyUI's CFGZeroStar x0 formula identically.
	sample := []float32{0.5, -1.25, 2.0}
	vCond := []float32{1.0, 2.0, -0.5}
	vUncond := []float32{0.4, 1.5, -0.2}
	sigma := 0.75
	scale := 6.0
	g := Guider{Scale: scale, Guidance: Guidance{ProjectedDenoised: true}}
	vOut := make([]float32, len(sample))
	testcheck.NoError(t, g.Combine(vOut, vCond, vUncond))
	testcheck.NoError(t, g.ApplyProjectedDenoised(vOut, sample, vCond, vUncond, sigma))

	var dot, norm2 float64
	for i := range sample {
		x0C := float64(sample[i]) - sigma*float64(vCond[i])
		x0U := float64(sample[i]) - sigma*float64(vUncond[i])
		dxC := float64(sample[i]) - x0C
		dxU := float64(sample[i]) - x0U
		dot += dxC * dxU
		norm2 += dxU * dxU
	}
	alpha := dot / (norm2 + projectionFloor)
	for i := range sample {
		x0C := float64(sample[i]) - sigma*float64(vCond[i])
		x0U := float64(sample[i]) - sigma*float64(vUncond[i])
		x0CFG := x0U + scale*(x0C-x0U)
		wantX0 := x0CFG + x0U*(alpha-1) + scale*x0U*(1-alpha)
		gotX0 := float64(sample[i]) - sigma*float64(vOut[i])
		if math.Abs(gotX0-wantX0) > 1e-5 {
			t.Fatalf("ProjectedDenoised x0[%d]=%v, want %v", i, gotX0, wantX0)
		}
	}

	// 3. TemporalAttentionMultiply matches ComfyUI's UNet suffix rules and leaves Wan DiT weights at 1.
	ta := TemporalAttentionMultiply{SelfStructural: 1.0, SelfTemporal: 1.1, CrossStructural: 1.2, CrossTemporal: 1.3}
	testcheck.NoError(t, ta.Validate())
	for name, want := range map[string]float64{
		"down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0.weight": 1.0,
		"down_blocks.0.attentions.0.time_stack.0.attn1.to_out.0.bias":           1.1,
		"up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0.weight":   1.2,
		"up_blocks.1.attentions.0.time_stack.0.attn2.to_out.0.bias":             1.3,
		"blocks.0.self_attn.o.weight":                                           1.0,
		"blocks.0.cross_attn.o.weight":                                          1.0,
	} {
		if got := ta.WeightScale(name); got != want {
			t.Errorf("WeightScale(%q)=%v, want %v", name, got, want)
		}
	}
}
