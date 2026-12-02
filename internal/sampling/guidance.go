package sampling

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/checked"
)

// Guidance is how a guider's guidance varies over a generation's steps, each part an addition to a model's reference
// preset. CFG-Zero* (arXiv 2503.18886) gives the first ZeroSteps steps no velocity and rescales the unconditioned
// output by its projection onto the conditioned one (Projected in velocity space, or ProjectedDenoised in denoised x0
// space matching ComfyUI's CFGZeroStar post-CFG node); a guidance interval (arXiv 2404.07724) guides only the steps
// whose noise level lies within it, the rest running no unconditioned pass; SkipLayer runs ComfyUI's
// SkipLayerGuidanceDiT post-CFG pass with selected blocks set to identity; TemporalAttention records ComfyUI's
// UNetTemporalAttentionMultiply weight multipliers. The zero value changes nothing.
type Guidance struct {
	ZeroSteps         int                       `json:"zero_steps,omitzero"`
	Projected         bool                      `json:"projected,omitzero"`
	ProjectedDenoised bool                      `json:"projected_denoised,omitzero"`
	Interval          NoiseInterval             `json:"interval,omitzero"`
	SkipLayer         SkipLayerGuidance         `json:"skip_layer,omitzero"`
	TemporalAttention TemporalAttentionMultiply `json:"temporal_attention,omitzero"`
	// Adaptive is APG, which combines with the sample a step denoises (AdaptiveGuider).
	Adaptive Adaptive `json:"adaptive,omitzero"`
	// Attention is NAG, which guides each cross-attention away from a negative prompt's at no extra model pass.
	Attention NormalizedAttention `json:"attention,omitzero"`
}

// SkipLayerGuidance is ComfyUI's SkipLayerGuidanceDiT post-CFG guidance: while
// a step's sigma lies within its active noise band, a third pass evaluates the
// positive prompt with Blocks (comma-separated block indices, e.g. "9,10") set
// to identity and adds Scale * (cond - skipped) to the CFG output. The band is
// given either directly via Interval or via ComfyUI's (StartPercent,
// EndPercent, Shift) converted by time_snr_shift. Kept comparable so Guidance
// remains comparable across presets and runtime caches.
type SkipLayerGuidance struct {
	Blocks         string        `json:"blocks,omitzero"`
	Scale          float64       `json:"scale,omitzero"`
	Interval       NoiseInterval `json:"interval,omitzero"`
	StartPercent   float64       `json:"start_percent,omitzero"`
	EndPercent     float64       `json:"end_percent,omitzero"`
	Shift          float64       `json:"shift,omitzero"`
	RescalingScale float64       `json:"rescaling_scale,omitzero"`
}

// On reports whether skip-layer guidance is active.
func (s SkipLayerGuidance) On() bool { return strings.TrimSpace(s.Blocks) != "" && s.Scale > 0 }

// ParsedBlocks returns the sorted, unique non-negative block indices named by
// Blocks, or nil when Blocks is empty.
func (s SkipLayerGuidance) ParsedBlocks() ([]int, error) {
	trimmed := strings.TrimSpace(s.Blocks)
	if trimmed == "" {
		return nil, nil
	}
	parts := strings.Split(trimmed, ",")
	blocks := make([]int, 0, len(parts))
	for _, part := range parts {
		token := strings.TrimSpace(part)
		if token == "" {
			return nil, fmt.Errorf("guidance: skip-layer blocks %q has an empty entry", s.Blocks)
		}
		idx, err := strconv.Atoi(token)
		if err != nil || idx < 0 {
			return nil, fmt.Errorf("guidance: skip-layer block %q is not a non-negative integer", token)
		}
		if !slices.Contains(blocks, idx) {
			blocks = append(blocks, idx)
		}
	}
	slices.Sort(blocks)
	return blocks, nil
}

func timeSNRShift(shift, t float64) float64 {
	if shift == 1 {
		return t
	}
	return shift * t / (1 + (shift-1)*t)
}

func percentToFlowSigma(shift, percent float64) float64 {
	if percent <= 0 {
		return 1
	}
	if percent >= 1 {
		return 0
	}
	return timeSNRShift(shift, 1-percent)
}

func (s SkipLayerGuidance) sigmaBand() NoiseInterval {
	if s.Interval != (NoiseInterval{}) {
		return s.Interval
	}
	if s.StartPercent == 0 && s.EndPercent == 0 {
		return NoiseInterval{}
	}
	shift := s.Shift
	if shift == 0 {
		shift = 1
	}
	return NoiseInterval{
		Low:  percentToFlowSigma(shift, s.EndPercent),
		High: percentToFlowSigma(shift, s.StartPercent),
	}
}

// Validate refuses invalid skip-layer guidance settings.
func (s SkipLayerGuidance) Validate() error {
	if s == (SkipLayerGuidance{}) {
		return nil
	}
	if !checked.Finite64(s.Scale) || s.Scale < 0 {
		return fmt.Errorf("guidance: skip-layer scale %g must be non-negative", s.Scale)
	}
	if !checked.Finite64(s.RescalingScale) || s.RescalingScale < 0 {
		return fmt.Errorf("guidance: skip-layer rescaling scale %g must be non-negative", s.RescalingScale)
	}
	if _, err := s.ParsedBlocks(); err != nil {
		return err
	}
	if s.Interval != (NoiseInterval{}) {
		if !(0 <= s.Interval.Low && s.Interval.Low < s.Interval.High && s.Interval.High <= unguided) {
			return fmt.Errorf("guidance: skip-layer interval [%g, %g] is no ordered band within [0, 1]", s.Interval.Low, s.Interval.High)
		}
	} else if s.StartPercent != 0 || s.EndPercent != 0 || s.Shift != 0 {
		if !checked.UnitInterval64(s.StartPercent) || !checked.UnitInterval64(s.EndPercent) || s.StartPercent > s.EndPercent {
			return fmt.Errorf("guidance: skip-layer percent span [%g, %g] lies outside [0, 1]", s.StartPercent, s.EndPercent)
		}
		if s.Shift != 0 && !checked.PositiveFinite64(s.Shift) {
			return fmt.Errorf("guidance: skip-layer shift %g must be positive", s.Shift)
		}
	}
	return nil
}

// ValidateLayers refuses a block index outside a model of layers blocks.
func (s SkipLayerGuidance) ValidateLayers(layers int) error {
	blocks, err := s.ParsedBlocks()
	if err != nil {
		return err
	}
	for _, block := range blocks {
		if !checked.ValidIndex(block, layers) {
			return fmt.Errorf("guidance: skip-layer block %d outside [0, %d)", block, layers)
		}
	}
	return nil
}

// BlocksAt returns the parsed blocks to skip at noise level sigma, or nil when inactive.
func (s SkipLayerGuidance) BlocksAt(sigma float64) ([]int, error) {
	if !s.On() || !s.sigmaBand().holds(sigma) {
		return nil, nil
	}
	return s.ParsedBlocks()
}

// ApplyVelocity adds Scale * (conditional - skipped) into out in place,
// matching ComfyUI's SkipLayerGuidanceDiT post-CFG velocity update.
func (s SkipLayerGuidance) ApplyVelocity(out, conditional, skipped []float32) error {
	if !checked.Equal(len(out), len(conditional)) || !checked.Equal(len(out), len(skipped)) {
		return fmt.Errorf("guidance: skip-layer buffer lengths %d/%d/%d differ", len(out), len(conditional), len(skipped))
	}
	if s.RescalingScale != 0 {
		return fmt.Errorf("guidance: skip-layer rescaling scale %g is not implemented in velocity space", s.RescalingScale)
	}
	for i := range out {
		out[i] = float32(float64(out[i]) + s.Scale*(float64(conditional[i])-float64(skipped[i])))
	}
	return nil
}

// TemporalAttentionMultiply is ComfyUI's UNetTemporalAttentionMultiply weight
// scaling on attention output projections (attn1/attn2.to_out.0.{weight,bias},
// split by .time_stack.). DiT checkpoints without those UNet names receive 1.
type TemporalAttentionMultiply struct {
	SelfStructural  float64 `json:"self_structural,omitzero"`
	SelfTemporal    float64 `json:"self_temporal,omitzero"`
	CrossStructural float64 `json:"cross_structural,omitzero"`
	CrossTemporal   float64 `json:"cross_temporal,omitzero"`
}

// On reports whether any temporal attention multiplier is set.
func (t TemporalAttentionMultiply) On() bool { return t != TemporalAttentionMultiply{} }

// Validate refuses negative or non-finite multipliers.
func (t TemporalAttentionMultiply) Validate() error {
	if !t.On() {
		return nil
	}
	for _, value := range [...]float64{t.SelfStructural, t.SelfTemporal, t.CrossStructural, t.CrossTemporal} {
		if !checked.Finite64(value) || value < 0 {
			return fmt.Errorf("guidance: temporal attention multiplier %g must be finite and non-negative", value)
		}
	}
	return nil
}

// WeightScale returns the multiplier applied to tensor name, or 1 when
// TemporalAttentionMultiply is off or the name does not match a UNet
// attention output projection.
func (t TemporalAttentionMultiply) WeightScale(name string) float64 {
	if !t.On() {
		return 1
	}
	isTemporal := strings.Contains(name, ".time_stack.")
	switch {
	case strings.HasSuffix(name, "attn1.to_out.0.weight") || strings.HasSuffix(name, "attn1.to_out.0.bias"):
		if isTemporal {
			return t.SelfTemporal
		}
		return t.SelfStructural
	case strings.HasSuffix(name, "attn2.to_out.0.weight") || strings.HasSuffix(name, "attn2.to_out.0.bias"):
		if isTemporal {
			return t.CrossTemporal
		}
		return t.CrossStructural
	default:
		return 1
	}
}

// projectionFloor is what CFG-Zero*'s appendix code adds to the unconditioned output's squared norm, so an output of
// none still projects.
const projectionFloor = 1e-8

// NoiseInterval is a band of noise levels, a flow sampler's sigma from one at pure noise to zero at the image: a step at
// a level within it is guided. Its zero value holds every level.
type NoiseInterval struct {
	Low  float64 `json:"low"`
	High float64 `json:"high"`
}

// holds is whether the interval holds sigma; the zero interval holds every level.
func (i NoiseInterval) holds(sigma float64) bool {
	return i == NoiseInterval{} || i.Low <= sigma && sigma <= i.High
}

// Validate refuses guidance no generation can run: negative zeroed steps, an interval not ordered within [0, 1], two
// combines, NAG beside APG, or either's settings out of range.
func (g Guidance) Validate() error {
	if g.ZeroSteps < 0 {
		return fmt.Errorf("guidance: %d zeroed steps", g.ZeroSteps)
	}
	if g.Interval != (NoiseInterval{}) && !(0 <= g.Interval.Low && g.Interval.Low < g.Interval.High && g.Interval.High <= unguided) {
		return fmt.Errorf("guidance: interval [%g, %g] is no ordered band of noise levels within [0, 1]", g.Interval.Low, g.Interval.High)
	}
	if g.Projected && g.ProjectedDenoised {
		return errors.New("guidance: velocity and denoised CFG-Zero* projections cannot both be set")
	}
	if (g.Projected || g.ProjectedDenoised) && g.Adaptive.On() {
		return errors.New("guidance: CFG-Zero*'s projection and APG are two combines, and a step takes one")
	}
	if g.Adaptive.On() && g.Attention.On() {
		return errors.New("guidance: APG's guider is handed APG's settings alone (AdaptiveGuider), so a NAG beside it would go unread")
	}
	return errors.Join(g.Adaptive.validate(), g.Attention.Validate(), g.SkipLayer.Validate(), g.TemporalAttention.Validate())
}

// At is the guider for the step at index step, whose noise level is sigma: one that gives no velocity on a step
// CFG-Zero* zeroes, and one at a scale of one, which reads no unconditioned output, outside the guidance interval.
func (g Guider) At(step int, sigma float64) Guider {
	at := g
	at.zeroed = step < g.Guidance.ZeroSteps
	if !g.Guidance.Interval.holds(sigma) {
		at.Scale = unguided
	}
	return at
}

// Zeroed is whether the guider's step gives no velocity, so a model runs neither pass for it.
func (g Guider) Zeroed() bool { return g.zeroed }

// combineProjected writes the guided output with the unconditioned output first rescaled by its projection onto the
// conditioned one, its scale the two outputs' dot product over the unconditioned output's own squared norm, one scale
// for the whole sample as the paper's code takes it.
func (g Guider) combineProjected(out, conditional, unconditional []float32) error {
	if !checked.Equal(len(out), len(conditional)) || !checked.Equal(len(out), len(unconditional)) {
		return fmt.Errorf("guidance: buffer lengths %d/%d/%d differ", len(out), len(conditional), len(unconditional))
	}
	var across, along float64
	for index, value := range unconditional {
		across += float64(conditional[index]) * float64(value)
		along += float64(value) * float64(value)
	}
	projection := across / (along + projectionFloor)
	if math.IsNaN(projection) || math.IsInf(projection, 0) {
		return errors.New("guidance: the unconditioned output has no projection onto the conditioned one")
	}
	for index, value := range unconditional {
		rescaled := projection * float64(value)
		out[index] = float32(rescaled + g.Scale*(float64(conditional[index])-rescaled))
	}
	return nil
}

// ApplyProjectedDenoised applies ComfyUI's CFGZeroStar post-CFG adjustment in
// velocity space: given x0_cond = x - sigma*v_cond and x0_uncond = x - sigma*v_uncond,
// alpha = dot(x - x0_cond, x - x0_uncond) / (||x - x0_uncond||^2 + 1e-8), and
// x0_out = x0_cfg + (1 - scale)*(alpha - 1)*x0_uncond, which translates to
// v_out = v_cfg + (1 - scale)*(alpha - 1)*(v_uncond - x/sigma).
func (g Guider) ApplyProjectedDenoised(out, sample, conditional, unconditional []float32, sigma float64) error {
	if !g.Unconditional() {
		return nil
	}
	if !checked.PositiveFinite64(sigma) {
		return fmt.Errorf("guidance: projected denoised sigma %g must be positive", sigma)
	}
	if !checked.Equal(len(out), len(sample)) || !checked.Equal(len(out), len(conditional)) || !checked.Equal(len(out), len(unconditional)) {
		return fmt.Errorf("guidance: projected denoised buffer lengths %d/%d/%d/%d differ", len(out), len(sample), len(conditional), len(unconditional))
	}
	var across, along float64
	for i := range unconditional {
		dxC := sigma * float64(conditional[i])
		dxU := sigma * float64(unconditional[i])
		across += dxC * dxU
		along += dxU * dxU
	}
	alpha := across / (along + projectionFloor)
	if !checked.Finite64(alpha) {
		return errors.New("guidance: projected denoised scale is not finite")
	}
	factor := (1 - g.Scale) * (alpha - 1)
	invSigma := 1 / sigma
	for i := range out {
		out[i] = float32(float64(out[i]) + factor*(float64(unconditional[i])-float64(sample[i])*invSigma))
	}
	return nil
}
