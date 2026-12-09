package routedlm

import (
	"math/rand"
	"testing"

	"overgo/internal/hostmath"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// senseNovaDir is the real SenseNova artifact under the model roots.
func senseNovaDir(t testing.TB) string {
	t.Helper()
	return testutil.ModelArtifactDir(t, "SenseNova-U1-8B-MoT-Infographic-V3")
}

// The degenerate single-section plan must be bit-identical to the plain
// full-width scalar-position rotation (the rxbrain path the ladder gates).
func TestRopePlanDegenerateBitIdentical(t *testing.T) {
	cfg := Config{
		HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1,
		NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 128,
		RopeTheta: 5e6, VocabSize: 16, MaxPositionEmbeddings: 4096,
		RMSNormEps:  1e-6,
		RopeScaling: map[string]any{"type": "dynamic", "alpha": 4.0},
	}
	plan := testcheck.Must(ropePlanFromConfig(cfg))(t)
	if len(plan.Sections) != 1 || plan.Sections[0].Width != cfg.HeadDim || plan.Sections[0].Axis != AxisTime {
		t.Fatalf("degenerate plan sections %+v", plan.Sections)
	}
	base := testcheck.Must(RopeInvFreqBase(cfg))(t)
	invFreq := hostmath.RopeInvFreq(base, cfg.HeadDim)
	rng := rand.New(rand.NewSource(11))
	for _, pos := range []int{0, 1, 17, 4095} {
		row := make([]float32, cfg.HeadDim)
		for i := range row {
			row[i] = rng.Float32()*2 - 1
		}
		reference := append([]float32(nil), row...)
		applyRotaryHalfBF16(reference, invFreq, pos)
		plan.applyRotary(row, RowPosition{Time: pos})
		for i := range row {
			if row[i] != reference[i] {
				t.Fatalf("pos %d lane %d: plan %g != reference %g", pos, i, row[i], reference[i])
			}
		}
	}
}
