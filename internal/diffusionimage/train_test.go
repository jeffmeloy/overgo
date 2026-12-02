package diffusionimage

import (
	"math"
	"testing"

	"overgo/internal/testcheck"
)

// TestOTFlowObjectiveMatchesTorch: path, target, scaled-MSE loss and
// gradient vs the torch golden (train.py OptimalTransportLinearFlowGenerator
// with the vendor's scale 69).
func TestOTFlowObjectiveMatchesTorch(t *testing.T) {
	fx := loadGolden[struct {
		B, C, H, W          int
		SigmaMin, LossScale float64
		X1, X0, T           []float32
		Pred, XT, Target    []float32
		Loss                float64
		DPred               []float32
	}](t, "fixtures/simplediffusion/ot_flow.json")
	n := fx.C * fx.H * fx.W
	xT := make([]float32, len(fx.X1))
	target := make([]float32, len(fx.X1))
	testcheck.NoError(t, OTLinearFlowPathInto(xT, target, fx.X1, fx.X0, fx.T, fx.B, n, fx.SigmaMin))
	requireWithin(t, "x_t", xT, fx.XT, tolTight)
	requireWithin(t, "target", target, fx.Target, tolTight)
	grad := make([]float32, len(fx.Pred))
	loss := testcheck.Must(ScaledMSELossGradInto(grad, fx.Pred, target, fx.LossScale))(t)
	t.Logf("ot_flow loss got %.9g want %.9g", loss, fx.Loss)
	if math.Abs(loss-fx.Loss) > tolTight {
		t.Fatalf("loss=%g want=%g", loss, fx.Loss)
	}
	requireWithin(t, "gradient", grad, fx.DPred, tolTight)
}

// fixedFlowPath: the reference train screen's deterministic objective —
// one OT path built once at t=1 with zero noise (x ~= x1, target ~= x1), so
// per-step losses are comparable and descent is measurable.
func fixedFlowPath(t *testing.T, x1 []float32, batch int, sigmaMin float64) (x, target []float32) {
	t.Helper()
	x = make([]float32, len(x1))
	target = make([]float32, len(x1))
	times := make([]float32, batch)
	for i := range times {
		times[i] = 1
	}
	testcheck.NoError(t, OTLinearFlowPathInto(x, target, x1, make([]float32, len(x1)), times, batch, len(x1)/batch, sigmaMin))
	return x, target
}
