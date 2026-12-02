//go:build cudatest

package diffusionimage

import (
	"math"
	"overgo/internal/checkpointtest"
	"overgo/internal/optimizer"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
	"testing"
)

// TestTinyModelTrainDescends: Muon on a fixed OT-flow path.
func TestTinyModelTrainDescends(t *testing.T) {
	fx := loadGolden[uditTinyFixture](t, "fixtures/simplediffusion/udit_tiny.json")
	m := compileTiny(t, fx)
	const (
		steps    = 30
		lr       = 0.02
		sigmaMin = 0.001
		maxFrac  = 0.85
	)
	x, target := fixedFlowPath(t, fx.X, fx.B, sigmaMin)
	trainer := testcheck.Must(NewTrainer(m, optimizer.Config{BaseLearningRate: lr, Momentum: 0.95, Schedule: optimizer.ScheduleConstant}))(t)
	if trainer.Program().Objective() != trainingprogram.ObjectiveFlowMatching {
		t.Fatalf("trainer objective = %q", trainer.Program().Objective())
	}
	defer func() {
		testcheck.NoError(t, trainer.Close())
	}()
	losses := make([]float64, 0, steps)
	for step := range steps {
		loss := testcheck.Must(trainer.Step(x, target, fx.B, fx.H, fx.W))(t)
		if math.IsNaN(loss) || math.IsInf(loss, 0) {
			t.Fatalf("non-finite loss %v at step %d", loss, step)
		}
		losses = append(losses, loss)
	}
	first, last := losses[0], losses[len(losses)-1]
	t.Logf("tiny OT-flow Muon loss %.6f -> %.6f over %d steps (lr %g)", first, last, steps, lr)
	if !(last < first*maxFrac) {
		t.Fatalf("loss did not clearly descend: %.6f -> %.6f", first, last)
	}
}

// TestTrainerCheckpointRoundTripIsBitExact steps the tiny model once,
// publishes every tensor and the optimizer state as a checkpoint, and reads
// both back bit for bit.
func TestTrainerCheckpointRoundTripIsBitExact(t *testing.T) {
	fx := loadGolden[uditTinyFixture](t, "fixtures/simplediffusion/udit_tiny.json")
	m := compileTiny(t, fx)
	config := testcheck.Must(trainingprogram.BuiltinOptimizerPolicy().Config(m.TrainableParameterCount()))(t)
	trainer := testcheck.Must(NewTrainer(m, config))(t)
	defer trainer.Close()
	x, target := fixedFlowPath(t, fx.X, fx.B, 0.001)
	if _, err := trainer.Step(x, target, fx.B, fx.H, fx.W); err != nil {
		t.Fatal(err)
	}
	if !(trainer.GradientL2() > 0) {
		t.Fatalf("step gradient norm %g, want a gradient", trainer.GradientL2())
	}
	checkpointtest.RequireRoundTrip(t, trainer.Program(), trainer, m.raw)
}
