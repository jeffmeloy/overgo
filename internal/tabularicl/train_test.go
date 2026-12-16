//go:build cudatest

package tabularicl

import (
	"testing"

	"overgo/internal/checkpointtest"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
)

// TestDecoderTrainerCheckpointRoundTripIsBitExact trains one decoder step,
// publishes the trainer's weights and optimizer state as a checkpoint, and
// reads both back bit for bit.
func TestDecoderTrainerCheckpointRoundTripIsBitExact(t *testing.T) {
	head := tinyRegressionHead()
	config := testcheck.Must(trainingprogram.BuiltinOptimizerPolicy().Config(head.TrainableParameterCount()))(t)
	trainer := testcheck.Must(NewTrainer(head, config))(t)
	defer trainer.Close()
	if _, err := trainer.Step(Request{
		Task: TaskRegression, Rows: 4, Cols: 2, TrainRows: 2,
		X: []float32{0.1, 0.7, 0.4, 0.2, 0.9, 0.3, 0.6, 0.8}, Y: []float32{0.5, 1.5, 1, 2},
	}); err != nil {
		t.Fatal(err)
	}
	checkpointtest.RequireRoundTrip(t, trainer.Program(), trainer, map[string][]float32{
		decoderInputWeight: head.decL0W, decoderInputBias: head.decL0B,
		decoderOutputWeight: head.decL1W, decoderOutputBias: head.decL1B,
	})
}
