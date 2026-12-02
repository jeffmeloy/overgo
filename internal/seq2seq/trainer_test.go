//go:build cudatest

package seq2seq

import (
	"testing"

	"overgo/internal/checkpointtest"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
)

// TestTrainerCheckpointRoundTripIsBitExact steps a tiny encoder-decoder
// trainer once, publishes its parameters and optimizer state as a
// checkpoint, and reads both back bit for bit under every parameter name.
func TestTrainerCheckpointRoundTripIsBitExact(t *testing.T) {
	model := tinyModel()
	config := testcheck.Must(trainingprogram.BuiltinOptimizerPolicy().Config(model.TrainableParameterCount()))(t)
	trainer := testcheck.Must(NewTrainer(model, config))(t)
	defer trainer.Close()
	if _, err := trainer.Step(TrainingPair{Source: []int{3, 4}, DecoderInput: []int{1, 5}, Targets: []int{5, 1}}); err != nil {
		t.Fatal(err)
	}
	if !(trainer.GradientL2() > 0) {
		t.Fatalf("step gradient norm %g, want a gradient", trainer.GradientL2())
	}
	trained := make(map[string][]float32, len(trainer.bindings))
	for _, binding := range trainer.bindings {
		trained[binding.name] = trainer.weights[binding.span.start:binding.span.end]
	}
	checkpointtest.RequireRoundTrip(t, trainer.Program(), trainer, trained)
}
