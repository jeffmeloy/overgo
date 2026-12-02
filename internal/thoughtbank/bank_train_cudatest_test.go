//go:build cudatest

package thoughtbank

import (
	"math/rand"
	"overgo/internal/checkpointtest"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
	"testing"
)

// TestBankTrainerCheckpointRoundTripIsBitExact steps the bank trainer once
// and holds the checkpoint it publishes to its bank tensors and optimizer
// state bit for bit.
func TestBankTrainerCheckpointRoundTripIsBitExact(t *testing.T) {
	rng := rand.New(rand.NewSource(20260930))
	weights, input, memory, rows, slots := newFastWeightBankFixture(rng, false)
	config := testcheck.Must(trainingprogram.BuiltinOptimizerPolicy().Config(len(weights.FWA) + len(weights.FWB) + len(weights.FWO) + len(weights.NormWeight)))(t)
	trainer := testcheck.Must(weights.NewTrainer(config))(t)
	defer trainer.Close()
	example := BankTrainingExample{Input: input, Memory: memory, Target: randSlice(rng, len(input), 1), Rows: rows, Slots: slots}
	before := testcheck.Must(trainer.Loss(example))(t)
	result, err := trainer.Step(example)
	if err != nil || result.Loss != before || !(result.GradientL2 > 0) {
		t.Fatalf("step = %+v (%v), want the loss before it (%g) and a gradient", result, err, before)
	}
	program := testcheck.Must(trainingprogram.CompileObjectiveProgram(trainingprogram.ObjectiveTokenPrediction, nil, trainer.OptimizerPlan()))(t)
	checkpointtest.RequireRoundTrip(t, program, trainer, map[string][]float32{
		"bank.fw_a": weights.FWA, "bank.fw_b": weights.FWB, "bank.fw_o": weights.FWO, "bank.norm": weights.NormWeight,
	})
}
