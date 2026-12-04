//go:build modeltest

package thoughtbank

import (
	"fmt"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

func TestFractaleTwentyTokenProcessProbe(t *testing.T) {
	modelDirectory := fractaleDirectory(t)
	weights, config, err := LoadCheckpoint(filepath.Join(modelDirectory, "model.pt"))
	testcheck.NoError(t, err)
	ids := make([]int32, 20)
	for index := range ids {
		ids[index] = int32((index * 1237) % config.Vocab)
	}
	memory := make([]float32, 4*config.MemDim)
	reference, err := FastWeightBankLMForward(ids, memory, 4, weights)
	testcheck.NoError(t, err)
	prompt := len(ids) / 2
	_, promptLogits, err := FastWeightBankLMDecodeInit(weights, ids[:prompt], memory, 4)
	testcheck.NoError(t, err)
	if delta := testcheck.MaxAbsDiff(promptLogits, reference.Logits[(prompt-1)*config.Vocab:prompt*config.Vocab]); delta != 0 {
		t.Fatalf("prompt delta %.3e", delta)
	}
	state, logits, err := FastWeightBankLMDecodeInit(weights, ids[:1], memory, 4)
	testcheck.NoError(t, err)
	for position := 1; position < len(ids); position++ {
		logits = testcheck.Must(FastWeightBankLMDecodeStep(state, ids[position]))(t)
		if delta := testcheck.MaxAbsDiff(logits, reference.Logits[position*config.Vocab:(position+1)*config.Vocab]); delta != 0 {
			t.Fatalf("position %d delta %.3e", position, delta)
		}
	}
	bank, slots, err := state.MemBank()
	testcheck.NoError(t, err)
	if slots != reference.Slots || testcheck.MaxAbsDiff(bank, reference.MemBank) != 0 {
		t.Fatal("carried bank differs")
	}
	fmt.Printf("FRACTALE_PROCESS_PROBE tokens=%d vocab=%d\n", len(ids), config.Vocab)
}
