//go:build modeltest

package main

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"overgo/internal/inference"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// Both arms run on one native model with identical supplied tokens. Compare
// the full rows before exercising the selection-only feedback graph.
func TestPackedCellRowsAgainstBranches(t *testing.T) {
	panel, r := openRepairPanel(t)
	checkPackedRows(t, r)
	// The width sweep at 92c3ec960 on these twelve development inputs
	// found two to be the fastest exact concurrent width. Keep both
	// implementations at that width even though sequential was faster.
	const width = 2
	branches := panelArm{name: "branches", width: width}
	packed := panelArm{name: "packed", width: width, packed: true}
	// Establish the exact feedback tokens and warm each path before timing.
	for _, arm := range []panelArm{{name: "sequential", width: 1}, branches, packed} {
		_, err := panel.measure(t, arm, 0)
		testcheck.NoError(t, err)
	}
	if !panel.compare(t, branches, packed) {
		t.Log("no packed win over branches")
	}
}

func checkPackedRows(t *testing.T, r *inference.Runner) {
	t.Helper()
	ctx := t.Context()
	batch := func(packed bool) *inference.ContinuousBatch {
		return testcheck.Must(r.NewContinuousBatch(inference.ContinuousBatchOptions{Device: true, MaxSequences: 2, PackCellRows: packed}))(t)
	}
	branches, packed := batch(false), batch(true)
	defer func() { testcheck.NoError(t, errors.Join(packed.Close(), branches.Close())) }()
	inputs := []inference.SequenceBatchInput{
		{ID: 17, Tokens: []tokenizer.TokenID{1, 17, 102, 32}},
		{ID: 41, Tokens: []tokenizer.TokenID{173, 546}},
	}
	for step := range 8 {
		if step == 2 {
			cancelled, cancel := context.WithCancel(ctx)
			cancel()
			if _, err := packed.Step(cancelled, inputs); !errors.Is(err, context.Canceled) {
				t.Fatalf("cancelled packed step: %v", err)
			}
		}
		if step == 3 {
			slices.Reverse(inputs)
		}
		greedy := step >= 4
		run := func(b *inference.ContinuousBatch) []inference.SequenceBatchOutput {
			if greedy {
				return testcheck.Must(b.StepGreedy(ctx, inputs))(t)
			}
			return testcheck.Must(b.Step(ctx, inputs))(t)
		}
		want, got := run(branches), run(packed)
		if len(got) != len(inputs) || len(want) != len(got) {
			t.Fatalf("step %d incomplete", step)
		}
		for i, v := range got {
			w := want[i]
			if !v.PackedCells || w.PackedCells || v.ID != inputs[i].ID || w.ID != v.ID || v.Position != w.Position || v.Tokens != w.Tokens || !slices.Equal(v.Pages, w.Pages) || v.Token != w.Token {
				t.Fatalf("step %d row %d packed=%t/%t position=%d/%d token=%d/%d", step, i, v.PackedCells, w.PackedCells, v.Position, w.Position, v.Token, w.Token)
			}
			token := w.Token
			if !greedy {
				if len(v.Logits) == 0 || len(v.Logits) != len(w.Logits) {
					t.Fatal("missing logits")
				}
				for j, logit := range v.Logits {
					if math.Float32bits(logit) != math.Float32bits(w.Logits[j]) {
						t.Fatalf("step %d row %d logit %d differs: %g vs %g", step, i, j, logit, w.Logits[j])
					}
				}
				token = tokenizer.TokenID(10*step + i + 1)
			}
			inputs[i].Tokens = []tokenizer.TokenID{token}
		}
	}
}
