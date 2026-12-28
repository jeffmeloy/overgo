//go:build modeltest

package main

import (
	"context"
	"crypto/sha256"
	"testing"

	"overgo/internal/controlvector"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestControlVectorRanksAmongRealControls(t *testing.T) {
	// Serial. One resident runner serves calibration, capture and every arm.
	r, reading := openCalibrated4B(t)
	path := inference.ProjectionPath{Products: inference.NativeProducts, Cache: inference.F32Cache}
	testcheck.NoError(t, r.ServeProjections(t.Context(), path))
	if !r.SupportsControlVectors() {
		t.Fatal("pinned runner does not support control vectors")
	}
	// Draw zero selected the length. Draw one supplies the protected span.
	// Two further development draws give each template equal weight.
	draw := func(index int) evaluation.GroupedChoiceSuite {
		return testcheck.Must(evaluation.TextCalibrationDraw(reading.Model, reading.Selected, index))(t)
	}
	keep := draw(1)
	alpha := evaluation.SignPower(len(keep.Cases)).Alpha
	n := panelControls(alpha)
	if len(panelTopics) != n+1 {
		t.Fatalf("need exactly %d unrelated topics for falseGain=%g", n, alpha)
	}
	spec := r.Spec()
	depth, width := int(spec.BlockCount), int(spec.EmbeddingLength)
	// Match the existing projection fixture's single tap pending layer-scan.
	layer := 2 * depth / 3
	t.Logf("development path=%s layer=%d preservation=%s k=%d real controls=%d alpha=%g", path, layer, keep.Source, len(keep.Cases), n, alpha)
	arms, zero := panelArms(t, spec.Architecture, depth, width, layer, keep, func(ctx context.Context, text string, taps []int32) ([]float32, error) {
		ids := testcheck.Must(r.TokenizeText(text, true, false))(t)
		rows, err := r.ExtractLayerInputs(ctx, ids, taps)
		if err != nil {
			return nil, err
		}
		return rows.LastRowView().Data, nil
	})

	measure := developmentScorer(t, r, draw(2), draw(3))
	var scores []panelScore
	changed := false
	for _, arm := range arms {
		s := measure(arm.program)
		changed = changed || s.shift != 0 || s.fixed+s.lost != 0
		t.Logf("topic=%q preserve=%s strength=1 map=%x shift=%g fixed=%d/%d retained=%d/%d surviving_norm=%g",
			arm.topic, arm.preservation, arm.program.Signature(), s.shift, s.fixed, s.total-s.retained-s.lost, s.retained, s.retained+s.lost, arm.survival)
		scores = append(scores, s)
	}
	if !changed || zero != nil {
		t.Fatal("inert panel or non-stock zero binding")
	}
	baseline := measure(zero)
	best, rank, freeze, err := panelVerdict(scores, n)
	testcheck.NoError(t, err)
	t.Logf("development strength=0 bit-identical=%d/%d best=%s rank=%d/%d tail=%g freeze=%t",
		baseline.total, baseline.total, arms[best].preservation, rank, n+1, float64(rank)/float64(n+1), freeze)
	if freeze {
		t.Logf("development candidate only model=%s layer=%d strength=1 map=%x", reading.Model, layer, arms[best].program.Signature())
	}
}

// Bind the stock logits and answer keys once, independently of the layer or
// direction under study. A zero program always probes the runner again.
func developmentScorer(t *testing.T, r *inference.Runner, draws ...evaluation.GroupedChoiceSuite) func(*controlvector.Program) panelScore {
	t.Helper()
	type question struct {
		prompt  []tokenizer.TokenID
		choices []int
		key     int
		base    []float32
	}
	var questions []question
	var stock []float64
	for _, dev := range draws {
		t.Logf("development questions=%s", dev.Source)
		for _, q := range dev.Cases {
			prompt, answers, err := r.ContinuationTokens(q.Prompt, q.Candidates, false)
			testcheck.NoError(t, err)
			var choices []int
			for _, answer := range answers {
				if len(answer) != 1 {
					t.Fatalf("%s needs a single token per answer, got %v", q.Name, answer)
				}
				choices = append(choices, int(answer[0]))
			}
			base := probeNextLogits(t, r, prompt, modelapi.GenerateOptions{})
			stock = append(stock, panelMargin(base, choices, q.Answer))
			questions = append(questions, question{prompt, choices, q.Answer, base})
		}
	}
	t.Logf("stock correct=%d/%d", scorePanel(stock, stock).retained, len(stock))
	seen := map[[sha256.Size]byte]panelScore{}
	return func(program *controlvector.Program) panelScore {
		if s, ok := seen[program.Signature()]; program != nil && ok {
			return s
		}
		margins := make([]float64, len(questions))
		for i, q := range questions {
			row := probeNextLogits(t, r, q.prompt, modelapi.GenerateOptions{Control: program})
			if program == nil && !solverBits(q.base, row) {
				t.Fatalf("zero changed logits for development question %d", i)
			}
			margins[i] = panelMargin(row, q.choices, q.key)
		}
		s := scorePanel(stock, margins)
		seen[program.Signature()] = s
		return s
	}
}
