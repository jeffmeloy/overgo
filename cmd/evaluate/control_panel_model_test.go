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
	"overgo/internal/tensorstats"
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
	arms, zero := panelArms(t, spec.Architecture, depth, width, layer, keep, panelDirection{}, panelContrasts, panelCapture(t, r))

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

func panelCapture(t *testing.T, r *inference.Runner) func(context.Context, string, []int32) ([]float32, error) {
	return func(ctx context.Context, text string, taps []int32) ([]float32, error) {
		ids := testcheck.Must(r.TokenizeText(text, true, false))(t)
		rows, err := r.ExtractLayerInputs(ctx, ids, taps)
		if err != nil {
			return nil, err
		}
		return rows.LastRowView().Data, nil
	}
}

// Scan with the unprotected direction. Pick one layer before comparing
// preservation choices and controls on fresh draws. Removing the only layer
// is the stock arm. Reserve further development draws for one final test.
func TestControlVectorLayerScanHoldsOnUnseenPrompts(t *testing.T) {
	// Serial. Compare each intervention on the same resident model.
	r, reading := openCalibrated4B(t)
	testcheck.NoError(t, r.ServeProjections(t.Context(), inference.ProjectionPath{Products: inference.NativeProducts, Cache: inference.F32Cache}))
	spec := r.Spec()
	depth, width := int(spec.BlockCount), int(spec.EmbeddingLength)
	capture := panelCapture(t, r)
	if !r.SupportsControlVectors() {
		t.Fatal("control programs unavailable")
	}
	draw := func(index int) evaluation.GroupedChoiceSuite {
		return testcheck.Must(evaluation.TextCalibrationDraw(reading.Model, reading.Selected, index))(t)
	}
	// Draw zero already selected the length. Reuse only its unanswered
	// prompts, in the same order for the candidate and every real control.
	probes := draw(0).Cases
	training := decisionContrasts(testcheck.Must(taskContrasts(draw(2), draw(3)))(t), probes)
	controls := func(i int) []controlvector.Contrast {
		return decisionContrasts(panelContrasts(i), probes)
	}
	direction := testcheck.Must(controlvector.Extract(t.Context(), spec.Architecture, depth, width, 1, depth-1, training, nil, capture))(t)
	direction.Mode = "project-pos"
	measure := developmentScorer(t, r, draw(4), draw(5))
	stock := measure(nil)
	if stock.total == stock.retained || stock.retained == 0 {
		t.Logf("no scope to demonstrate both correction and retention: %+v", stock)
		return
	}
	var chosen int
	changed := false
	var top panelScore
	for layer := 1; layer < depth; layer++ {
		config := controlvector.Config{Maps: []controlvector.Map{direction}, Mode: direction.Mode, First: layer, Last: layer, Strength: 1}
		forward := measure(testcheck.Must(controlvector.Compile(config, spec.Architecture, depth, width))(t))
		row := direction.Directions[layer]
		for i := range row {
			row[i] = -row[i]
		}
		reverse := measure(testcheck.Must(controlvector.Compile(config, spec.Architecture, depth, width))(t))
		// Reuse the original forward direction for ranking the chosen layer.
		for i := range row {
			row[i] = -row[i]
		}
		t.Logf("layer %d forward %+v reverse %+v", layer, forward, reverse)
		changed = changed || forward != stock || reverse != stock
		if forward.improves() && comparePanel(forward, reverse) > 0 && (chosen == 0 || comparePanel(forward, top) > 0) {
			chosen, top = layer, forward
		}
	}
	if !changed {
		t.Fatal("all forward and reverse interventions were inert")
	}
	t.Logf("stock %+v selected layer %d", stock, chosen)
	if chosen == 0 {
		t.Log("no qualifying single layer on development draws, no confirmation attempted")
		return
	}
	keep := draw(1)
	alpha := evaluation.SignPower(len(keep.Cases)).Alpha
	n := panelControls(alpha)
	arms, zero := panelArms(t, spec.Architecture, depth, width, chosen, keep, panelDirection{"generated arithmetic", direction.Directions[chosen]}, controls, capture)
	rankOn := developmentScorer(t, r, draw(6), draw(7))
	rankOn(zero)
	var scores []panelScore
	for _, a := range arms {
		scores = append(scores, rankOn(a.program))
	}
	best, rank, freeze, err := panelVerdict(scores, n)
	testcheck.NoError(t, err)
	t.Logf("layer %d rank %d/%d preservation %s score %+v freeze %t", chosen, rank, n+1, arms[best].preservation, scores[best], freeze)
	if !freeze {
		return
	}
	groups := map[string][]evaluation.GroupedChoiceSuite{}
	for index := 8; index < 16; index++ {
		d := draw(index)
		for _, q := range d.Cases {
			one := d
			one.Cases = []evaluation.DemonstratedChoice{q}
			groups[q.Group] = append(groups[q.Group], one)
		}
	}
	var nets []int64
	lost := 0
	for _, q := range keep.Cases {
		held := developmentScorer(t, r, groups[q.Group]...)
		base, edited := held(zero), held(arms[best].program)
		if base.total != 8 || edited.total != base.total {
			t.Fatal("incomplete held panel", q.Group)
		}
		t.Logf("template %s layer removed %+v selected %+v", q.Group, base, edited)
		nets = append(nets, int64(edited.fixed-edited.lost))
		lost += edited.lost
	}
	tail := tensorstats.GroupedSignTail(nets)
	t.Logf("held gains %v p=%g losses=%d qualifies=%t", nets, tail, lost, lost == 0 && tail <= alpha)
}
