//go:build modeltest

package seq2seq

import (
	"overgo/internal/optimizer"
	"overgo/internal/testcheck"

	"bufio"
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/modeltest"
	"overgo/internal/recipecontract"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
)

func realGSM8KTrainingPair(t *testing.T, ordinal int) (*Generator, TrainingPair, trainingdata.Example) {
	t.Helper()
	if ordinal < 0 {
		t.Fatal("negative GSM8K record ordinal")
	}
	roots := testcheck.Must(dataroot.Resolve())(t)
	recordPath := filepath.Join(roots.Datasets, "openai_gsm8k_train.jsonl")
	file, err := os.Open(recordPath)
	if err != nil {
		t.Fatalf("GSM8K dataset unavailable: %v", err)
	}
	scanner := bufio.NewScanner(file)
	for index := 0; index <= ordinal; index++ {
		if !scanner.Scan() {
			file.Close()
			t.Fatalf("GSM8K record %d unavailable: %v", ordinal, scanner.Err())
		}
	}
	record := scanner.Text()
	testcheck.NoError(t, file.Close())
	datasetID, _ := artifact.IdentifyBytes(artifact.KindDataset, []byte(recordPath))
	splitID, _ := artifact.IdentifyBytes(artifact.KindDatasetShard, []byte(recordPath+"#train"))
	processorID, _ := artifact.IdentifyBytes(artifact.KindProfile, []byte("json-text-pair/question-answer/v1"))
	processor := testcheck.Must(trainingdata.JSONTextPairProcessor("question", "answer"))(t)
	authority := trainingdata.Authority{
		Dataset: datasetID, Split: splitID, Processors: []artifact.ID{processorID}, Seed: 17,
		Signature: recipecontract.ModalitySignature{Inputs: []recipecontract.Modality{recipecontract.ModalityText}, Outputs: []recipecontract.Modality{recipecontract.ModalityText}},
	}
	materialized := testcheck.Must(trainingdata.MaterializeDocuments(authority, processorID, []string{record}, trainingdata.ProcessorBinding{
		Artifact: processorID, Modalities: []recipecontract.Modality{recipecontract.ModalityText}, Process: processor,
	}))(t)
	defer materialized.Close()
	stream := testcheck.Must(trainingdata.NewStream(materialized, nil))(t)
	batcher := testcheck.Must(trainingdata.NewBatcher(stream, trainingdata.BatchPolicy{Examples: 1, MicrobatchExamples: 1, DecodeWorkers: 1}))(t)
	batch := testcheck.Must(batcher.Next(context.Background()))(t)
	generator := testcheck.Must(LoadGenerator(modeltest.Directory(t, "needle")))(t)
	pair := testcheck.Must(generator.TrainingPair(batch.Examples[0]))(t)
	return generator, pair, batch.Examples[0]
}

func TestNeedleRealGSM8KTrainingPair(t *testing.T) {
	generator, pair, example := realGSM8KTrainingPair(t, 0)
	if len(pair.Source) < 12 || len(pair.Targets) < 20 || pair.DecoderInput[0] != generator.model.Dims.StartToken || pair.Targets[len(pair.Targets)-1] != generator.model.Dims.EOSToken {
		t.Fatalf("unexpected real pair geometry source=%d decoder=%d target=%d", len(pair.Source), len(pair.DecoderInput), len(pair.Targets))
	}
	loss := testcheck.Must(generator.model.Loss(pair))(t)
	if math.IsNaN(loss) || math.IsInf(loss, 0) || loss <= 0 || loss >= 20 {
		t.Fatalf("real GSM8K teacher-forced loss=%g", loss)
	}
	input, target, _ := trainingdata.TextPair(example)
	if !strings.Contains(input, "Natalia") || !strings.Contains(target, "#### 72") {
		t.Fatalf("unexpected GSM8K record %q -> %q", input, target)
	}
	t.Logf("real GSM8K record: source_tokens=%d target_tokens=%d baseline_loss=%.6f", len(pair.Source), len(pair.Targets), loss)
}

func TestNeedleRealGSM8KCompiledTraining(t *testing.T) {
	generator, pair, _ := realGSM8KTrainingPair(t, 0)
	before := testcheck.Must(generator.model.Loss(pair))(t)
	trainer := testcheck.Must(newConstantTrainer(generator.model, 3, 0.001, 0.9))(t)
	defer trainer.Close()
	var operators []string
	exec := testcheck.Must(trainingprogram.Bind(trainer.Program(), []trainingprogram.Binding[struct{}]{
		{Operator: trainingForward, Execute: func(*struct{}) error { operators = append(operators, trainingForward); return nil }},
		{Operator: trainingBackward, Execute: func(*struct{}) error { operators = append(operators, trainingBackward); return nil }},
		{Operator: trainingMuon, Execute: func(*struct{}) error { operators = append(operators, trainingMuon); return nil }},
	}))(t)
	testcheck.NoError(t, exec.Run(&struct{}{}))
	if len(operators) != 3 || operators[0] != trainingForward || operators[1] != trainingBackward || operators[2] != trainingMuon {
		t.Fatalf("compiled operators = %+v", operators)
	}
	probe := trainingStep{pair: pair}
	testcheck.NoError(t, trainer.forward(&probe))
	if len(probe.trace.layers) != generator.model.Dims.DecoderLayers {
		t.Fatalf("decoder traces=%d want=%d", len(probe.trace.layers), generator.model.Dims.DecoderLayers)
	}
	for layer, trace := range probe.trace.layers {
		if len(trace.self.projected) == 0 || len(trace.cross.projected) == 0 || len(trace.cross.source) == 0 {
			t.Fatalf("decoder layer %d training trace is incomplete", layer)
		}
	}
	trajectory := make([]float64, 3)
	for step := range trajectory {
		trajectory[step] = testcheck.Must(trainer.Step(pair))(t)
	}
	after := testcheck.Must(generator.model.Loss(pair))(t)
	if trajectory[0] != before || !(trajectory[1] < trajectory[0] && trajectory[2] < trajectory[1] && after < trajectory[2]) {
		t.Fatalf("real GSM8K loss did not descend: before=%g trajectory=%v after=%g", before, trajectory, after)
	}
	t.Logf("real GSM8K compiled Muon: %.6f -> %.6f via %v", before, after, trajectory)
}

func TestNeedleRealGSM8KHeldOutEvaluation(t *testing.T) {
	generator, trainPair, _ := realGSM8KTrainingPair(t, 0)
	_, heldOutPair, heldOutExample := realGSM8KTrainingPair(t, 1)
	trainBefore := testcheck.Must(generator.model.Loss(trainPair))(t)
	heldOutBefore := testcheck.Must(generator.model.Loss(heldOutPair))(t)
	trainer := testcheck.Must(newConstantTrainer(generator.model, 3, 0.001, 0.9))(t)
	defer trainer.Close()
	for range 3 {
		if _, err := trainer.Step(trainPair); err != nil {
			t.Fatal(err)
		}
	}
	trainAfter := testcheck.Must(generator.model.Loss(trainPair))(t)
	heldOutAfter := testcheck.Must(generator.model.Loss(heldOutPair))(t)
	if !(trainAfter < trainBefore) || math.IsNaN(heldOutAfter) || math.IsInf(heldOutAfter, 0) || heldOutAfter <= 0 {
		t.Fatalf("invalid train/held-out result train %.6f -> %.6f held-out %.6f -> %.6f", trainBefore, trainAfter, heldOutBefore, heldOutAfter)
	}
	heldInput, heldTarget, _ := trainingdata.TextPair(heldOutExample)
	if !strings.Contains(heldInput, "babysitting") || !strings.Contains(heldTarget, "#### 10") {
		t.Fatalf("unexpected held-out GSM8K record %q -> %q", heldInput, heldTarget)
	}
	t.Logf("real GSM8K train %.6f -> %.6f; held-out %.6f -> %.6f", trainBefore, trainAfter, heldOutBefore, heldOutAfter)
}

// TestNeedleRealGSM8KDecoderBlockGradients takes one backward pass of the real model and checks each attention block
// of the two decoder layers nearest the output: the gradient reaching its attention is finite and not zero, and the
// analytic gradient of its gate, its projections and its norms matches a finite difference of the loss.
func TestNeedleRealGSM8KDecoderBlockGradients(t *testing.T) {
	generator, pair, _ := realGSM8KTrainingPair(t, 0)
	trainer := testcheck.Must(newConstantTrainer(generator.model, 1, 0.001, 0.9))(t)
	defer trainer.Close()
	wantParameters := []string{
		"decoder.final_norm", "decoder.final_cross.raw_gate", "decoder.final_cross.output",
		"decoder.final_cross.input_norm", "decoder.final_cross.q_norm", "decoder.final_cross.k_norm",
		"decoder.final_cross.q", "decoder.final_cross.k", "decoder.final_cross.v",
		"decoder.final_self.raw_gate", "decoder.final_self.output", "decoder.final_self.input_norm",
		"decoder.final_self.q_norm", "decoder.final_self.k_norm",
		"decoder.final_self.q", "decoder.final_self.k", "decoder.final_self.v",
		"decoder.layer6.cross.raw_gate", "decoder.layer6.cross.output",
		"decoder.layer6.cross.input_norm", "decoder.layer6.cross.q_norm", "decoder.layer6.cross.k_norm",
		"decoder.layer6.cross.q", "decoder.layer6.cross.k", "decoder.layer6.cross.v",
		"decoder.layer6.self.raw_gate", "decoder.layer6.self.output", "decoder.layer6.self.input_norm",
		"decoder.layer6.self.q_norm", "decoder.layer6.self.k_norm",
		"decoder.layer6.self.q", "decoder.layer6.self.k", "decoder.layer6.self.v",
	}
	parameters := trainer.Program().Parameters()
	if len(parameters) < len(wantParameters) {
		t.Fatalf("compiled parameter count=%d want at least %d", len(parameters), len(wantParameters))
	}
	for index, name := range wantParameters {
		if parameters[index].Name != name || !parameters[index].Trainable {
			t.Fatalf("compiled parameter[%d]=%+v want trainable %q", index, parameters[index], name)
		}
	}
	probe := trainingStep{pair: pair}
	testcheck.NoError(t, trainer.forward(&probe))
	testcheck.NoError(t, trainer.backward(&probe))
	final := generator.model.Dims.DecoderLayers - 1
	for _, block := range []struct {
		name  string
		layer int
		cross bool
		// radius is how many BF16 words either side of a projection weight its finite difference steps.
		radius uint16
		// norms and output say which further gradients the block's finite differences cover.
		norms, output bool
	}{
		{name: "final cross", layer: final, cross: true, radius: 1, norms: true, output: true},
		{name: "final self", layer: final, radius: 1},
		{name: "penultimate cross", layer: final - 1, cross: true, radius: 4, norms: true},
		{name: "penultimate self", layer: final - 1, radius: 4, norms: true},
	} {
		t.Run(block.name, func(t *testing.T) {
			weights, layout, core := &generator.model.decoderSelf[block.layer], trainer.layout.decoder[block.layer].self, probe.decoder[block.layer].self
			if block.cross {
				weights, layout, core = &generator.model.decoderCross[block.layer], trainer.layout.decoder[block.layer].cross, probe.decoder[block.layer].cross
			}
			qNorm, kNorm, vNorm := gradientL2(core.q), gradientL2(core.k), gradientL2(core.v)
			for _, norm := range []float64{qNorm, kNorm, vNorm} {
				if norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
					t.Fatalf("attention gradient norms q=%g k=%g v=%g", qNorm, kNorm, vNorm)
				}
			}
			originalRaw, originalGate := weights.rawGate, weights.gate
			const epsilon = float32(1e-3)
			weights.rawGate, weights.gate = originalRaw+epsilon, sigmoid(originalRaw+epsilon)
			plus := testcheck.Must(generator.model.Loss(pair))(t)
			weights.rawGate, weights.gate = originalRaw-epsilon, sigmoid(originalRaw-epsilon)
			minus := testcheck.Must(generator.model.Loss(pair))(t)
			weights.rawGate, weights.gate = originalRaw, originalGate
			finite := (plus - minus) / (2 * float64(epsilon))
			analytic := float64(layout.rawGate.of(probe.gradient)[0])
			if delta := math.Abs(analytic - finite); delta > 2e-3 {
				t.Fatalf("%s gate gradient analytic=%g finite_difference=%g delta=%g", block.name, analytic, finite, delta)
			}
			qAnalytic, qFinite := verifyBF16GradientRadius(t, generator.model, pair, weights.q, layout.q.of(probe.gradient), block.radius)
			kAnalytic, kFinite := verifyBF16GradientRadius(t, generator.model, pair, weights.k, layout.k.of(probe.gradient), block.radius)
			vAnalytic, vFinite := verifyBF16GradientRadius(t, generator.model, pair, weights.v, layout.v.of(probe.gradient), block.radius)
			t.Logf("attention gradient norms q=%g k=%g v=%g; raw gate %g/%g; finite differences q=%g/%g k=%g/%g v=%g/%g",
				qNorm, kNorm, vNorm, analytic, finite, qAnalytic, qFinite, kAnalytic, kFinite, vAnalytic, vFinite)
			if block.norms {
				inAnalytic, inFinite := verifyFloat32Gradient(t, generator.model, pair, weights.inNorm, layout.inputNorm.of(probe.gradient))
				qNormAnalytic, qNormFinite := verifyFloat32Gradient(t, generator.model, pair, weights.qNorm, layout.qNorm.of(probe.gradient))
				kNormAnalytic, kNormFinite := verifyFloat32Gradient(t, generator.model, pair, weights.kNorm, layout.kNorm.of(probe.gradient))
				t.Logf("norm finite differences: input_norm=%g/%g q_norm=%g/%g k_norm=%g/%g",
					inAnalytic, inFinite, qNormAnalytic, qNormFinite, kNormAnalytic, kNormFinite)
			}
			if !block.output {
				return
			}
			// The output projection is held closer than the others: its strongest gradient on a positive weight,
			// one BF16 word either side.
			gradient := layout.output.of(probe.gradient)
			index := -1
			for candidate, value := range gradient {
				word := weights.o[candidate]
				if word > 1 && word < 0x7f00 && (word&0x8000) == 0 &&
					(index < 0 || math.Abs(float64(value)) > math.Abs(float64(gradient[index]))) {
					index = candidate
				}
			}
			if index < 0 {
				t.Fatal("positive output weight absent")
			}
			original := weights.o[index]
			weights.o[index] = original + 1
			plus = testcheck.Must(generator.model.Loss(pair))(t)
			weights.o[index] = original - 1
			minus = testcheck.Must(generator.model.Loss(pair))(t)
			weights.o[index] = original
			plusWeight := float64(math.Float32frombits(uint32(original+1) << 16))
			minusWeight := float64(math.Float32frombits(uint32(original-1) << 16))
			finite = (plus - minus) / (plusWeight - minusWeight)
			analytic = float64(gradient[index])
			delta := math.Abs(analytic - finite)
			if limit := 0.03 * max(math.Abs(analytic), math.Abs(finite)); delta > limit {
				t.Fatalf("output gradient[%d] analytic=%g finite_difference=%g delta=%g limit=%g", index, analytic, finite, delta, limit)
			}
			t.Logf("output gradient[%d]: analytic=%g finite_difference=%g", index, analytic, finite)
		})
	}
}

func TestNeedleRealGSM8KFullDecoderMuon(t *testing.T) {
	generator, trainPair, _ := realGSM8KTrainingPair(t, 0)
	_, heldOutPair, _ := realGSM8KTrainingPair(t, 1)
	type blockSnapshot struct {
		q, k, v, o    []uint16
		rawGate, gate float32
	}
	snapshot := func(block *attnBlock) blockSnapshot {
		return blockSnapshot{slices.Clone(block.q), slices.Clone(block.k), slices.Clone(block.v), slices.Clone(block.o), block.rawGate, block.gate}
	}
	selfBefore := make([]blockSnapshot, generator.model.Dims.DecoderLayers)
	crossBefore := make([]blockSnapshot, generator.model.Dims.DecoderLayers)
	for layer := range generator.model.Dims.DecoderLayers {
		selfBefore[layer] = snapshot(&generator.model.decoderSelf[layer])
		crossBefore[layer] = snapshot(&generator.model.decoderCross[layer])
	}
	trainBefore := testcheck.Must(generator.model.Loss(trainPair))(t)
	heldOutBefore := testcheck.Must(generator.model.Loss(heldOutPair))(t)
	trainer := testcheck.Must(newConstantTrainer(generator.model, 3, 0.001, 0.9))(t)
	defer trainer.Close()
	parameters := trainer.Program().Parameters()
	wantCount := 1 + generator.model.Dims.DecoderLayers*2*8
	if len(parameters) < wantCount {
		t.Fatalf("compiled parameters=%d want at least %d decoder parameters", len(parameters), wantCount)
	}
	compiled := make(map[string]bool, len(parameters))
	for _, parameter := range parameters {
		compiled[parameter.Name] = parameter.Trainable
	}
	suffixes := []string{"raw_gate", "output", "input_norm", "q_norm", "k_norm", "q", "k", "v"}
	for layer := range generator.model.Dims.DecoderLayers {
		for _, kind := range []string{"self", "cross"} {
			prefix := fmt.Sprintf("decoder.layer%d.%s", layer, kind)
			if layer == generator.model.Dims.DecoderLayers-1 {
				prefix = "decoder.final_" + kind
			}
			for _, suffix := range suffixes {
				name := prefix + "." + suffix
				if !compiled[name] {
					t.Fatalf("compiled trainable parameter %q absent", name)
				}
			}
		}
	}
	probe := trainingStep{pair: trainPair}
	testcheck.NoError(t, trainer.forward(&probe))
	testcheck.NoError(t, trainer.backward(&probe))
	if gradientL2(probe.decoderInputGradient) == 0 {
		t.Fatal("decoder input gradient is zero")
	}
	for _, binding := range trainer.bindings {
		gradient := probe.gradient[binding.span.start:binding.span.end]
		if norm := gradientL2(gradient); norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
			t.Fatalf("parameter %q gradient norm=%g", binding.name, norm)
		}
	}
	trajectory := make([]float64, 3)
	for step := range trajectory {
		trajectory[step] = testcheck.Must(trainer.Step(trainPair))(t)
	}
	trainAfter := testcheck.Must(generator.model.Loss(trainPair))(t)
	heldOutAfter := testcheck.Must(generator.model.Loss(heldOutPair))(t)
	if !(trajectory[1] < trajectory[0] && trajectory[2] < trajectory[1] && trainAfter < trajectory[2]) ||
		math.IsNaN(heldOutAfter) || math.IsInf(heldOutAfter, 0) || heldOutAfter <= 0 {
		t.Fatalf("full decoder result train %.6f -> %v -> %.6f held-out %.6f -> %.6f", trainBefore, trajectory, trainAfter, heldOutBefore, heldOutAfter)
	}
	changed := 0
	for layer := range generator.model.Dims.DecoderLayers {
		self := &generator.model.decoderSelf[layer]
		cross := &generator.model.decoderCross[layer]
		if self.rawGate == selfBefore[layer].rawGate || self.gate == selfBefore[layer].gate ||
			cross.rawGate == crossBefore[layer].rawGate || cross.gate == crossBefore[layer].gate {
			t.Fatalf("decoder layer %d gates did not update: self raw=%g folded=%g cross raw=%g folded=%g", layer, self.rawGate, self.gate, cross.rawGate, cross.gate)
		}
		for name, count := range map[string]int{
			"self.q": changedBF16(selfBefore[layer].q, self.q), "self.k": changedBF16(selfBefore[layer].k, self.k), "self.v": changedBF16(selfBefore[layer].v, self.v),
			"self.o":  changedBF16(selfBefore[layer].o, self.o),
			"cross.q": changedBF16(crossBefore[layer].q, cross.q), "cross.k": changedBF16(crossBefore[layer].k, cross.k), "cross.v": changedBF16(crossBefore[layer].v, cross.v),
			"cross.o": changedBF16(crossBefore[layer].o, cross.o),
		} {
			if count == 0 {
				t.Fatalf("decoder layer %d %s did not update", layer, name)
			}
			changed += count
		}
	}
	t.Logf("real GSM8K full decoder Muon: train %.6f -> %.6f; held-out %.6f -> %.6f; BF16 projection words changed=%d", trainBefore, trainAfter, heldOutBefore, heldOutAfter, changed)
}

func TestNeedleRealGSM8KEncoderMuon(t *testing.T) {
	generator, trainPair, _ := realGSM8KTrainingPair(t, 0)
	_, heldOutPair, _ := realGSM8KTrainingPair(t, 1)
	type projectionSnapshot struct{ q, k, v []uint16 }
	before := make([]projectionSnapshot, generator.model.Dims.EncoderLayers)
	for layer := range generator.model.Dims.EncoderLayers {
		block := &generator.model.encoder[layer]
		before[layer] = projectionSnapshot{append([]uint16(nil), block.q...), append([]uint16(nil), block.k...), append([]uint16(nil), block.v...)}
	}
	finalNormBefore := append([]float32(nil), generator.model.encFinalNorm...)
	trainBefore := testcheck.Must(generator.model.Loss(trainPair))(t)
	heldOutBefore := testcheck.Must(generator.model.Loss(heldOutPair))(t)
	trainer := testcheck.Must(newConstantTrainer(generator.model, 3, 0.001, 0.9))(t)
	defer trainer.Close()
	wantCount := 1 + generator.model.Dims.DecoderLayers*2*8 + 1 + generator.model.Dims.EncoderLayers*8 + 1
	if parameters := trainer.Program().Parameters(); len(parameters) != wantCount {
		t.Fatalf("compiled parameters=%d want=%d", len(parameters), wantCount)
	}
	probe := trainingStep{pair: trainPair}
	testcheck.NoError(t, trainer.forward(&probe))
	testcheck.NoError(t, trainer.backward(&probe))
	if gradientL2(probe.memoryGradient) == 0 || gradientL2(probe.encoderInputGradient) == 0 {
		t.Fatalf("encoder boundary gradients memory=%g input=%g", gradientL2(probe.memoryGradient), gradientL2(probe.encoderInputGradient))
	}
	encoderGroups := 0
	for _, binding := range trainer.bindings {
		if !strings.HasPrefix(binding.name, "encoder.") {
			continue
		}
		encoderGroups++
		if norm := gradientL2(probe.gradient[binding.span.start:binding.span.end]); norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
			t.Fatalf("parameter %q gradient norm=%g", binding.name, norm)
		}
	}
	if want := 1 + generator.model.Dims.EncoderLayers*8; encoderGroups != want {
		t.Fatalf("encoder parameter groups=%d want=%d", encoderGroups, want)
	}
	analytic, finite := verifyFloat32Gradient(
		t, generator.model, trainPair, generator.model.encFinalNorm,
		trainer.layout.encoderFinalNorm.of(probe.gradient),
	)
	trajectory := make([]float64, 3)
	for step := range trajectory {
		trajectory[step] = testcheck.Must(trainer.Step(trainPair))(t)
	}
	trainAfter := testcheck.Must(generator.model.Loss(trainPair))(t)
	heldOutAfter := testcheck.Must(generator.model.Loss(heldOutPair))(t)
	if !(trajectory[1] < trajectory[0] && trajectory[2] < trajectory[1] && trainAfter < trajectory[2]) ||
		math.IsNaN(heldOutAfter) || math.IsInf(heldOutAfter, 0) || heldOutAfter <= 0 {
		t.Fatalf("encoder result train %.6f -> %v -> %.6f held-out %.6f -> %.6f", trainBefore, trajectory, trainAfter, heldOutBefore, heldOutAfter)
	}
	changed := 0
	for layer := range generator.model.Dims.EncoderLayers {
		block := &generator.model.encoder[layer]
		for name, count := range map[string]int{
			"q": changedBF16(before[layer].q, block.q),
			"k": changedBF16(before[layer].k, block.k),
			"v": changedBF16(before[layer].v, block.v),
		} {
			if count == 0 {
				t.Fatalf("encoder layer %d %s did not update", layer, name)
			}
			changed += count
		}
	}
	finalNormChanged := 0
	for index, value := range generator.model.encFinalNorm {
		if value != finalNormBefore[index] {
			finalNormChanged++
		}
	}
	if finalNormChanged == 0 {
		t.Fatal("encoder final norm did not update")
	}
	t.Logf("real GSM8K encoder Muon: train %.6f -> %.6f; held-out %.6f -> %.6f; BF16 Q/K/V words changed=%d; final-norm finite difference=%g/%g", trainBefore, trainAfter, heldOutBefore, heldOutAfter, changed, analytic, finite)
}

func TestNeedleRealGSM8KTiedEmbeddingMuon(t *testing.T) {
	generator, trainPair, _ := realGSM8KTrainingPair(t, 0)
	_, heldOutPair, _ := realGSM8KTrainingPair(t, 1)
	before := append([]uint16(nil), generator.model.embed...)
	trainBefore := testcheck.Must(generator.model.Loss(trainPair))(t)
	heldOutBefore := testcheck.Must(generator.model.Loss(heldOutPair))(t)
	trainer := testcheck.Must(newConstantTrainer(generator.model, 3, 0.001, 0.9))(t)
	defer trainer.Close()
	parameters := trainer.Program().Parameters()
	if parameters[len(parameters)-1].Name != "shared.embedding" || !parameters[len(parameters)-1].Trainable {
		t.Fatalf("compiled embedding parameter=%+v", parameters[len(parameters)-1])
	}
	probe := trainingStep{pair: trainPair}
	testcheck.NoError(t, trainer.forward(&probe))
	testcheck.NoError(t, trainer.backward(&probe))
	if norm := gradientL2(probe.embeddingGradient); norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
		t.Fatalf("embedding gradient norm=%g", norm)
	}
	analytic, finite := verifyBF16GradientRadius(t, generator.model, trainPair, generator.model.embed, probe.embeddingGradient, 4)
	trajectory := make([]float64, 3)
	for step := range trajectory {
		trajectory[step] = testcheck.Must(trainer.Step(trainPair))(t)
	}
	trainAfter := testcheck.Must(generator.model.Loss(trainPair))(t)
	heldOutAfter := testcheck.Must(generator.model.Loss(heldOutPair))(t)
	if !(trajectory[1] < trajectory[0] && trajectory[2] < trajectory[1] && trainAfter < trajectory[2]) ||
		math.IsNaN(heldOutAfter) || math.IsInf(heldOutAfter, 0) || heldOutAfter <= 0 {
		t.Fatalf("embedding result train %.6f -> %v -> %.6f held-out %.6f -> %.6f", trainBefore, trajectory, trainAfter, heldOutBefore, heldOutAfter)
	}
	changed := changedBF16(before, generator.model.embed)
	changedTokenRows := func(tokens []int) int {
		seen := make(map[int]bool)
		count := 0
		for _, token := range tokens {
			if seen[token] {
				continue
			}
			seen[token] = true
			start := token * generator.model.Dims.DModel
			count += changedBF16(before[start:start+generator.model.Dims.DModel], generator.model.embed[start:start+generator.model.Dims.DModel])
		}
		return count
	}
	sourceChanged := changedTokenRows(trainPair.Source)
	decoderChanged := changedTokenRows(trainPair.DecoderInput)
	if changed == 0 || sourceChanged == 0 || decoderChanged == 0 {
		t.Fatalf("tied embedding did not update total=%d source=%d decoder=%d", changed, sourceChanged, decoderChanged)
	}
	t.Logf("real GSM8K tied-embedding Muon: train %.6f -> %.6f; held-out %.6f -> %.6f; BF16 words changed=%d source-token=%d decoder-token=%d; finite difference=%g/%g", trainBefore, trainAfter, heldOutBefore, heldOutAfter, changed, sourceChanged, decoderChanged, analytic, finite)
}

func TestNeedleRealGSM8KCorpusTraining(t *testing.T) {
	const trainRecords, heldOutRecords, epochs = 4, 4, 2
	var generator *Generator
	trainPairs := make([]TrainingPair, trainRecords)
	heldOutPairs := make([]TrainingPair, heldOutRecords)
	for ordinal := range trainRecords + heldOutRecords {
		loaded, pair, _ := realGSM8KTrainingPair(t, ordinal)
		if generator == nil {
			generator = loaded
		}
		if ordinal < trainRecords {
			trainPairs[ordinal] = pair
		} else {
			heldOutPairs[ordinal-trainRecords] = pair
		}
	}
	meanLoss := func(pairs []TrainingPair) float64 {
		var sum float64
		for _, pair := range pairs {
			loss := testcheck.Must(generator.model.Loss(pair))(t)
			sum += loss
		}
		return sum / float64(len(pairs))
	}
	trainBefore := meanLoss(trainPairs)
	heldOutBefore := meanLoss(heldOutPairs)
	steps := trainRecords * epochs
	trainer := testcheck.Must(newConstantTrainer(generator.model, steps, 0.001, 0.9))(t)
	defer trainer.Close()
	trajectory := make([]float64, 0, steps)
	for range epochs {
		for _, pair := range trainPairs {
			loss := testcheck.Must(trainer.Step(pair))(t)
			trajectory = append(trajectory, loss)
		}
	}
	trainAfter := meanLoss(trainPairs)
	heldOutAfter := meanLoss(heldOutPairs)
	if !(trainAfter < trainBefore) || math.IsNaN(heldOutAfter) || math.IsInf(heldOutAfter, 0) || heldOutAfter <= 0 {
		t.Fatalf("corpus result train %.6f -> %.6f held-out %.6f -> %.6f trajectory=%v", trainBefore, trainAfter, heldOutBefore, heldOutAfter, trajectory)
	}
	t.Logf("real GSM8K fixed split: train_records=%d held_out_records=%d epochs=%d train %.6f -> %.6f held-out %.6f -> %.6f trajectory=%v", trainRecords, heldOutRecords, epochs, trainBefore, trainAfter, heldOutBefore, heldOutAfter, trajectory)
}

func gradientL2(values []float32) float64 {
	var sum float64
	for _, value := range values {
		sum += float64(value) * float64(value)
	}
	return math.Sqrt(sum)
}

func changedBF16(before, after []uint16) int {
	changed := 0
	for index, word := range after {
		if word != before[index] {
			changed++
		}
	}
	return changed
}

func verifyBF16GradientRadius(t *testing.T, model *Model, pair TrainingPair, weights []uint16, gradient []float32, radius uint16) (float64, float64) {
	t.Helper()
	index := strongestFiniteGradient(gradient)
	if index < 0 {
		t.Fatal("finite BF16 gradient absent")
	}
	original := weights[index]
	if original <= radius || original >= 0xff7f-radius {
		t.Fatalf("BF16 gradient probe[%d] has unusable word %#x", index, original)
	}
	firstWord, secondWord := original-radius, original+radius
	firstValue := float64(math.Float32frombits(uint32(firstWord) << 16))
	secondValue := float64(math.Float32frombits(uint32(secondWord) << 16))
	weights[index] = firstWord
	firstLoss := testcheck.Must(model.Loss(pair))(t)
	weights[index] = secondWord
	secondLoss := testcheck.Must(model.Loss(pair))(t)
	weights[index] = original
	finite := (secondLoss - firstLoss) / (secondValue - firstValue)
	analytic := float64(gradient[index])
	verifyGradientClose(t, index, analytic, finite, 0.15)
	return analytic, finite
}

func verifyFloat32Gradient(t *testing.T, model *Model, pair TrainingPair, weights, gradient []float32) (float64, float64) {
	t.Helper()
	index := strongestFiniteGradient(gradient)
	if index < 0 {
		t.Fatal("finite float32 gradient absent")
	}
	original := weights[index]
	const epsilon = float32(1e-3)
	weights[index] = original + epsilon
	plus := testcheck.Must(model.Loss(pair))(t)
	weights[index] = original - epsilon
	minus := testcheck.Must(model.Loss(pair))(t)
	weights[index] = original
	finite := (plus - minus) / (2 * float64(epsilon))
	analytic := float64(gradient[index])
	verifyGradientClose(t, index, analytic, finite, 0.04)
	return analytic, finite
}

func strongestFiniteGradient(gradient []float32) int {
	index := -1
	for candidate, value := range gradient {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			continue
		}
		if index < 0 || math.Abs(float64(value)) > math.Abs(float64(gradient[index])) {
			index = candidate
		}
	}
	return index
}

func verifyGradientClose(t *testing.T, index int, analytic, finite, relativeLimit float64) {
	t.Helper()
	delta := math.Abs(analytic - finite)
	limit := relativeLimit*max(math.Abs(analytic), math.Abs(finite)) + 1e-5
	if delta > limit {
		t.Fatalf("gradient[%d] analytic=%g finite_difference=%g delta=%g limit=%g", index, analytic, finite, delta, limit)
	}
}

// newConstantTrainer is NewTrainer under a constant learning rate for steps.
func newConstantTrainer(model *Model, steps int, baseLR, momentum float64) (*Trainer, error) {
	return NewTrainer(model, optimizer.Config{BaseLearningRate: baseLR, Momentum: momentum, Steps: steps, Schedule: optimizer.ScheduleConstant})
}
