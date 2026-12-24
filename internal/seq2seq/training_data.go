package seq2seq

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/hostmath"
	"overgo/internal/optimizer"
	"overgo/internal/tensor/dtype"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
)

// TrainingPair is one encoder input and shifted decoder target.
type TrainingPair struct {
	Source       []int
	DecoderInput []int
	Targets      []int
}

// TrainingPair tokenizes one typed paired-text example with model-owned IDs.
func (g *Generator) TrainingPair(example trainingdata.Example) (TrainingPair, error) {
	if g == nil || g.model == nil || g.tokenizer == nil {
		return TrainingPair{}, errors.New("seq2seq: generator is unavailable")
	}
	input, target, err := trainingdata.TextPair(example)
	if err != nil {
		return TrainingPair{}, err
	}
	source, _, err := g.source(input, false)
	if err != nil {
		return TrainingPair{}, fmt.Errorf("seq2seq: tokenize training input: %w", err)
	}
	answer, err := g.segment(target)
	if err != nil {
		return TrainingPair{}, fmt.Errorf("seq2seq: tokenize training target: %w", err)
	}
	if len(source) == 0 || len(answer) == 0 {
		return TrainingPair{}, errors.New("seq2seq: training pair tokenized empty")
	}
	decoder := make([]int, len(answer)+1)
	labels := make([]int, len(answer)+1)
	decoder[0] = g.model.Dims.StartToken
	copy(decoder[1:], answer)
	copy(labels, answer)
	labels[len(answer)] = g.model.Dims.EOSToken
	return TrainingPair{Source: source, DecoderInput: decoder, Targets: labels}, nil
}

// Loss evaluates one teacher-forced pair through shared cross-entropy.
func (m *Model) Loss(pair TrainingPair) (float64, error) {
	if m == nil || len(pair.Source) == 0 || len(pair.DecoderInput) == 0 || len(pair.DecoderInput) != len(pair.Targets) {
		return 0, errors.New("seq2seq: invalid training pair")
	}
	for _, target := range pair.Targets {
		if target < 0 || target >= m.Dims.Vocab {
			return 0, fmt.Errorf("seq2seq: training target %d outside vocab %d", target, m.Dims.Vocab)
		}
	}
	memory, err := m.Encode(pair.Source)
	if err != nil {
		return 0, err
	}
	logits, err := m.DecodeFull(memory, len(pair.Source), pair.DecoderInput)
	if err != nil {
		return 0, err
	}
	gradients := make([]float32, len(logits))
	return hostmath.SoftmaxCrossEntropy(gradients, logits, pair.Targets, len(pair.Targets), m.Dims.Vocab), nil
}

const (
	trainingForward  = "seq2seq-forward"
	trainingBackward = "decoder-boundary-backward"
	trainingMuon     = "muon"
)

// Trainer expands Needle training inward from the decoder output boundary.
type Trainer struct {
	model     *Model
	layout    trainingLayout
	bindings  []trainingParameterBinding
	plan      optimizer.Plan
	program   trainingprogram.TrainingProgram
	execution trainingprogram.Execution[trainingStep]
	weights   []float32
	gradients []float32
	optimizer optimizer.Stepper
	// gradientL2 is the norm of the gradient the latest step applied.
	gradientL2 float64
}

// TrainableParameterCount is how many parameters a trainer of m steps.
func (m *Model) TrainableParameterCount() int { return newTrainingLayout(m).count }

// NewTrainer binds every declared model parameter to compiled execution and
// the shared Muon stepper under config.
func NewTrainer(model *Model, config optimizer.Config) (*Trainer, error) {
	if model == nil {
		return nil, errors.New("seq2seq: invalid trainer")
	}
	layout := newTrainingLayout(model)
	bindings := trainingParameterBindings(model, layout)
	groups := make([]optimizer.GroupSpec, len(bindings))
	parameters := make([]trainingprogram.ParameterSpec, len(bindings))
	for index, binding := range bindings {
		groups[index] = optimizer.GroupSpec{Name: binding.name, Start: binding.span.start, End: binding.span.end, Rows: binding.rows, Cols: binding.cols}
		parameters[index] = trainingprogram.ParameterSpec{Name: binding.name, Rows: binding.rows, Cols: binding.cols, Trainable: true}
	}
	plan, err := optimizer.CompilePlan(layout.count, groups)
	if err != nil {
		return nil, err
	}
	program, err := trainingprogram.CompileTrainingProgram(trainingprogram.ProgramSpec{
		Objective: trainingprogram.ObjectiveTokenPrediction,
		Operators: []trainingprogram.OperatorSpec{
			{ID: trainingForward, Phase: trainingprogram.PhaseForward},
			{ID: trainingBackward, Phase: trainingprogram.PhaseBackward},
			{ID: trainingMuon, Phase: trainingprogram.PhaseOptimize},
		},
		Parameters: parameters,
		Optimizer:  plan,
	})
	if err != nil {
		return nil, err
	}
	weights := make([]float32, layout.count)
	for _, binding := range bindings {
		binding.load(weights)
	}
	gradients := make([]float32, layout.count)
	muon, err := optimizer.NewStepper(weights, gradients, plan, config)
	if err != nil {
		return nil, err
	}
	trainer := &Trainer{
		model: model, layout: layout, bindings: bindings, plan: plan, program: program,
		weights: weights, gradients: gradients, optimizer: muon,
	}
	execution, err := trainingprogram.Bind(program, []trainingprogram.Binding[trainingStep]{
		{Operator: trainingForward, Execute: trainer.forward},
		{Operator: trainingBackward, Execute: trainer.backward},
		{Operator: trainingMuon, Execute: trainer.optimize},
	})
	if err != nil {
		return nil, errors.Join(err, muon.Close())
	}
	trainer.execution = execution
	return trainer, nil
}

type trainingStep struct {
	pair                           TrainingPair
	memory, hidden, normed, logits []float32
	encoderTrace                   encoderTrainingTrace
	trace                          decoderTrainingTrace
	gradient                       []float32
	// decoder is each decoder layer's attention gradient, by layer.
	decoder              []decoderLayerGradient
	decoderInputGradient []float32
	memoryGradient       []float32
	encoderInputGradient []float32
	embeddingGradient    []float32
	loss                 float64
}

type decoderLayerGradient struct{ self, cross attentionCoreGradient }

type parameterSpan struct{ start, end int }

// of is the span's part of a parameter-sized vector.
func (s parameterSpan) of(values []float32) []float32 { return values[s.start:s.end] }

type attentionParameterLayout struct {
	rawGate, output, inputNorm parameterSpan
	qNorm, kNorm               parameterSpan
	q, k, v                    parameterSpan
}

type decoderLayerParameterLayout struct{ self, cross attentionParameterLayout }

type trainingLayout struct {
	finalNorm        parameterSpan
	decoder          []decoderLayerParameterLayout
	encoderFinalNorm parameterSpan
	encoder          []attentionParameterLayout
	embedding        parameterSpan
	count            int
}

type trainingParameterBinding struct {
	name           string
	span           parameterSpan
	rows, cols     int
	f32            []float32
	bf16           []uint16
	scalar, folded *float32
}

func (b trainingParameterBinding) load(dst []float32) {
	values := dst[b.span.start:b.span.end]
	switch {
	case b.scalar != nil:
		values[0] = *b.scalar
	case b.f32 != nil:
		copy(values, b.f32)
	default:
		copyBF16ToFloat32(values, b.bf16)
	}
}

func (b trainingParameterBinding) publish(src []float32) {
	values := src[b.span.start:b.span.end]
	switch {
	case b.scalar != nil:
		*b.scalar = values[0]
		if b.folded != nil {
			*b.folded = sigmoid(values[0])
		}
	case b.f32 != nil:
		copy(b.f32, values)
	default:
		copyFloat32ToBF16(b.bf16, values)
	}
}

func trainingParameterBindings(model *Model, layout trainingLayout) []trainingParameterBinding {
	d := model.Dims.DModel
	bindings := []trainingParameterBinding{
		{name: "decoder.final_norm", span: layout.finalNorm, rows: d, cols: 1, f32: model.decFinalNorm},
		{name: "encoder.final_norm", span: layout.encoderFinalNorm, rows: d, cols: 1, f32: model.encFinalNorm},
		{name: "shared.embedding", span: layout.embedding, rows: model.Dims.Vocab, cols: d, bf16: model.embed},
	}
	for layer, block := range layout.decoder {
		name := fmt.Sprintf("decoder.layer%d.", layer)
		if layer == len(layout.decoder)-1 {
			name = "decoder.final_"
		}
		bindings = appendAttentionParameterBindings(bindings, name+"self", block.self, &model.decoderSelf[layer], model.Dims)
		bindings = appendAttentionParameterBindings(bindings, name+"cross", block.cross, &model.decoderCross[layer], model.Dims)
	}
	for layer, block := range layout.encoder {
		bindings = appendAttentionParameterBindings(bindings, fmt.Sprintf("encoder.layer%d.self", layer), block, &model.encoder[layer], model.Dims)
	}
	// The optimizer's groups run in the order of the parameter vector.
	slices.SortFunc(bindings, func(a, b trainingParameterBinding) int { return a.span.start - b.span.start })
	return bindings
}

func appendAttentionParameterBindings(
	dst []trainingParameterBinding, name string, layout attentionParameterLayout, block *attnBlock, dims Dims,
) []trainingParameterBinding {
	d, qWidth, kvWidth := dims.DModel, dims.Heads*dims.HeadDim, dims.KVHeads*dims.HeadDim
	return append(dst,
		trainingParameterBinding{name: name + ".raw_gate", span: layout.rawGate, rows: 1, cols: 1, scalar: &block.rawGate, folded: &block.gate},
		trainingParameterBinding{name: name + ".output", span: layout.output, rows: d, cols: qWidth, bf16: block.o},
		trainingParameterBinding{name: name + ".input_norm", span: layout.inputNorm, rows: d, cols: 1, f32: block.inNorm},
		trainingParameterBinding{name: name + ".q_norm", span: layout.qNorm, rows: len(block.qNorm), cols: 1, f32: block.qNorm},
		trainingParameterBinding{name: name + ".k_norm", span: layout.kNorm, rows: len(block.kNorm), cols: 1, f32: block.kNorm},
		trainingParameterBinding{name: name + ".q", span: layout.q, rows: qWidth, cols: d, bf16: block.q},
		trainingParameterBinding{name: name + ".k", span: layout.k, rows: kvWidth, cols: d, bf16: block.k},
		trainingParameterBinding{name: name + ".v", span: layout.v, rows: kvWidth, cols: d, bf16: block.v},
	)
}

func nextParameter(cursor *int, size int) parameterSpan {
	span := parameterSpan{start: *cursor, end: *cursor + size}
	*cursor = span.end
	return span
}

func nextAttentionLayout(cursor *int, dims Dims) attentionParameterLayout {
	d, qWidth, kvWidth := dims.DModel, dims.Heads*dims.HeadDim, dims.KVHeads*dims.HeadDim
	return attentionParameterLayout{
		rawGate: nextParameter(cursor, 1), output: nextParameter(cursor, d*qWidth),
		inputNorm: nextParameter(cursor, d), qNorm: nextParameter(cursor, dims.HeadDim), kNorm: nextParameter(cursor, dims.HeadDim),
		q: nextParameter(cursor, qWidth*d), k: nextParameter(cursor, kvWidth*d), v: nextParameter(cursor, kvWidth*d),
	}
}

// newTrainingLayout places every trained parameter in one vector. The vector
// keeps the order training grew in, so the optimizer's groups stay where
// they were: the two decoder layers nearest the output first, cross before
// self, then the earlier layers from the input side, self before cross.
func newTrainingLayout(model *Model) trainingLayout {
	dims := model.Dims
	cursor := 0
	layout := trainingLayout{
		finalNorm: nextParameter(&cursor, dims.DModel),
		decoder:   make([]decoderLayerParameterLayout, dims.DecoderLayers),
		encoder:   make([]attentionParameterLayout, dims.EncoderLayers),
	}
	earlier := max(dims.DecoderLayers-2, 0)
	for layer := dims.DecoderLayers - 1; layer >= earlier; layer-- {
		layout.decoder[layer].cross = nextAttentionLayout(&cursor, dims)
		layout.decoder[layer].self = nextAttentionLayout(&cursor, dims)
	}
	for layer := range earlier {
		layout.decoder[layer].self = nextAttentionLayout(&cursor, dims)
		layout.decoder[layer].cross = nextAttentionLayout(&cursor, dims)
	}
	layout.encoderFinalNorm = nextParameter(&cursor, dims.DModel)
	for layer := range layout.encoder {
		layout.encoder[layer] = nextAttentionLayout(&cursor, dims)
	}
	layout.embedding = nextParameter(&cursor, dims.Vocab*dims.DModel)
	layout.count = cursor
	return layout
}

func copyBF16ToFloat32(dst []float32, src []uint16) {
	for index, word := range src {
		dst[index] = dtype.BF16ToFloat32(word)
	}
}

func (t *Trainer) Program() trainingprogram.TrainingProgram { return t.program }

// GradientL2 is the norm of the gradient the latest step applied.
func (t *Trainer) GradientL2() float64 { return t.gradientL2 }

// Snapshot copies the optimizer state the next step continues from.
func (t *Trainer) Snapshot() optimizer.State { return t.optimizer.Snapshot() }

// SaveWeights writes the trained parameters, one tensor per plan group at its
// [rows, cols], so a checkpoint carries exactly what the optimizer steps.
func (t *Trainer) SaveWeights(path string) error {
	return optimizer.SavePlanWeights(path, t.plan, t.weights)
}

func (t *Trainer) Close() error {
	if t == nil || t.optimizer == nil {
		return nil
	}
	return t.optimizer.Close()
}

// Step executes the compiled forward/backward/optimize sequence once.
func (t *Trainer) Step(pair TrainingPair) (float64, error) {
	if t == nil || t.optimizer == nil {
		return 0, errors.New("seq2seq: trainer unavailable")
	}
	state := trainingStep{pair: pair}
	if err := t.execution.Run(&state); err != nil {
		return 0, err
	}
	return state.loss, nil
}

func (t *Trainer) forward(state *trainingStep) error {
	if len(state.pair.Source) == 0 || len(state.pair.DecoderInput) == 0 || len(state.pair.DecoderInput) != len(state.pair.Targets) {
		return errors.New("invalid training pair")
	}
	var err error
	state.memory, err = t.model.encodeTrace(state.pair.Source, &state.encoderTrace)
	if err != nil {
		return err
	}
	state.hidden, err = t.model.decodeHiddenFullTrace(state.memory, len(state.pair.Source), state.pair.DecoderInput, &state.trace)
	if err != nil {
		return err
	}
	rows, d, vocab := len(state.pair.Targets), t.model.Dims.DModel, t.model.Dims.Vocab
	state.normed = make([]float32, rows*d)
	state.logits = make([]float32, rows*vocab)
	hostmath.RMSNormInto(state.normed, state.hidden, t.model.decFinalNorm, rows, d, t.model.Dims.RMSEps)
	hostmath.LinearBF16(state.logits, state.normed, t.model.embed, rows, d, vocab)
	return nil
}

func (t *Trainer) backward(state *trainingStep) error {
	rows, d, vocab := len(state.pair.Targets), t.model.Dims.DModel, t.model.Dims.Vocab
	for _, target := range state.pair.Targets {
		if target < 0 || target >= vocab {
			return fmt.Errorf("training target %d outside vocab %d", target, vocab)
		}
	}
	dLogits := make([]float32, len(state.logits))
	state.loss = hostmath.SoftmaxCrossEntropy(dLogits, state.logits, state.pair.Targets, rows, vocab)
	state.gradient = make([]float32, len(t.gradients))
	state.embeddingGradient = t.layout.embedding.of(state.gradient)
	hostmath.LinearBackward(nil, state.embeddingGradient, nil, state.normed, nil, dLogits, rows, d, vocab, false)
	dNormed := make([]float32, len(state.normed))
	hostmath.LinearBF16BackwardInput(dNormed, dLogits, t.model.embed, rows, d, vocab)
	dHidden := make([]float32, len(state.hidden))
	hostmath.RMSNormBackward(
		dHidden, t.layout.finalNorm.of(state.gradient),
		state.hidden, t.model.decFinalNorm, dNormed, rows, d, t.model.Dims.RMSEps, false,
	)
	return t.backwardDecoder(state, dHidden)
}

// backwardDecoder walks the decoder from its output inward, cross attention
// then self attention in each layer, and hands what the layers passed to the
// encoder memory on to the encoder.
func (t *Trainer) backwardDecoder(state *trainingStep, gradient []float32) error {
	rows := len(state.pair.Targets)
	state.decoder = make([]decoderLayerGradient, len(t.layout.decoder))
	for layer := len(t.layout.decoder) - 1; layer >= 0; layer-- {
		layout, trace, kept := t.layout.decoder[layer], &state.trace.layers[layer], &state.decoder[layer]
		cross, err := t.backwardAttention(state, layout.cross, &trace.cross, &t.model.decoderCross[layer], gradient, rows, decoderCrossAttention)
		if err != nil {
			return err
		}
		if err := accumulateGradient(&state.memoryGradient, cross.source); err != nil {
			return err
		}
		self, err := t.backwardAttention(state, layout.self, &trace.self, &t.model.decoderSelf[layer], cross.input, rows, decoderSelfAttention)
		if err != nil {
			return err
		}
		kept.cross, kept.self = cross.core, self.core
		gradient = self.input
	}
	state.decoderInputGradient = gradient
	return t.backwardEncoder(state)
}

// attentionKind is what a gated attention block attends over.
type attentionKind int

const (
	// encoderSelfAttention reads its own rows in both directions.
	encoderSelfAttention attentionKind = iota
	// decoderSelfAttention reads its own rows causally.
	decoderSelfAttention
	// decoderCrossAttention reads the encoder memory.
	decoderCrossAttention
)

type attentionCoreGradient struct {
	rawGate         float32
	output, q, k, v []float32
}

type attentionGradient struct {
	core                                   attentionCoreGradient
	input, source, inputNorm, qNorm, kNorm []float32
	q, k, v                                []float32
}

// backwardAttention carries gradient back through one gated attention block
// and writes the block's parameter gradients at layout. The result's input
// is the gradient of the block's input, its source that of the encoder
// memory a cross block read.
func (t *Trainer) backwardAttention(
	state *trainingStep, layout attentionParameterLayout, trace *attentionTrainingTrace, block *attnBlock,
	gradient []float32, rows int, kind attentionKind,
) (attentionGradient, error) {
	dims := t.model.Dims
	core, err := backwardAttentionCore(trace, block, gradient, rows, dims, kind)
	if err != nil {
		return attentionGradient{}, err
	}
	var result attentionGradient
	if kind == decoderCrossAttention {
		result, err = backwardCrossAttentionProjections(trace, block, core, gradient, rows, dims, t.model.scoreScale)
	} else {
		result, err = backwardSelfAttentionProjections(trace, block, core, gradient, rows, dims, t.model.scoreScale, t.model.invFreq)
	}
	if err != nil {
		return attentionGradient{}, err
	}
	result.core = core
	state.gradient[layout.rawGate.start] = core.rawGate
	copy(layout.output.of(state.gradient), core.output)
	copy(layout.inputNorm.of(state.gradient), result.inputNorm)
	copy(layout.qNorm.of(state.gradient), result.qNorm)
	copy(layout.kNorm.of(state.gradient), result.kNorm)
	copy(layout.q.of(state.gradient), result.q)
	copy(layout.k.of(state.gradient), result.k)
	copy(layout.v.of(state.gradient), result.v)
	return result, nil
}

func backwardAttentionCore(
	trace *attentionTrainingTrace, block *attnBlock, dOutput []float32, rows int, dims Dims, kind attentionKind,
) (attentionCoreGradient, error) {
	if len(dOutput) != rows*dims.DModel || len(trace.projected) != len(dOutput) || len(trace.attention) != rows*dims.Heads*dims.HeadDim {
		return attentionCoreGradient{}, errors.New("seq2seq: attention core trace differs")
	}
	var gateGradient float64
	for index, gradient := range dOutput {
		gateGradient += float64(gradient) * float64(trace.projected[index])
	}
	result := attentionCoreGradient{rawGate: float32(gateGradient) * block.gate * (1 - block.gate)}
	dProjected := make([]float32, len(dOutput))
	for index, gradient := range dOutput {
		dProjected[index] = block.gate * gradient
	}
	result.output = make([]float32, len(block.o))
	hostmath.LinearBackward(nil, result.output, nil, trace.attention, nil, dProjected, rows, dims.Heads*dims.HeadDim, dims.DModel, false)
	dAttention := make([]float32, len(trace.attention))
	hostmath.LinearBF16BackwardInput(dAttention, dProjected, block.o, rows, dims.Heads*dims.HeadDim, dims.DModel)
	result.q = make([]float32, len(trace.q))
	result.k = make([]float32, len(trace.k))
	result.v = make([]float32, len(trace.v))
	if kind == decoderSelfAttention {
		hostmath.CausalAttentionBackward(result.q, result.k, result.v, trace.q, trace.k, trace.v, dAttention, rows, dims.Heads, dims.KVHeads, dims.HeadDim)
		return result, nil
	}
	hostmath.ScaledMaskedBidirectionalAttentionBackward(
		result.q, result.k, result.v, trace.q, trace.k, trace.v, dAttention,
		rows, len(trace.k)/(dims.KVHeads*dims.HeadDim), dims.Heads, dims.KVHeads, dims.HeadDim, 1, nil,
	)
	return result, nil
}

func backwardCrossAttentionProjections(
	trace *attentionTrainingTrace, block *attnBlock, core attentionCoreGradient,
	residualGradient []float32, rows int, dims Dims, scoreScale float32,
) (attentionGradient, error) {
	memRows := len(trace.source) / dims.DModel
	qWidth := dims.Heads * dims.HeadDim
	kvWidth := dims.KVHeads * dims.HeadDim
	if len(trace.input) != rows*dims.DModel || len(trace.normed) != rows*dims.DModel ||
		len(trace.qRaw) != rows*qWidth || memRows == 0 || len(trace.kRaw) != memRows*kvWidth {
		return attentionGradient{}, errors.New("seq2seq: cross-attention projection trace differs")
	}
	result := attentionGradient{
		inputNorm: make([]float32, dims.DModel), qNorm: make([]float32, dims.HeadDim), kNorm: make([]float32, dims.HeadDim),
		q: make([]float32, len(block.q)), k: make([]float32, len(block.k)), v: make([]float32, len(block.v)),
	}
	dQNorm := make([]float32, len(core.q))
	for index, value := range core.q {
		dQNorm[index] = value * scoreScale
	}
	dQRaw := make([]float32, len(dQNorm))
	hostmath.RMSNormBackward(
		dQRaw, result.qNorm, trace.qRaw, block.qNorm, dQNorm,
		rows*dims.Heads, dims.HeadDim, dims.RMSEps, false,
	)
	hostmath.LinearBackward(nil, result.q, nil, trace.normed, nil, dQRaw, rows, dims.DModel, qWidth, false)
	dCrossNormed := make([]float32, len(trace.normed))
	hostmath.LinearBF16BackwardInput(dCrossNormed, dQRaw, block.q, rows, dims.DModel, qWidth)
	result.input = make([]float32, len(dCrossNormed))
	hostmath.RMSNormBackward(
		result.input, result.inputNorm, trace.input, block.inNorm, dCrossNormed,
		rows, dims.DModel, dims.RMSEps, false,
	)
	for index, value := range residualGradient {
		result.input[index] += value
	}
	dKRaw := make([]float32, len(core.k))
	hostmath.RMSNormBackward(
		dKRaw, result.kNorm, trace.kRaw, block.kNorm, core.k,
		memRows*dims.KVHeads, dims.HeadDim, dims.RMSEps, false,
	)
	hostmath.LinearBackward(nil, result.k, nil, trace.source, nil, dKRaw, memRows, dims.DModel, kvWidth, false)
	hostmath.LinearBackward(nil, result.v, nil, trace.source, nil, core.v, memRows, dims.DModel, kvWidth, false)
	result.source = make([]float32, len(trace.source))
	sourceScratch := make([]float32, len(trace.source))
	hostmath.LinearBF16BackwardInput(result.source, dKRaw, block.k, memRows, dims.DModel, kvWidth)
	hostmath.LinearBF16BackwardInput(sourceScratch, core.v, block.v, memRows, dims.DModel, kvWidth)
	for index, value := range sourceScratch {
		result.source[index] += value
	}
	return result, nil
}

func accumulateGradient(dst *[]float32, src []float32) error {
	if len(src) == 0 {
		return errors.New("seq2seq: empty accumulated gradient")
	}
	if len(*dst) == 0 {
		*dst = append([]float32(nil), src...)
		return nil
	}
	if len(*dst) != len(src) {
		return errors.New("seq2seq: accumulated gradient geometry differs")
	}
	for index, value := range src {
		(*dst)[index] += value
	}
	return nil
}

func backwardSelfAttentionProjections(
	trace *attentionTrainingTrace, block *attnBlock, core attentionCoreGradient,
	residualGradient []float32, rows int, dims Dims, scoreScale float32, invFreq []float64,
) (attentionGradient, error) {
	qWidth := dims.Heads * dims.HeadDim
	kvWidth := dims.KVHeads * dims.HeadDim
	if len(trace.input) != rows*dims.DModel || len(trace.normed) != rows*dims.DModel ||
		len(trace.qRaw) != rows*qWidth || len(trace.kRaw) != rows*kvWidth {
		return attentionGradient{}, errors.New("seq2seq: self-attention projection trace differs")
	}
	result := attentionGradient{
		inputNorm: make([]float32, dims.DModel), qNorm: make([]float32, dims.HeadDim), kNorm: make([]float32, dims.HeadDim),
		q: make([]float32, len(block.q)), k: make([]float32, len(block.k)), v: make([]float32, len(block.v)),
	}
	dQNorm := append([]float32(nil), core.q...)
	for index := range dQNorm {
		dQNorm[index] *= scoreScale
	}
	for row := range rows {
		for head := range dims.Heads {
			hostmath.RotaryHalfBackward(dQNorm[(row*dims.Heads+head)*dims.HeadDim:(row*dims.Heads+head+1)*dims.HeadDim], invFreq, row)
		}
	}
	dKNorm := append([]float32(nil), core.k...)
	for row := range rows {
		for head := range dims.KVHeads {
			hostmath.RotaryHalfBackward(dKNorm[(row*dims.KVHeads+head)*dims.HeadDim:(row*dims.KVHeads+head+1)*dims.HeadDim], invFreq, row)
		}
	}
	dQRaw := make([]float32, len(dQNorm))
	dKRaw := make([]float32, len(dKNorm))
	hostmath.RMSNormBackward(
		dQRaw, result.qNorm,
		trace.qRaw, block.qNorm, dQNorm,
		rows*dims.Heads, dims.HeadDim, dims.RMSEps, false,
	)
	hostmath.RMSNormBackward(
		dKRaw, result.kNorm,
		trace.kRaw, block.kNorm, dKNorm,
		rows*dims.KVHeads, dims.HeadDim, dims.RMSEps, false,
	)
	hostmath.LinearBackward(nil, result.q, nil, trace.normed, nil, dQRaw, rows, dims.DModel, qWidth, false)
	hostmath.LinearBackward(nil, result.k, nil, trace.normed, nil, dKRaw, rows, dims.DModel, kvWidth, false)
	hostmath.LinearBackward(nil, result.v, nil, trace.normed, nil, core.v, rows, dims.DModel, kvWidth, false)
	dNormed := make([]float32, len(trace.normed))
	scratch := make([]float32, len(dNormed))
	hostmath.LinearBF16BackwardInput(dNormed, dQRaw, block.q, rows, dims.DModel, qWidth)
	hostmath.LinearBF16BackwardInput(scratch, dKRaw, block.k, rows, dims.DModel, kvWidth)
	for index, value := range scratch {
		dNormed[index] += value
	}
	hostmath.LinearBF16BackwardInput(scratch, core.v, block.v, rows, dims.DModel, kvWidth)
	for index, value := range scratch {
		dNormed[index] += value
	}
	result.input = make([]float32, len(dNormed))
	hostmath.RMSNormBackward(
		result.input, result.inputNorm,
		trace.input, block.inNorm, dNormed, rows, dims.DModel, dims.RMSEps, false,
	)
	for index, value := range residualGradient {
		result.input[index] += value
	}
	return result, nil
}

func (t *Trainer) backwardEncoder(state *trainingStep) error {
	rows, d := len(state.pair.Source), t.model.Dims.DModel
	if len(state.memoryGradient) != len(state.memory) || len(state.encoderTrace.hidden) != rows*d {
		return errors.New("seq2seq: encoder gradient trace differs")
	}
	gradient := make([]float32, len(state.encoderTrace.hidden))
	hostmath.RMSNormBackward(
		gradient, t.layout.encoderFinalNorm.of(state.gradient),
		state.encoderTrace.hidden, t.model.encFinalNorm, state.memoryGradient,
		rows, d, t.model.Dims.RMSEps, false,
	)
	for layer := len(t.layout.encoder) - 1; layer >= 0; layer-- {
		result, err := t.backwardAttention(
			state, t.layout.encoder[layer], &state.encoderTrace.layers[layer], &t.model.encoder[layer],
			gradient, rows, encoderSelfAttention,
		)
		if err != nil {
			return err
		}
		gradient = result.input
	}
	state.encoderInputGradient = gradient
	return t.backwardEmbeddings(state)
}

func (t *Trainer) backwardEmbeddings(state *trainingStep) error {
	d := t.model.Dims.DModel
	if len(state.decoderInputGradient) != len(state.pair.DecoderInput)*d ||
		len(state.encoderInputGradient) != len(state.pair.Source)*d ||
		len(state.embeddingGradient) != t.model.Dims.Vocab*d {
		return errors.New("seq2seq: embedding gradient geometry differs")
	}
	addRows := func(tokens []int, gradient []float32) {
		for row, token := range tokens {
			dst := state.embeddingGradient[token*d : (token+1)*d]
			src := gradient[row*d : (row+1)*d]
			for column, value := range src {
				dst[column] += value * t.model.embedScale
			}
		}
	}
	addRows(state.pair.DecoderInput, state.decoderInputGradient)
	addRows(state.pair.Source, state.encoderInputGradient)
	return nil
}

func (t *Trainer) optimize(state *trainingStep) error {
	if len(state.gradient) != len(t.gradients) {
		return errors.New("final-norm gradient differs from parameter plan")
	}
	copy(t.gradients, state.gradient)
	var squared float64
	for _, value := range t.gradients {
		squared += float64(value) * float64(value)
	}
	t.gradientL2 = math.Sqrt(squared)
	if err := t.optimizer.Step(); err != nil {
		return err
	}
	for _, binding := range t.bindings {
		binding.publish(t.weights)
	}
	return nil
}

func copyFloat32ToBF16(dst []uint16, src []float32) {
	for index, value := range src {
		dst[index] = dtype.Float32ToBF16(value)
	}
}
