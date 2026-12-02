package seq2seq

import (
	"math"
	"testing"

	"overgo/internal/hostmath"
	"overgo/internal/modelrecipetest"
	"overgo/internal/recipe"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/textgeneration"
	"overgo/internal/tokenizer"
)

func generateThroughRecipe(t testing.TB, generator *Generator, request textgeneration.Request) (string, error) {
	t.Helper()
	fixture := modelrecipetest.NewCapability(t, "seq2seq-model", recipe.TaskSeq2Seq)
	testcheck.NoError(t, RegisterRuntime(fixture.Runtime, fixture.Model, generator))
	result, err := fixture.ExecuteScalar("seq2seq/runtime", request)
	if err != nil {
		return "", err
	}
	return modelrecipetest.Output[string](t, result, fixture.Program.Definition().Outputs[0].Name), nil
}

// TestGenerateAnswersWhatTheRecipeStagesAnswer holds the generator's direct
// generation to the text the recipe's three stages select for the same request.
func TestGenerateAnswersWhatTheRecipeStagesAnswer(t *testing.T) {
	const text, bound = "cab", 6
	model := tinyModel()
	pieces := make([]tokenizer.UnigramPiece, model.Dims.Vocab)
	for index := range pieces {
		pieces[index] = tokenizer.UnigramPiece{Piece: string(rune('a' + index))}
	}
	pieces[0].Piece = "▁"
	table := testcheck.Must(tokenizer.NewUnigram(pieces, 0))(t)
	model.Dims.EOSToken = model.Dims.Vocab - 1
	generator := &Generator{model: model, tokenizer: table}
	request := textgeneration.Request{Text: text, MaxTokens: bound}
	direct := testcheck.Must(generator.Generate(request))(t)
	staged := testcheck.Must(generateThroughRecipe(t, generator, request))(t)
	if direct != staged || direct == "" {
		t.Fatalf("direct generation %q, recipe stages %q", direct, staged)
	}
	if _, err := generator.Generate(textgeneration.Request{Text: text}); err == nil {
		t.Fatal("a request with no token bound was answered")
	}
}

// TestGeneratorReportsTheTokensItsSelectionDecoded runs a tiny generator
// through the recipe's three stages and holds the count it reports to the
// tokens its select stage decoded, the count a measured attempt records
// against that stage's wall. The tiny model's greedy token is always its
// start token, so a selection runs to the request's bound unless that token
// ends it: the generator reports the bound's worth of tokens, then none
// under the same bound, each the count of its last selection.
func TestGeneratorReportsTheTokensItsSelectionDecoded(t *testing.T) {
	const text, bound = "cab", 6
	model := tinyModel()
	pieces := make([]tokenizer.UnigramPiece, model.Dims.Vocab)
	for index := range pieces {
		pieces[index] = tokenizer.UnigramPiece{Piece: string(rune('a' + index))}
	}
	pieces[0].Piece = "▁"
	table := testcheck.Must(tokenizer.NewUnigram(pieces, 0))(t)
	source := testcheck.Must(table.Encode(text))(t)
	generator := &Generator{model: model, tokenizer: table}
	for _, test := range []struct{ end, tokens int }{{end: model.Dims.Vocab - 1, tokens: bound}, {end: model.Dims.StartToken}} {
		model.Dims.EOSToken = test.end
		selected := testcheck.Must(executeGenerationStages(model, source, bound))(t)
		output := testcheck.Must(generateThroughRecipe(t, generator, textgeneration.Request{Text: text, MaxTokens: bound}))(t)
		if len(selected) != test.tokens || output != table.Decode(selected) || generator.OutputTokens() != uint64(test.tokens) {
			t.Fatalf("ending on token %d the generator reports %d tokens for %q; want the %d its selection decoded (%v, %q)",
				test.end, generator.OutputTokens(), output, test.tokens, selected, table.Decode(selected))
		}
	}
}

// tinyModel is a deterministic encoder-decoder of one encoder and two
// decoder layers over an eight-token vocabulary.
func tinyModel() *Model {
	dims := Dims{
		Vocab: 8, DModel: 4, Heads: 2, KVHeads: 1, HeadDim: 2, EncoderLayers: 1, DecoderLayers: 2,
		RopeTheta: 10000, RMSEps: 1e-6, StartToken: 1, EOSToken: 1,
	}
	var drawn int
	matrix := func(count int) []uint16 {
		values := make([]uint16, count)
		for index := range values {
			drawn++
			values[index] = dtype.Float32ToBF16(float32(math.Sin(float64(drawn))) / 2)
		}
		return values
	}
	ones := func(count int) []float32 {
		values := make([]float32, count)
		for index := range values {
			values[index] = 1
		}
		return values
	}
	qWidth, kvWidth := dims.Heads*dims.HeadDim, dims.KVHeads*dims.HeadDim
	block := func() attnBlock {
		return attnBlock{
			inNorm: ones(dims.DModel), q: matrix(qWidth * dims.DModel), k: matrix(kvWidth * dims.DModel),
			v: matrix(kvWidth * dims.DModel), o: matrix(dims.DModel * qWidth),
			qNorm: ones(dims.HeadDim), kNorm: ones(dims.HeadDim), gate: sigmoid(0),
		}
	}
	model := &Model{
		Dims: dims, embed: matrix(dims.Vocab * dims.DModel),
		encFinalNorm: ones(dims.DModel), decFinalNorm: ones(dims.DModel),
		invFreq:    hostmath.RopeInvFreq(dims.RopeTheta, dims.HeadDim),
		embedScale: float32(math.Sqrt(float64(dims.DModel))), scoreScale: float32(1 / math.Sqrt(float64(dims.HeadDim))),
	}
	for range dims.EncoderLayers {
		model.encoder = append(model.encoder, block())
	}
	for range dims.DecoderLayers {
		model.decoderSelf = append(model.decoderSelf, block())
		model.decoderCross = append(model.decoderCross, block())
	}
	return model
}
