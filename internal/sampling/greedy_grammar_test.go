package sampling

import (
	"math/rand/v2"
	"strconv"
	"testing"

	"overgo/internal/testcheck"
)

// A draw under a grammar is held to the questions it asks the grammar, over a vocabulary of a model's size.
const (
	// grammarVocabulary is the vocabulary's size, Qwen3's order of magnitude.
	grammarVocabulary = 100_000
	// grammarDraws seeds the logits' source.
	grammarDraws = 8
)

// TestAGreedyDrawUnderAGrammarCostsAboutWhatOneWithoutDoes: a greedy draw under a grammar that allows the model's
// likeliest token, as a tool call's grammar mostly does, asks the grammar about that token, not about every token of
// the vocabulary. Asking it each of them held Qwen3.8-27B's tool calls on the CPU, twenty minutes a reply with the GPU
// idle (2026-11-09). Each question decodes a token's piece, which allocates, so a draw that asked about every token
// would allocate at least once a token beyond what a draw with no grammar does: the questions are counted by what the
// draw allocates, which no other process on the machine moves, where the draw's time against one without had been
// read, which a busy machine moves (SQA-753).
func TestAGreedyDrawUnderAGrammarCostsAboutWhatOneWithoutDoes(t *testing.T) {
	holdDrawUnderAGrammar(t, Config{})
}

// TestASampledDrawUnderAGrammarCostsAboutWhatOneWithoutDoes: any other draw reads each beginning that tokens share once, and
// a place its text comes back to not again. Asking about every token held Qwen3.8-27B's replies to a schema at temperature
// 0.7 on the CPU, ten seconds a token with the GPU idle (2026-12-24).
func TestASampledDrawUnderAGrammarCostsAboutWhatOneWithoutDoes(t *testing.T) {
	holdDrawUnderAGrammar(t, Config{Temperature: 0.7, TopK: 20, TopP: 0.8})
}

func holdDrawUnderAGrammar(t *testing.T, config Config) {
	t.Helper()
	pieces := make([][]byte, grammarVocabulary)
	for index := range pieces {
		pieces[index] = []byte("w" + strconv.Itoa(index))
	}
	end := len(pieces) - 1
	pieces[end] = nil
	vocabulary := testcheck.Must(NewGBNFVocabulary(pieces, []int{end}, nil))(t)
	free := testcheck.Must(New(config))(t)
	config.GBNF = testcheck.Must(vocabulary.Compile(`root ::= [a-z0-9]+`, "root", GBNFLazyOptions{}))(t)
	constrained := testcheck.Must(New(config))(t)
	source := rand.New(rand.NewPCG(grammarVocabulary, grammarDraws))
	logits := make([]float32, len(pieces))
	for index := range logits {
		logits[index] = source.Float32()
	}
	// The end never outweighs a word, so the grammar never closes.
	logits[end] = -1
	allocated := func(sampler *Sampler) float64 {
		return testing.AllocsPerRun(grammarDraws, func() { testcheck.Must(sampler.Sample(logits))(t) })
	}
	without, under := allocated(free), allocated(constrained)
	t.Logf("a draw over %d tokens allocates %.0f times with no grammar, %.0f under one", grammarVocabulary, without, under)
	if under-without >= grammarVocabulary {
		t.Fatalf("a draw under a grammar that allows the model's choice allocated %.0f times beyond one without (%.0f), as many as its %d tokens: it asked the grammar about every token", under-without, without, grammarVocabulary)
	}
}
