package inference

import (
	"math"
	"testing"

	"overgo/internal/model"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestApplyLogitSoftcap(t *testing.T) {
	logits := []float32{-100, -10, 0, 10, 100}
	got := applyLogitSoftcap(logits, 10)
	for index, want := range []float32{
		-10,
		-7.6159415,
		0,
		7.6159415,
		10,
	} {
		if difference := math.Abs(float64(got[index] - want)); difference > 0.001 {
			t.Fatalf(
				"softcap[%d] = %v, want %v (difference %v)",
				index,
				got[index],
				want,
				difference,
			)
		}
	}
	plain := []float32{-2, 3}
	if result := applyLogitSoftcap(plain, 0); &result[0] != &plain[0] ||
		result[0] != -2 ||
		result[1] != 3 {
		t.Fatalf("disabled softcap changed logits: %v", result)
	}
}

// codebookVocab is a vocabulary whose tokens 1 and 2, IMGIMG...Z, are an image model's serialized codebook, which a
// runner excludes from what it generates (NonTextGenerationRanges); 0 and 3 are text, and none ends a turn.
func codebookVocab() *tokenizer.Vocab {
	return &tokenizer.Vocab{
		Tokens: []tokenizer.Token{{Text: "text-a"}, {Text: "IMGIMGABZ"}, {Text: "IMGIMGIZ"}, {Text: "text-b"}},
		EOS:    tokenizer.NullToken, EOT: tokenizer.NullToken, EOM: tokenizer.NullToken,
	}
}

func TestSerializedCodebookLogitsAreSuppressed(t *testing.T) {
	vocab := codebookVocab()
	runner := &Runner{preparedModel: preparedModel{
		spec:  model.Spec{CommonSpec: model.CommonSpec{Architecture: "llama", VocabularySize: uint32(vocab.Len())}},
		vocab: vocab, outputExclusions: vocab.NonTextGenerationRanges(),
	}}
	runner = attachFixtureProgram(runner)
	logits := make([]float32, 2*vocab.Len())
	for index := range logits {
		logits[index] = float32(index)
	}
	runner.finalizeLogits(logits)
	for _, base := range []int{0, vocab.Len()} {
		if logits[base] == -math.MaxFloat32 || logits[base+3] == -math.MaxFloat32 {
			t.Fatal("text logit was suppressed")
		}
		if logits[base+1] != -math.MaxFloat32 || logits[base+2] != -math.MaxFloat32 {
			t.Fatal("image-token logit was not suppressed")
		}
	}
}

func TestScaleLogits(t *testing.T) {
	logits := []float32{-2, 0.5, 4}
	scaleLogits(logits, 0.25)
	want := []float32{-0.5, 0.125, 1}
	for index := range want {
		if logits[index] != want[index] {
			t.Fatalf("scaled logit %d = %v, want %v", index, logits[index], want[index])
		}
	}
}

func TestAddOutputBiasBroadcastsAcrossTokens(t *testing.T) {
	logits := []float32{1, 2, 3, 4, 5, 6}
	testcheck.NoError(t, addOutputBias(logits, []float32{0.5, -1, 2}))
	want := []float32{1.5, 1, 5, 4.5, 4, 8}
	for index := range want {
		if logits[index] != want[index] {
			t.Fatalf("biased logits[%d] = %v, want %v", index, logits[index], want[index])
		}
	}
	if err := addOutputBias([]float32{1, 2}, []float32{1, 2, 3}); err == nil {
		t.Fatal("incompatible output bias was accepted")
	}
}

func TestNegativeLogProbability(t *testing.T) {
	got := testcheck.Must(negativeLogProbability([]float32{1, 2, 3}, 2))(t)
	want := math.Log(math.Exp(-2) + math.Exp(-1) + 1)
	if math.Abs(got-want) > 1e-12 {
		t.Fatalf("negative log probability = %.15g, want %.15g", got, want)
	}
}

func TestNegativeLogProbabilityIsStableAndRejectsInvalidData(t *testing.T) {
	got := testcheck.Must(negativeLogProbability([]float32{10000, 9999}, 0))(t)
	if math.Abs(got-math.Log1p(math.Exp(-1))) > 1e-12 {
		t.Fatalf("stable negative log probability = %.15g", got)
	}
	for _, test := range []struct {
		logits []float32
		target int
	}{
		{nil, 0},
		{[]float32{1}, -1},
		{[]float32{1}, 1},
		{[]float32{float32(math.NaN())}, 0},
		{[]float32{float32(math.Inf(-1))}, 0},
	} {
		if _, scoreErr := negativeLogProbability(test.logits, test.target); scoreErr == nil {
			t.Fatalf("invalid score input %#v/%d was accepted", test.logits, test.target)
		}
	}
}

func TestLossyTeacherRowsMatchPerplexity(t *testing.T) {
	t.Parallel()
	runner := openPromptCacheHostRunner(t)
	original := testcheck.Must(runner.TokenizerID())(t)
	const text = "abcda"
	ids := testcheck.Must(runner.TokenizeText(text, true, false))(t)
	rows := testcheck.Must(runner.TeacherLogits(t.Context(), ids))(t)
	score := testcheck.Must(runner.Perplexity(t.Context(), text))(t)
	width := runner.VocabularyLen()
	if len(score.Scores) != len(ids)-1 || len(rows) != width*len(score.Scores) || len(rows) == 0 {
		t.Fatalf("missing positions: %d logits for %d ids", len(rows), len(ids))
	}
	for i, s := range score.Scores {
		got := testcheck.Must(negativeLogProbability(rows[i*width:(i+1)*width], int(ids[i+1])))(t)
		if s.TokenID != ids[i+1] || got != s.NegativeLogLik {
			t.Fatalf("position %d: %v versus %v", i+1, got, s)
		}
	}
	for i, m := range runner.file.Metadata {
		if m.Key == "tokenizer.ggml.tokens" {
			m.Value.Data = []string{"different"}
			runner.file.Metadata[i] = m
			break
		}
	}
	if testcheck.Must(runner.TokenizerID())(t) == original {
		t.Fatal("different vocabulary retained tokenizer identity")
	}
}
