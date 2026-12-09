package evaluation

import (
	"crypto/sha256"
	"fmt"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestIFEvalTokenizerAcceptance holds the IFEval sentence and word tokenizer to NLTK's as lm-eval's IFEval runs it
// (fixtures/evaluation/ifeval_tokenizer.json), over synthetic edge cases and loose views of retained IFEval
// responses: each text splits into the native sentences and the native words, and as many of its words are all upper
// case as natively. No model loads.
func TestIFEvalTokenizerAcceptance(t *testing.T) {
	t.Parallel()
	tokenizer := testcheck.Must(compiledIFEvalTokenizer())(t)
	type tokenized struct {
		Response  string   `json:"response"`
		Sentences []string `json:"sentences"`
		Words     []string `json:"words"`
		Capitals  int      `json:"capitals"`
	}
	var fixture struct {
		evaluationFixture
		Profile  string      `json:"profile_sha256"`
		Boundary []tokenized `json:"boundary"`
		Retained []tokenized `json:"retained"`
	}
	readEvaluationFixture(t, "fixtures/evaluation/ifeval_tokenizer.json", "overgo/ifeval-tokenizer-native/v1", &fixture)
	if fixture.Profile != fmt.Sprintf("%x", sha256.Sum256(ifevalNLTKProfile)) {
		t.Fatal("the native tokens were captured over another NLTK profile than the one this code tokenizes with")
	}
	compare := func(name string, want tokenized) {
		t.Helper()
		sentences := testcheck.Must(tokenizer.sentences(want.Response))(t)
		if !slices.Equal(sentences, want.Sentences) {
			t.Errorf("%s sentence tokens differ", name)
		}
		words := testcheck.Must(tokenizer.words(want.Response))(t)
		if !slices.Equal(words, want.Words) {
			t.Errorf("%s word tokens differ", name)
		}
		count := 0
		for _, word := range words {
			if ifevalUniformCase(word, nltkUpper) {
				count++
			}
		}
		if count != want.Capitals {
			t.Errorf("%s capital words=%d/%d", name, count, want.Capitals)
		}
	}
	for index, c := range fixture.Boundary {
		compare(fmt.Sprintf("boundary/%d", index), c)
	}
	for index, c := range fixture.Retained {
		compare(fmt.Sprintf("retained/%d", index), c)
	}
}
