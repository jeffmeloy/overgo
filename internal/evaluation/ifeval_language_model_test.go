package evaluation

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"testing"

	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

// TestIFEvalLanguageAcceptance holds the IFEval language detection to langdetect as lm-eval's IFEval runs it
// (fixtures/evaluation/ifeval_language.json), over synthetic edge cases and loose views of retained IFEval
// responses. The seeded random stream draws Python's words and operations in its order; each text cleans to the
// native text and n-grams, takes the native case predicates, is detected as the native language or found without
// features as natively, and its probability of each language lies within a roundoff budget of the native one, which
// a count of the detector's operations bounds; and the language and case instructions give the native verdicts on the
// edge cases. No model loads.
func TestIFEvalLanguageAcceptance(t *testing.T) {
	t.Parallel()
	p := testcheck.Must(compiledIFEvalLanguage())(t)
	type observation struct {
		Response      string    `json:"response"`
		Cleaned       string    `json:"cleaned_sha256"`
		NGrams        int       `json:"ngrams"`
		NGramHash     string    `json:"ngram_sha256"`
		Detected      string    `json:"detected"`
		Probabilities []float64 `json:"probabilities"`
		Exception     int       `json:"exception_code"`
		Upper         bool      `json:"upper"`
		Lower         bool      `json:"lower"`
	}
	var fixture struct {
		evaluationFixture
		Profile   string `json:"profile_sha256"`
		WordCount int    `json:"rng_word_count"`
		WordHash  string `json:"rng_words_sha256"`
		RNG       []struct {
			Size    int     `json:"size"`
			Gauss   float64 `json:"gauss"`
			Uniform float64 `json:"uniform"`
			Choice  int     `json:"choice"`
			Bits    uint32  `json:"bits"`
		} `json:"rng"`
		Boundary []observation `json:"boundary"`
		Checks   []struct {
			Boundary    int                        `json:"boundary"`
			Instruction string                     `json:"instruction"`
			Kwargs      map[string]json.RawMessage `json:"kwargs"`
			Strict      []bool                     `json:"strict"`
			Loose       []bool                     `json:"loose"`
		} `json:"checks"`
		Retained []observation `json:"retained"`
	}
	readEvaluationFixture(t, "fixtures/evaluation/ifeval_language.json", "overgo/ifeval-language-native/v1", &fixture)
	if fixture.Profile != fmt.Sprintf("%x", sha256.Sum256(ifevalLanguageProfile)) {
		t.Fatal("the native detections were captured over another language profile than the one this code detects with")
	}
	r := p.random()
	h := sha256.New()
	var word [4]byte
	for range fixture.WordCount {
		binary.LittleEndian.PutUint32(word[:], r.next())
		h.Write(word[:])
	}
	if hex.EncodeToString(h.Sum(nil)) != fixture.WordHash {
		t.Fatal("native RNG words differ across state cycles")
	}
	r = p.random()
	maxNormalError := 0.0
	for index, want := range fixture.RNG {
		g, c, u, b := r.gauss(), r.choice(want.Size), r.uniform(), r.next()
		if c != want.Choice || u != want.Uniform || b != want.Bits {
			t.Fatalf("native RNG operation order differs at %d", index)
		}
		maxNormalError = max(maxNormalError, math.Abs(g-want.Gauss))
	}
	ngramHash := func(grams []string) string {
		h := sha256.New()
		var size [8]byte
		for _, gram := range grams {
			binary.LittleEndian.PutUint64(size[:], uint64(len(gram)))
			h.Write(size[:])
			h.Write([]byte(gram))
		}
		return hex.EncodeToString(h.Sum(nil))
	}
	// Labels and instruction verdicts are exact. Probability comparisons also
	// reject changes beyond a conservative operation-count roundoff budget.
	epsilon := roundoff.F64Epsilon
	operationBudget := float64(len(p.input.Languages) * p.input.Trials * (p.input.Iterations + 1))
	roundoffBudget := operationBudget * epsilon / (1 - operationBudget*epsilon)
	maximumError := 0.0
	compare := func(name string, want observation) {
		t.Helper()
		raw := want.Response
		clean, grams, err := p.features(raw)
		testcheck.NoError(t, err)
		if fmt.Sprintf("%x", sha256.Sum256([]byte(clean))) != want.Cleaned || len(grams) != want.NGrams || ngramHash(grams) != want.NGramHash {
			t.Fatalf("%s normalization or ngrams differ", name)
		}
		if ifevalUniformCase(raw, nltkUpper) != want.Upper || ifevalUniformCase(raw, nltkLower) != want.Lower {
			t.Fatalf("%s native case predicate differs", name)
		}
		label, features, err := p.detect(raw)
		testcheck.NoError(t, err)
		if !features {
			if want.Exception == 0 {
				t.Fatalf("%s missing native no-feature disposition", name)
			}
			return
		}
		if want.Exception != 0 || label != want.Detected {
			t.Fatalf("%s detected=%s/%s", name, label, want.Detected)
		}
		prob := testcheck.Must(p.probabilities(grams))(t)
		if len(prob) != len(want.Probabilities) {
			t.Fatal("language probability denominator differs")
		}
		for index, value := range prob {
			delta := math.Abs(value - want.Probabilities[index])
			maximumError = max(maximumError, delta)
			if math.IsNaN(value) || delta > roundoffBudget {
				t.Fatalf("%s probability %d delta=%g exceeds roundoff budget=%g", name, index, delta, roundoffBudget)
			}
		}
	}
	for index, c := range fixture.Boundary {
		compare(fmt.Sprintf("boundary/%d", index), c)
	}
	for index, c := range fixture.Retained {
		compare(fmt.Sprintf("retained/%d", index), c)
	}
	for index, c := range fixture.Checks {
		if c.Boundary < 0 || c.Boundary >= len(fixture.Boundary) {
			t.Fatal("invalid native check binding")
		}
		rules, mapped := ifevalRuleFor(c.Instruction, c.Kwargs)
		if !mapped || len(rules) != 1 {
			t.Fatal("native language instruction missing or duplicated")
		}
		rule := testcheck.Must(compileInstructionRule(rules[0]))(t)
		strict, loose, err := evaluateInstructionViews(fixture.Boundary[c.Boundary].Response, []compiledInstructionRule{rule})
		testcheck.NoError(t, err)
		if !slices.Equal(strict, c.Strict) || !slices.Equal(loose, c.Loose) {
			t.Errorf("boundary check %d %s strict=%v/%v loose=%v/%v", index, c.Instruction, strict, c.Strict, loose, c.Loose)
		}
	}
	t.Logf("max_probability_error=%g max_gaussian_error=%g", maximumError, maxNormalError)
}
