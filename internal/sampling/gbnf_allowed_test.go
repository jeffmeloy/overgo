package sampling

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestWhatAGrammarAllowsIsWhatItTakes: along texts drawn at random, the tokens a sampler's grammar leaves in the logits are
// those the grammar takes when asked about each, whether pieces share beginnings, end within a character or are named by
// their number. One sampler draws every text of a grammar, so it meets again the places it has kept.
func TestWhatAGrammarAllowsIsWhatItTakes(t *testing.T) {
	t.Parallel()
	schema := testcheck.Must(JSONSchemaToGrammar([]byte(`{"type":"object","additionalProperties":false,"required":["name","kind","says"],"properties":{
		"name":{"type":"string"},"kind":{"enum":["ferry","ferryman","fähre","river"]},"says":{"type":"array","items":{"type":"string","maxLength":3}},"count":{"type":"integer"}}}`)))(t)
	pieces := bytePieces("", "", "{", "}", "[", "]", `"`, `",`, `":`, `": "`, `{"`, `"]`, `"}`, `["`, `","`, ":", ",", " ", "  ", "\n", `\`, `\n`, `\u`, "0", "12", "a", "ab", "abc",
		"name", "nam", "e", "kind", "says", "count", "ferry", "ferryman", "man", "f", "fer", "river", "fähre", "f\xc3", "\xc3", "\xa4", "\xa4hre", "ähre", "hre", "\xe2\x80", "\x99", "\xe2", "\x80\x99s", "x\xf0\x9f", "\x98\x80", "’", "😀", "\xff", "z\xff", "<go>")
	last := len(pieces) - 1
	vocabulary := testcheck.Must(NewGBNFVocabulary(pieces, []int{0}, map[string]int{"<go>": last}))(t)
	for name, source := range map[string]string{
		"schema": schema,
		"words":  `root ::= ("ab" | "abc" | [^a-c"] | "’" | "😀")* "a"?`,
		"tokens": `root ::= !<go>{0,3} <go> [a-z]+ | "f" !<go> "a"`,
		"nested": `root ::= "[" root? "]" | "a"`,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			grammar := testcheck.Must(vocabulary.Compile(source, "", GBNFLazyOptions{}))(t)
			sampler := testcheck.Must(New(Config{GBNF: grammar}))(t)
			draw := rand.New(rand.NewPCG(1, 2))
			logits := make([]float32, len(pieces))
			asked, taken := 0, 0
			for range pieces {
				sampler.Reset()
				for range pieces {
					var next []int
					for token := range pieces {
						_, takes, err := grammar.advanceToken(sampler.gbnfState, token)
						testcheck.NoError(t, err)
						if asked++; takes {
							next = append(next, token)
						}
					}
					clear(logits)
					err := sampler.applyGrammar(logits)
					if len(next) == 0 {
						if err == nil {
							t.Fatal("the grammar takes no token, and the sampler found one to draw")
						}
						break
					}
					testcheck.NoError(t, err)
					for token, logit := range logits {
						if left := !math.IsInf(float64(logit), -1); left != slices.Contains(next, token) {
							t.Fatalf("token %q: left to draw %t, taken %t", pieces[token], left, !left)
						}
					}
					taken += len(next)
					testcheck.NoError(t, sampler.AcceptToken(next[draw.IntN(len(next))]))
					if sampler.gbnfState.terminated {
						break
					}
				}
			}
			if taken == 0 || taken == asked {
				t.Fatalf("the grammar took %d of %d tokens: nothing was tested", taken, asked)
			}
		})
	}
}
