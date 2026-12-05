package tokenizer

import (
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func TestUGMViterbiPrefersHighestSequenceScore(t *testing.T) {
	vocab := &Vocab{
		Model:     "t5",
		Tokens:    []Token{{Text: "<pad>", Type: TokenControl}, {Text: "</s>", Type: TokenControl}, {Text: "<unk>", Type: TokenUnknown}, {Text: "▁", Score: -1, Type: TokenNormal}, {Text: "h", Score: -1, Type: TokenNormal}, {Text: "i", Score: -1, Type: TokenNormal}, {Text: "▁hi", Score: -0.5, Type: TokenNormal}},
		EOS:       1,
		UNK:       2,
		AddEOS:    true,
		AddPrefix: true,
		tokenToID: map[string]TokenID{"▁": 3, "h": 4, "i": 5, "▁hi": 6},
		ugmMaxLen: len("▁hi"),
	}
	got := testcheck.Must(vocab.Encode("hi", EncodeOptions{AddSpecial: true}))(t)
	if want := []TokenID{6, 1}; !slices.Equal(got, want) {
		t.Fatalf("UGM IDs = %v, want %v", got, want)
	}
}
