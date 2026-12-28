package tokenizer

import (
	"reflect"
	"slices"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/testcheck"
)

func TestWPMNormalizationOverrides(t *testing.T) {
	t.Parallel()
	for _, test := range []struct {
		key  string
		want TokenID
	}{
		{"tokenizer.ggml.normalizer.lowercase", 1},
		{"tokenizer.ggml.normalizer.strip_accents", 2},
	} {
		vocab := testcheck.Must(Load(&gguf.File{Metadata: []gguf.Metadata{
			gguf.StringMetadata("tokenizer.ggml.model", "bert"),
			array("tokenizer.ggml.tokens", gguf.ValueTypeString, []string{"[UNK]", "▁Ä", "▁ä", "▁a"}),
			scalar("tokenizer.ggml.unknown_token_id", gguf.ValueTypeUint32, uint32(0)),
			scalar(test.key, gguf.ValueTypeBool, false),
		}}))(t)
		if got := testcheck.Must(vocab.Encode("Ä", EncodeOptions{}))(t); !slices.Equal(got, []TokenID{test.want}) {
			t.Errorf("%s=false encoded Ä as %v, want [%d]", test.key, got, test.want)
		}
	}
}

func TestWPMNormalizationGreedySegmentationAndSpecials(t *testing.T) {
	texts := []string{"[UNK]", "[CLS]", "[SEP]", "▁ap", "fe", "l", "▁中", "▁!"}
	vocab := &Vocab{
		Model:        "bert",
		Tokens:       make([]Token, len(texts)),
		BOS:          1,
		SEP:          2,
		UNK:          0,
		Lowercase:    true,
		StripAccents: true,
		tokenToID:    make(map[string]TokenID, len(texts)),
	}
	for index, text := range texts {
		vocab.Tokens[index] = Token{Text: text, Type: TokenNormal}
		vocab.tokenToID[text] = TokenID(index)
		vocab.maxTokenLen = max(vocab.maxTokenLen, len(text))
	}
	vocab.Tokens[0].Type = TokenUnknown
	vocab.Tokens[1].Type = TokenControl
	vocab.Tokens[2].Type = TokenControl

	got := testcheck.Must(vocab.Encode("Äpfel 中!", EncodeOptions{AddSpecial: true}))(t)
	want := []TokenID{1, 3, 4, 5, 6, 7, 2}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("WPM IDs = %v, want %v", got, want)
	}
	unknown := testcheck.Must(vocab.Encode("unrepresented", EncodeOptions{}))(t)
	if !reflect.DeepEqual(unknown, []TokenID{0}) {
		t.Fatalf("unknown IDs = %v", unknown)
	}
}

func TestWPMDecodeCleanupMatchesPinnedPasses(t *testing.T) {
	for input, want := range map[string]string{
		" hello , world !": " hello, world!",
		" rock ' roll":     " rock'roll",
		" it 's done":      " it's done",
		" we 're done":     " we're done",
		" don 't":          " don 't",
		" we 'll":          " we 'll",
	} {
		if got := cleanWPMSpaces(input); got != want {
			t.Fatalf("cleanWPMSpaces(%q) = %q, want %q", input, got, want)
		}
	}
}
