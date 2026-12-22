package latentimage

import (
	"slices"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestQwen3CaptionVocabulary(t *testing.T) {
	path := testutil.QuantizedEmbeddingGGUF(t, 1)
	file := testcheck.Must(gguf.Open(path))(t)
	defer file.Close()
	c := qwen3Conditioning{parts: []weightedSpan{{"a", 1}}}
	_, _, _, err := c.tokenize(file, 2)
	testcheck.NoError(t, err)
	c.parts = []weightedSpan{{"b", 1}, {"a", 2}}
	ids, _, scales, err := c.tokenize(file, 2)
	testcheck.NoError(t, err)
	if !slices.Equal(ids, []int32{5, 4}) || !slices.Equal(scales, []float32{1, 2}) {
		t.Fatal("caption change lost token order or weights")
	}

	// Compare the same two weighted tokens. Include vocabulary construction
	// only in the independent cold conditioning.
	tokenize := func(c *qwen3Conditioning) {
		got, _, weights, err := c.tokenize(file, 2)
		if err != nil || !slices.Equal(got, ids) || !slices.Equal(weights, scales) {
			t.Fatalf("tokens %v weights %v: %v", got, weights, err)
		}
	}
	warm := testing.AllocsPerRun(1, func() { tokenize(&c) })
	cold := testing.AllocsPerRun(1, func() { tokenize(&qwen3Conditioning{parts: c.parts}) })
	if warm >= cold {
		t.Fatalf("warm prompt made %.0f allocations, cold %.0f", warm, cold)
	}
}
