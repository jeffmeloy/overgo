package main

import (
	"testing"

	"overgo/internal/tokenizer"
)

func TestProjectedTranscriptionRefusesTruncation(t *testing.T) {
	t.Parallel()
	stopIDs := []tokenizer.TokenID{9, 10}
	for _, test := range []struct {
		tokens   []tokenizer.TokenID
		maximum  int
		complete bool
	}{
		{nil, 2, false},
		{[]tokenizer.TokenID{1, 2}, 2, false},
		{[]tokenizer.TokenID{9, 1}, 2, false},
		{[]tokenizer.TokenID{1, 9}, 2, true},
		{[]tokenizer.TokenID{1, 10}, 2, true},
		{[]tokenizer.TokenID{1, 2, 9}, 2, false},
	} {
		if got := completeProjectedTranscript(test.tokens, stopIDs, test.maximum) == nil; got != test.complete {
			t.Fatalf("tokens=%v maximum=%d complete=%t, want %t", test.tokens, test.maximum, got, test.complete)
		}
	}
}
