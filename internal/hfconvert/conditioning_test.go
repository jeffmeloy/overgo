package hfconvert

import (
	"slices"
	"testing"

	"overgo/internal/tokenizer"
)

// TestConditioningUsesTheServingSplit checks the donor's exact declaration at both tokenizer entries.
func TestConditioningUsesTheServingSplit(t *testing.T) {
	t.Parallel()
	for pattern, pre := range splitRegexPre {
		if pre != "qwen35" {
			continue
		}
		split, complete, err := tokenizer.CompileBPESplit(pattern)
		if err != nil || !complete {
			t.Fatalf("cannot tokenize donor prompts with the converted model's split: %v", err)
		}
		// A combining mark belongs to the word. Digits are separate.
		if got := split(" e\u0301t 34"); !slices.Equal(got, []string{" e\u0301t", " ", "3", "4"}) {
			t.Fatalf("changed mark or digit boundary: %q", got)
		}
		return
	}
	t.Fatal("donor splitting declaration is absent")
}
