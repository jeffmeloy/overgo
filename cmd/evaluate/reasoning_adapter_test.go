package main

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/inference"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestReasoningAdapterUsesDeclaredClosure(t *testing.T) {
	for _, markers := range [][2]string{{"<think>", "</think>"}, {"<|channel>thought", "<channel|>"}} {
		t.Run(markers[0], func(t *testing.T) {
			roots, store := overgodbtest.DataRoot(t)
			src := testutil.HermeticLlamaGGUFWith(t, 64, gguf.StringMetadata("tokenizer.chat_template", markers[0]+markers[1]))
			path := filepath.Join(roots.Models, "hermetic.gguf")
			testcheck.NoError(t, os.WriteFile(path, testcheck.Must(os.ReadFile(src))(t), 0o600))
			testcheck.NoError(t, servingtest.PublishActiveGGUFWithPolicy(t.Context(), store, path, recipe.PlacementHost, modelrecipe.DecodeSessionCapacity, recipe.ResidencyHostReference))
			loaded := testcheck.Must(modelrecipe.ResolveActiveGGUF(t.Context(), store, path, nil))(t)
			runner, err := inference.OpenWithProgram(t.Context(), &loaded, inference.OpenOptions{})
			if err != nil {
				_ = loaded.Close()
				t.Fatal(err)
			}
			defer runner.Close()
			runtime := chatShapedRuntime{runner}
			const tool = "<tool_call>{\"name\":\"lookup\",\"arguments\":{}}</tool_call>"
			for _, tc := range []struct {
				name, text, want   string
				closed, unparsable bool
			}{
				{"plain", "answer", "answer", false, false},
				{"tool_without_thought", "answer" + tool, "answer", false, false},
				{"closed_with_tool", markers[0] + "thought" + markers[1] + "answer" + tool, "answer", true, false},
				{"empty_thought", markers[0] + markers[1] + "answer", "answer", true, false},
				{"prompt_open", "thought" + markers[1] + "answer", "answer", true, false},
				{"unfinished", markers[0] + "thought", "", false, false},
				{"malformed_tool", markers[0] + markers[1] + "<tool_call>broken</tool_call>", "", false, true},
			} {
				t.Run(tc.name, func(t *testing.T) {
					said, closed, err := runtime.AfterThought(tc.text)
					if said != tc.want || closed != tc.closed || (err != nil) != tc.unparsable {
						t.Fatalf("got %q closed=%t (%v), want %q closed=%t unparsable=%t", said, closed, err, tc.want, tc.closed, tc.unparsable)
					}
				})
			}
		})
	}
}
