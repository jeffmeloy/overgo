package main

import (
	"slices"
	"testing"
)

const (
	miniNativeModel  = "model:sha256:3007c05b8ece556726a37980069cf6c0f1f966a48572b1c130c5643810c23a32"
	miniNativeRecipe = "recipe:sha256:5155b720ce15e6b05acf713a5f9c5bf86bf7e52963178c18503b03206578543c"
)

func TestMiniCPMNativeContract(t *testing.T) {
	t.Parallel()
	for _, mutation := range []string{"valid", "missing", "duplicate", "input", "output", "text", "budget", "denominator"} {
		t.Run(mutation, func(t *testing.T) {
			var a, b nativeTextCapture
			for i, name := range []string{"capital", "count", "code", "integer-addition"} {
				row := nativeTextCase{Name: name, Prompt: name, MaxTokens: []int{24, 24, 32, 16}[i], Input: make([]int32, []int{6, 9, 6, 27}[i]), Output: make([]int32, []int{24, 24, 32, 2}[i]), Text: name}
				a.Cases = append(a.Cases, row)
				row.Input, row.Output = slices.Clone(row.Input), slices.Clone(row.Output)
				b.Cases = append(b.Cases, row)
			}
			switch mutation {
			case "missing":
				b.Cases = b.Cases[:3]
			case "duplicate":
				b.Cases[1] = b.Cases[0]
			case "input":
				b.Cases[0].Input[0]++
			case "output":
				b.Cases[0].Output[0]++
			case "text":
				b.Cases[0].Text += "changed"
			case "budget":
				a.Cases[0].MaxTokens--
			case "denominator":
				a.Cases[0].Input = append(a.Cases[0].Input, 0)
				b.Cases[0].Input = append(b.Cases[0].Input, 0)
			}
			err := checkNativeTextCaptures(a, b, 48, 82)
			if (err == nil) != (mutation == "valid") {
				t.Fatalf("acceptance error = %v", err)
			}
		})
	}
}
