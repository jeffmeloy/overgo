//go:build modeltest

package latentimage

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestFluxDevTokens checks both complete host sequences against stable-diffusion.cpp
// 532d2c15c430a785a712b2d94281f04e733008a4. The prefixes below came from running
// CLIPTokenizer and T5UniGramTokenizer with FluxCLIPEmbedder's padding lengths.
func TestFluxDevTokens(t *testing.T) {
	dir := testcheck.Must(dataroot.Resolve())(t).References("bookstudio", "tokenizers")
	clip, t5 := filepath.Join(dir, "merges.txt"), filepath.Join(dir, "tokenizer.json")
	for _, tc := range []struct {
		prompt   string
		clip, t5 []int32
	}{
		{"A red cup on the table.", []int32{49406, 320, 736, 1937, 525, 518, 2175, 269}, []int32{71, 1131, 4119, 30, 8, 953, 5, 1}},
		{"Change the cup to blue. Keep the rest unchanged.", []int32{49406, 1799, 518, 1937, 531, 1746, 269, 1726, 518, 2539, 34272, 269}, []int32{5968, 8, 4119, 12, 1692, 5, 3521, 8, 880, 26164, 5, 1}},
		{"", []int32{49406}, []int32{1}},
		{"BREAKFAST", []int32{49406, 3290}, []int32{3, 25582, 12396, 371, 12510, 1}},
		{"  It's  42—café!  ", []int32{49406, 585, 568, 275, 273, 2005, 15304, 256}, []int32{3, 94, 31, 7, 6426, 318, 658, 89, 154, 55, 1}},
		{"白猫🐈", []int32{49406, 163, 247, 121, 163, 234, 360, 2074, 486}, []int32{3, 2, 2, 2, 1}},
		{"a photo of 77777", []int32{49406, 320, 1125, 539, 278, 278, 278, 278, 278}, []int32{3, 9, 1202, 13, 3, 26225, 4013, 1}},
		{"<|startoftext|>x<|endoftext|>.</s><unk><pad>", []int32{49406, 49406, 343, 49407, 13, 34308, 338, 28015, 5542, 28015, 7601, 285}, []int32{3, 2, 9175, 10208, 858, 6327, 9175, 3155, 226, 2, 9175, 989, 858, 6327, 9175, 3155, 5, 1, 2, 0, 1}},
		{strings.Repeat("cup ", 75), append([]int32{49406}, slices.Repeat([]int32{1937}, 75)...), append(slices.Repeat([]int32{4119}, 75), 1)},
		{strings.Repeat("a", 254), slices.Concat([]int32{49406}, slices.Repeat([]int32{23126}, 31), []int32{44413}), slices.Concat([]int32{3}, slices.Repeat([]int32{9}, 254), []int32{1})},
	} {
		clipIDs, t5IDs, err := fluxDevTokens(clip, t5, tc.prompt)
		testcheck.NoError(t, err)
		wantClip := append(tc.clip, slices.Repeat([]int32{49407}, 77-len(tc.clip))...)
		wantT5 := append(tc.t5, make([]int32, 256-len(tc.t5))...)
		for _, seq := range []struct {
			name      string
			got, want []int32
		}{{"CLIP", clipIDs, wantClip}, {"T5", t5IDs, wantT5}} {
			if len(seq.got) != len(seq.want) {
				t.Fatalf("%q %s length %d, want %d", tc.prompt, seq.name, len(seq.got), len(seq.want))
			}
			for i, id := range seq.got {
				if id != seq.want[i] {
					t.Errorf("%q %s token %d is %d, want %d", tc.prompt, seq.name, i, id, seq.want[i])
					break
				}
			}
		}
	}
	for prompt, reason := range map[string]string{
		"A (red:1.2) cup": "unweighted", "[blue]": "unweighted", "red BREAK blue": "unweighted", "DAYBREAK": "unweighted",
		strings.Repeat("cup ", 76): "CLIP", strings.Repeat("a", 255): "T5", "\xff": "UTF-8",
	} {
		if _, _, err := fluxDevTokens(clip, t5, prompt); err == nil || !strings.Contains(err.Error(), reason) {
			t.Errorf("%q returned %v, want rejection for %s", prompt, err, reason)
		}
	}
	for _, paths := range [][2]string{{t5, t5}, {clip, clip}} {
		if _, _, err := fluxDevTokens(paths[0], paths[1], "cup"); err == nil {
			t.Errorf("accepted mismatched vocabularies %v", paths)
		}
	}
}
