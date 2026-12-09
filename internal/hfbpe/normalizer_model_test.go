//go:build modeltest

package hfbpe

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/modeltest"
	"overgo/internal/testcheck"
)

// These IDs were frozen against the pinned Krea artifact before NFC was
// reactivated. The decomposed spelling catches omission of declared NFC.
func TestKreaDeclaredNFCParity(t *testing.T) {
	dir := modeltest.Directory(t, "Krea-2-Turbo")
	tokenizerPath := filepath.Join(dir, "tokenizer", "tokenizer.json")
	data := testcheck.Must(os.ReadFile(tokenizerPath))(t)
	if got := fmt.Sprintf("%x", sha256.Sum256(data)); got != "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506" {
		t.Fatalf("Krea tokenizer drifted: %s", got)
	}
	tokenizer := testcheck.Must(Load(filepath.Dir(tokenizerPath)))(t)
	for _, tc := range []struct {
		input string
		ids   []int
	}{
		{"a red fox eating ice cream, studio photograph", []int{64, 2518, 38835, 12182, 9853, 12644, 11, 14029, 10300}},
		{"cafe\u0301", []int{924, 58858}},
		{"\n \n  a", []int{26809, 220, 264}},
	} {
		got, err := tokenizer.Encode(tc.input)
		if err != nil || !slices.Equal(got, tc.ids) {
			t.Fatalf("Krea %q: ids=%v want=%v err=%v", tc.input, got, tc.ids, err)
		}
	}
}
