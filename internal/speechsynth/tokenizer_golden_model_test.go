//go:build modeltest

package speechsynth

import (
	"os"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
	"path/filepath"
	"testing"
)

// TestTokenizerModelFileMatchesFixture gates the ModelProto reader: the
// artifact's tokenizer.model must reproduce the pinned piece table (text,
// score, unk id) and the g1 encoding.
func TestTokenizerModelFileMatchesFixture(t *testing.T) {
	path := filepath.Join(artifactDir(t), "tokenizer.model")
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("UNAVAILABLE: tokenizer.model absent at %s; parity NOT verified", path)
	}
	pieces, unkID, err := tokenizer.ReadSentencePieceModel(path)
	testcheck.NoError(t, err)
	g8 := loadFixture[g8Golden](t, "fixtures/pockettts/g8_tokenizer.json")
	if len(pieces) != len(g8.Pieces) || unkID != g8.UnkID {
		t.Fatalf("model file pieces=%d unk=%d, fixture pieces=%d unk=%d", len(pieces), unkID, len(g8.Pieces), g8.UnkID)
	}
	for i, p := range g8.Pieces {
		want := unquoteEscaped(t, p.Piece)
		if pieces[i].Piece != want {
			t.Fatalf("piece %d text %q != fixture %q", i, pieces[i].Piece, want)
		}
		if float32(pieces[i].Score) != float32(p.Score) {
			t.Fatalf("piece %d score %g != fixture %g", i, pieces[i].Score, p.Score)
		}
	}
	tok := testcheck.Must(tokenizer.NewUnigram(pieces, unkID))(t)
	g1 := loadFixture[struct {
		Text string `json:"text"`
		IDs  []int  `json:"ids"`
	}](t, "fixtures/pockettts/g1_tokenizer.json")
	got := testcheck.Must(tok.Encode(g1.Text))(t)
	if len(got) != len(g1.IDs) {
		t.Fatalf("g1 via model file: got %v want %v", got, g1.IDs)
	}
	for i := range got {
		if got[i] != g1.IDs[i] {
			t.Fatalf("g1 via model file: got %v want %v", got, g1.IDs)
		}
	}
}
