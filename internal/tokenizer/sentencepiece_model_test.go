package tokenizer

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestAnOverflowingSentencePieceIntegerIsRefused holds ReadSentencePieceModel to the varint's one definition,
// encoding/binary's Uvarint (ProtoFields): a piece whose type is written in ten bytes, the last carrying a bit past the
// 64th, is refused, where a reader of its own kept the low 64 bits and read the piece as typed 0. The same model
// with the type written plainly reads.
func TestAnOverflowingSentencePieceIntegerIsRefused(t *testing.T) {
	t.Parallel()
	key := func(number, wire int) []byte {
		return binary.AppendUvarint(nil, uint64(number)<<sentencePieceKeyShift|uint64(wire))
	}
	sized := func(number int, body []byte) []byte {
		return append(append(key(number, protoWireBytes), binary.AppendUvarint(nil, uint64(len(body)))...), body...)
	}
	entry := func(text string, kind []byte) []byte {
		return sized(fieldPieces, append(sized(pieceFieldText, []byte(text)), append(key(pieceFieldType, protoWireVarint), kind...)...))
	}
	model := func(kind []byte) string {
		path := filepath.Join(t.TempDir(), "tokenizer.model")
		testcheck.NoError(t, os.WriteFile(path, append(entry("<unk>", []byte{pieceTypeUnk}), entry("a", kind)...), 0o600))
		return path
	}
	pieces, unknown, err := ReadSentencePieceModel(model([]byte{1}))
	if err != nil || unknown != 0 || !slices.EqualFunc(pieces, []string{"<unk>", "a"}, func(piece UnigramPiece, text string) bool { return piece.Piece == text }) {
		t.Fatalf("a well-formed model read %v with unknown %d (%v), want <unk> and a, unknown 0", pieces, unknown, err)
	}
	overflowing := append(slices.Repeat([]byte{0x80}, binary.MaxVarintLen64-1), 0x02)
	if pieces, _, err := ReadSentencePieceModel(model(overflowing)); err == nil {
		t.Fatalf("a piece type overflowing 64 bits read as %v, want the model refused", pieces)
	}
}

// sentencePieceKeyShift is how far a protobuf field's number is shifted past its wire type in the field's key.
const sentencePieceKeyShift = 3
