// SentencePiece ModelProto reader for vendor tokenizer.model artifacts:
// only the piece table (text, score, type) is decoded. Promoted from
// speechsynth alongside the Unigram table it feeds. ProtoFields is the one
// walker of the file's protobuf messages, which seq2seq's merge table reads
// through too.
package tokenizer

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"

	"overgo/internal/dataroot/readnotes"
)

// The protobuf wire format as SentencePiece model files are written in it: a field's key is its number shifted past
// the wire type's bits, and the wire types the reader walks.
const (
	protoWireVarint, protoWire64Bit, protoWireBytes, protoWire32Bit = 0, 1, 2, 5
	protoWireBits                                                   = 3
	protoFixed32Bytes, protoFixed64Bytes                            = 4, 8
)

// The SentencePiece ModelProto fields the piece table is read from, by their numbers.
const (
	fieldPieces     = 1
	pieceFieldText  = 1
	pieceFieldScore = 2
	pieceFieldType  = 3
	pieceTypeUnk    = 2
)

// ProtoField is one field of a protobuf message: its number and wire type, with its integer value (a varint field) or
// its bytes (a length-delimited field's body, or a fixed32 or fixed64 field's little-endian bytes).
type ProtoField struct {
	Number, Wire int
	Value        uint64
	Body         []byte
}

// ProtoFields walks one protobuf message, as a SentencePiece model file is written, giving each field to visit in
// order. Its integers are read by encoding/binary's Uvarint, the varint's one definition: one that is truncated or
// overflows 64 bits refuses the message, as does a field that runs past its end or a wire type the format has not.
func ProtoFields(message []byte, visit func(ProtoField) error) error {
	for at := 0; at < len(message); {
		key, read := binary.Uvarint(message[at:])
		if read <= 0 {
			return protoVarintError(at, read)
		}
		at += read
		field := ProtoField{Number: int(key >> protoWireBits), Wire: int(key & (1<<protoWireBits - 1))}
		width := 0
		switch field.Wire {
		case protoWireVarint:
			if field.Value, read = binary.Uvarint(message[at:]); read <= 0 {
				return protoVarintError(at, read)
			}
			at += read
		case protoWireBytes:
			size, read := binary.Uvarint(message[at:])
			if read <= 0 {
				return protoVarintError(at, read)
			}
			at += read
			if size > uint64(len(message)-at) {
				return fmt.Errorf("protobuf field %d at %d runs past the message's end", field.Number, at)
			}
			width = int(size)
		case protoWire32Bit:
			width = protoFixed32Bytes
		case protoWire64Bit:
			width = protoFixed64Bytes
		default:
			return fmt.Errorf("protobuf field %d at %d has wire type %d, which the format has not", field.Number, at, field.Wire)
		}
		if width > len(message)-at {
			return fmt.Errorf("protobuf field %d at %d runs past the message's end", field.Number, at)
		}
		if field.Wire != protoWireVarint {
			field.Body = message[at : at+width]
		}
		at += width
		if err := visit(field); err != nil {
			return err
		}
	}
	return nil
}

// protoVarintError says why Uvarint read no integer at at: read is 0 where the message ends inside it and negative
// where it overflows 64 bits.
func protoVarintError(at, read int) error {
	if read == 0 {
		return fmt.Errorf("protobuf integer at %d is truncated", at)
	}
	return fmt.Errorf("protobuf integer at %d overflows 64 bits", at)
}

func parsePieceEntry(body []byte) (UnigramPiece, int, error) {
	var out UnigramPiece
	kind := 0
	err := ProtoFields(body, func(field ProtoField) error {
		switch {
		case field.Number == pieceFieldText && field.Wire == protoWireBytes:
			out.Piece = string(field.Body)
		case field.Number == pieceFieldScore && field.Wire == protoWire32Bit:
			out.Score = float64(math.Float32frombits(binary.LittleEndian.Uint32(field.Body)))
		case field.Number == pieceFieldType && field.Wire == protoWireVarint:
			kind = int(field.Value)
		}
		return nil
	})
	if err != nil {
		return out, 0, err
	}
	if out.Piece == "" {
		return out, 0, fmt.Errorf("sentencepiece entry carries no piece string")
	}
	return out, kind, nil
}

// ReadSentencePieceModel parses a vendor tokenizer.model and derives the
// unknown piece id from the entry typed UNKNOWN rather than assuming an index.
func ReadSentencePieceModel(path string) ([]UnigramPiece, int, error) {
	raw, err := os.ReadFile(readnotes.Path(path))
	if err != nil {
		return nil, 0, err
	}
	var pieces []UnigramPiece
	unkID := -1
	err = ProtoFields(raw, func(field ProtoField) error {
		if field.Number != fieldPieces || field.Wire != protoWireBytes {
			return nil
		}
		piece, kind, err := parsePieceEntry(field.Body)
		if err != nil {
			return fmt.Errorf("piece %d: %w", len(pieces), err)
		}
		if kind == pieceTypeUnk && unkID < 0 {
			unkID = len(pieces)
		}
		pieces = append(pieces, piece)
		return nil
	})
	if err != nil {
		return nil, 0, fmt.Errorf("%s: %w", path, err)
	}
	if unkID < 0 {
		return nil, 0, fmt.Errorf("%s: no piece typed UNKNOWN, so the unk id cannot be derived", path)
	}
	return pieces, unkID, nil
}
