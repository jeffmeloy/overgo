package artifact

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"strings"
)

const (
	idAlgorithm         = "sha256"
	digestBytes         = sha256.Size
	digestHex           = digestBytes * 2
	identifyBufferBytes = 1 << 20
)

// Kind defines durable artifact class.
type Kind uint8

const (
	KindInvalid Kind = iota
	KindModel
	KindTensorSet
	KindTokenizer
	KindProjector
	KindAdapter
	KindDataset
	KindDatasetShard
	KindCheckpoint
	KindRecipe
	KindOutput
	KindFile
	KindEvidence
	KindProfile
	KindRun
	KindEvaluation
	KindTensorInventory
	KindModelDefinition
	// KindDraft is a draft layer a model speculates its decoding through (Flash-Next's MTP layer).
	KindDraft
)

var kindNames = [...]string{
	KindInvalid:         "invalid",
	KindModel:           "model",
	KindTensorSet:       "tensor-set",
	KindTokenizer:       "tokenizer",
	KindProjector:       "projector",
	KindAdapter:         "adapter",
	KindDataset:         "dataset",
	KindDatasetShard:    "dataset-shard",
	KindCheckpoint:      "checkpoint",
	KindRecipe:          "recipe",
	KindOutput:          "output",
	KindFile:            "file",
	KindEvidence:        "evidence",
	KindProfile:         "profile",
	KindRun:             "run",
	KindEvaluation:      "evaluation",
	KindTensorInventory: "tensor-inventory",
	KindModelDefinition: "model-definition",
	KindDraft:           "draft",
}

func (k Kind) String() string {
	if int(k) >= len(kindNames) {
		return kindNames[KindInvalid]
	}
	return kindNames[k]
}

func ParseKind(value string) (Kind, error) {
	for kind, name := range kindNames {
		if kind > 0 && value == name {
			return Kind(kind), nil
		}
	}
	return KindInvalid, fmt.Errorf("artifact: unknown kind %q", value)
}

// ID defines kind-qualified SHA-256 content identity.
type ID struct {
	kind   Kind
	digest [digestBytes]byte
}

// CompareID orders by kind, then digest.
func CompareID(left, right ID) int {
	if order := cmp.Compare(left.kind, right.kind); order != 0 {
		return order
	}
	return bytes.Compare(left.digest[:], right.digest[:])
}

func NewID(kind Kind, digest [digestBytes]byte) (ID, error) {
	if kind == KindInvalid || int(kind) >= len(kindNames) {
		return ID{}, errors.New("artifact: invalid kind")
	}
	return ID{kind: kind, digest: digest}, nil
}

func IdentifyBytes(kind Kind, data []byte) (ID, error) {
	return NewID(kind, sha256.Sum256(data))
}

// JSONID hashes canonical encoding/json output.
func JSONID(kind Kind, value any) (ID, error) {
	data, err := json.Marshal(value)
	if err == nil {
		return IdentifyBytes(kind, data)
	}
	return ID{}, err
}

// ErrContentMismatch marks bytes that do not carry the identity they were
// claimed under.
var ErrContentMismatch = errors.New("artifact: content does not match its claimed identity")

// Hasher computes an identity as its content is written in order: the same ID
// Identify returns for the same bytes, however they are cut into writes.
type Hasher struct {
	kind  Kind
	hash  hash.Hash
	count uint64
}

// NewHasher starts the identity of content of the given kind.
func NewHasher(kind Kind) (*Hasher, error) {
	if kind == KindInvalid || int(kind) >= len(kindNames) {
		return nil, errors.New("artifact: invalid kind")
	}
	return &Hasher{kind: kind, hash: sha256.New()}, nil
}

// Write adds content; it never fails.
func (h *Hasher) Write(data []byte) (int, error) {
	h.count += uint64(len(data))
	return h.hash.Write(data)
}

// ID returns the identity and the byte count of everything written so far.
func (h *Hasher) ID() (ID, uint64) {
	var digest [digestBytes]byte
	copy(digest[:], h.hash.Sum(nil))
	return ID{kind: h.kind, digest: digest}, h.count
}

func Identify(kind Kind, reader io.Reader) (ID, uint64, error) {
	if reader == nil {
		return ID{}, 0, errors.New("artifact: nil content reader")
	}
	hasher, err := NewHasher(kind)
	if err != nil {
		return ID{}, 0, err
	}
	// Keep reads at the requested size even when the source implements
	// WriterTo, whose own copy can use a smaller buffer.
	if _, err := io.CopyBuffer(hasher, struct{ io.Reader }{reader}, make([]byte, identifyBufferBytes)); err != nil {
		return ID{}, 0, fmt.Errorf("artifact: hash content: %w", err)
	}
	id, count := hasher.ID()
	return id, count, nil
}

func ParseID(value string) (ID, error) {
	kindText, rest, _ := strings.Cut(value, ":")
	algorithm, digestText, found := strings.Cut(rest, ":")
	if !found || algorithm != idAlgorithm || len(digestText) != digestHex {
		return ID{}, fmt.Errorf("%w %q", ErrInvalidID, value)
	}
	kind, err := ParseKind(kindText)
	if err != nil {
		return ID{}, fmt.Errorf("%w: %w", ErrInvalidID, err)
	}
	// The digest decodes into the identity itself: a store open parses
	// every identity it holds.
	var digest [digestBytes]byte
	if _, err := hex.Decode(digest[:], []byte(digestText)); err != nil {
		return ID{}, fmt.Errorf("%w digest: %w", ErrInvalidID, err)
	}
	return ID{kind: kind, digest: digest}, nil
}

// ErrInvalidID is ParseID's refusal of text that spells no identity: every failure of it, so a caller that reads text
// that may be an identity tells one from other text.
var ErrInvalidID = errors.New("artifact: invalid ID")

func (id ID) Valid() bool {
	return id.kind != KindInvalid && int(id.kind) < len(kindNames)
}

func (id ID) Kind() Kind {
	return id.kind
}

// Digest is the identity's digest, the bytes DigestHex spells: a binary record carries it beside the kind (NewID).
func (id ID) Digest() [digestBytes]byte {
	return id.digest
}

// DigestHex returns the filesystem-safe digest portion of a valid identity.
func (id ID) DigestHex() string {
	if !id.Valid() {
		return ""
	}
	return hex.EncodeToString(id.digest[:])
}

// ValidHexDigest reports whether value is a hex encoding of a sha256 digest.
// It is the shared predicate manifests, records and closure evidence use
// instead of each re-deriving the decode-and-length test.
func ValidHexDigest(value string) bool {
	decoded, err := hex.DecodeString(value)
	return err == nil && len(decoded) == digestBytes
}

func (id ID) String() string {
	if !id.Valid() {
		return ""
	}
	return id.kind.String() + ":" + idAlgorithm + ":" + id.DigestHex()
}

func (id ID) MarshalText() ([]byte, error) {
	if !id.Valid() {
		return nil, errors.New("artifact: invalid ID")
	}
	return []byte(id.String()), nil
}

func (id *ID) UnmarshalText(data []byte) error {
	return unmarshalParsedText(id, data, ParseID, "ID")
}

func (id ID) MarshalJSON() ([]byte, error) {
	text, err := id.MarshalText()
	if err != nil {
		return nil, err
	}
	return json.Marshal(string(text))
}

func (id *ID) UnmarshalJSON(data []byte) error {
	// An identity never needs escaping, so a plain quoted one is parsed in
	// place; anything else goes through the JSON decoder and its errors.
	if inner, quoted := bytes.CutPrefix(data, []byte{'"'}); quoted {
		if inner, quoted = bytes.CutSuffix(inner, []byte{'"'}); quoted && bytes.IndexByte(inner, '\\') < 0 {
			return id.UnmarshalText(inner)
		}
	}
	var value string
	if err := json.Unmarshal(data, &value); err != nil {
		return fmt.Errorf("artifact: decode ID: %w", err)
	}
	return id.UnmarshalText([]byte(value))
}
