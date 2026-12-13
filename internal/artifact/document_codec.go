package artifact

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"

	"overgo/internal/strictjson"
)

// DocumentCodec defines canonical typed lifecycle.
type DocumentCodec[T any] struct {
	Name         string
	Contract     DocumentContract
	ContractFor  func(T) DocumentContract
	Decode       func([]byte, *T) error
	Encode       func(T) ([]byte, error)
	Canonicalize func(*T) error
	Clone        func(T) T
	Identity     func(T) ID
	SetIdentity  func(*T, ID)
	// cloneOnlyCopies <=> Clone is DeepCopy, so a value nothing else holds is its own copy and Clone is skipped for it.
	cloneOnlyCopies bool
}

// JSONDocumentCodec returns a strict JSON codec with a caller-owned schema that copies a value by DeepCopy.
func JSONDocumentCodec[T any](
	name string,
	kind Kind,
	mediaType, schema string,
	canonicalize func(*T) error,
	identity func(T) ID,
	setIdentity func(*T, ID),
) DocumentCodec[T] {
	return DocumentCodec[T]{
		Name: name,
		Contract: DocumentContract{
			Kind: kind, MediaType: mediaType, Schema: schema,
		},
		Decode:          func(data []byte, value *T) error { return strictjson.DecodeBytes(data, value) },
		Encode:          func(value T) ([]byte, error) { return json.Marshal(value) },
		Canonicalize:    canonicalize,
		Clone:           DeepCopy[T](),
		Identity:        identity,
		SetIdentity:     setIdentity,
		cloneOnlyCopies: true,
	}
}

// WithClone returns the codec with clone in place of its copy.
//   - clone != DeepCopy <=> the copy also normalizes the value, and that normalization is part of the document's canonical form.
func (c DocumentCodec[T]) WithClone(clone func(T) T) DocumentCodec[T] {
	c.Clone, c.cloneOnlyCopies = clone, false
	return c
}

// NewInitial identifies a fresh document: the canonical Version field is
// stamped to the initial document version before canonical identification,
// and any prior identity is discarded by the canonical pass. This is the
// shared constructor for every typed record — new document types delegate
// here instead of restating the stamp.
func (c DocumentCodec[T]) NewInitial(value T) (T, error) {
	field := reflect.ValueOf(&value).Elem().FieldByName("Version")
	if !field.IsValid() || !field.CanSet() || field.Kind() != reflect.Uint16 {
		var zero T
		return zero, fmt.Errorf("%s: document has no settable uint16 Version field", c.Name)
	}
	field.SetUint(uint64(InitialDocumentVersion))
	return c.New(value)
}

func (c DocumentCodec[T]) New(value T) (T, error) {
	if err := c.validate(); err != nil {
		return value, err
	}
	value, data, contract, err := c.canonical(value, false)
	if err != nil {
		return value, err
	}
	id, err := contract.Identify(data)
	if err != nil {
		return value, err
	}
	c.SetIdentity(&value, id)
	return value, nil
}

func (c DocumentCodec[T]) Parse(data []byte) (T, error) {
	if err := c.validate(); err != nil {
		var zero T
		return zero, err
	}
	value, canonical, contract, err := c.parseCanonical(data)
	if err != nil {
		return value, err
	}
	id, err := contract.Identify(canonical)
	if err != nil {
		return value, err
	}
	c.SetIdentity(&value, id)
	return value, nil
}

// Read returns a validated typed document without an intermediate content clone.
func (c DocumentCodec[T]) Read(ctx context.Context, reader Reader, id ID) (T, bool, error) {
	var zero T
	if err := c.validate(); err != nil {
		return zero, false, err
	}
	if ctx == nil || reader == nil {
		return zero, false, errors.New("artifact: nil document reader or context")
	}
	if err := ctx.Err(); err != nil {
		return zero, false, err
	}
	content, ok, err := ReadContent(ctx, reader, id)
	if err != nil || !ok {
		return zero, ok, err
	}
	value, _, contract, err := c.parseCanonical(content.Data)
	if err != nil {
		return zero, false, err
	}
	if err := contract.validateDescriptor(content.Descriptor, id); err != nil {
		return zero, false, fmt.Errorf("artifact: read document: %w", err)
	}
	c.SetIdentity(&value, id)
	return value, true, nil
}

// Require returns a validated typed document and rejects absence.
func (c DocumentCodec[T]) Require(ctx context.Context, reader Reader, id ID) (T, error) {
	value, ok, err := c.Read(ctx, reader, id)
	if err != nil {
		return value, err
	}
	if !ok {
		return value, fmt.Errorf("%s: %w", c.Name, ErrDocumentAbsent)
	}
	return value, nil
}

// ErrDocumentAbsent is Require's refusal of a document the store does not hold.
var ErrDocumentAbsent = errors.New("document is absent")

// RequireVerified requires one canonical document and applies its owner's
// stored-authority verification before returning it.
func (c DocumentCodec[T]) RequireVerified(
	ctx context.Context,
	reader Reader,
	id ID,
	verify func(context.Context, Reader, T) error,
) (T, error) {
	var zero T
	if verify == nil {
		return zero, errors.New("artifact: nil document verifier")
	}
	value, err := c.Require(ctx, reader, id)
	if err != nil {
		return zero, err
	}
	if err := verify(ctx, reader, c.Clone(value)); err != nil {
		return zero, err
	}
	return value, nil
}

// RequireExactLineage loads one canonical document, verifies that its stored
// dependency edges equal the owner-derived closure, and requires every parent
// to remain resolvable. Added, omitted, duplicated, or dangling authority is
// rejected before the document is returned.
func (c DocumentCodec[T]) RequireExactLineage(
	ctx context.Context,
	reader Reader,
	id ID,
	lineage func(T) []Lineage,
) (T, error) {
	var zero T
	if lineage == nil {
		return zero, errors.New("artifact: nil document lineage")
	}
	value, err := c.Require(ctx, reader, id)
	if err != nil {
		return zero, err
	}
	expected := lineage(c.Clone(value))
	stored, err := reader.Parents(ctx, id)
	if err != nil {
		return zero, err
	}
	if len(stored) != len(expected) {
		return zero, fmt.Errorf("%s: stored lineage differs", c.Name)
	}
	for _, edge := range expected {
		if edge.Child != id || edge.Relation != RelationDependsOn || !slices.Contains(stored, edge) {
			return zero, fmt.Errorf("%s: stored lineage differs", c.Name)
		}
		if _, found, requireErr := reader.Artifact(ctx, edge.Parent); requireErr != nil || !found {
			return zero, errors.Join(fmt.Errorf("%s: lineage parent is absent", c.Name), requireErr)
		}
	}
	return value, nil
}

// Resolve requires the typed document targeted by one alias.
func (c DocumentCodec[T]) Resolve(ctx context.Context, reader Reader, alias string) (T, bool, error) {
	var zero T
	id, found, err := ResolveAlias(ctx, reader, alias)
	if err != nil || !found {
		return zero, found, err
	}
	value, err := c.Require(ctx, reader, id)
	return value, true, err
}

// Normalize converts external bytes to a canonical value and identity bytes.
func (c DocumentCodec[T]) Normalize(data []byte) (T, []byte, error) {
	var decoded T
	if err := c.validate(); err != nil {
		return decoded, nil, err
	}
	if err := c.Decode(data, &decoded); err != nil {
		return decoded, nil, fmt.Errorf("%s: decode document: %w", c.Name, err)
	}
	value, canonical, contract, err := c.canonical(decoded, true)
	if err != nil {
		return decoded, nil, err
	}
	id, err := contract.Identify(canonical)
	if err != nil {
		return decoded, nil, err
	}
	c.SetIdentity(&value, id)
	return value, canonical, nil
}

func (c DocumentCodec[T]) ValidateIdentity(value T) error {
	_, _, err := c.validated(value)
	return err
}

func (c DocumentCodec[T]) validated(value T) ([]byte, DocumentContract, error) {
	if err := c.validate(); err != nil {
		return nil, DocumentContract{}, err
	}
	id := c.Identity(value)
	canonical, data, contract, err := c.canonical(value, false)
	if err != nil {
		return nil, DocumentContract{}, err
	}
	c.SetIdentity(&canonical, id)
	if id.Kind() != contract.Kind {
		return nil, DocumentContract{}, fmt.Errorf("%s: invalid document identity", c.Name)
	}
	if !reflect.DeepEqual(value, canonical) {
		return nil, DocumentContract{}, fmt.Errorf("%s: document is not canonical", c.Name)
	}
	if err := contract.ValidateIdentity(id, data); err != nil {
		return nil, DocumentContract{}, fmt.Errorf("%s: document identity mismatch", c.Name)
	}
	return data, contract, nil
}

func (c DocumentCodec[T]) ContentBytes(value T) ([]byte, error) {
	data, _, err := c.validated(value)
	return data, err
}

func (c DocumentCodec[T]) Content(value T) (Content, error) {
	id := c.Identity(value)
	data, contract, err := c.validated(value)
	if err != nil {
		return Content{}, err
	}
	return contract.Content(id, data)
}

// Batch returns one canonical document with its publication edges.
func (c DocumentCodec[T]) Batch(key string, value T, lineage []Lineage, aliases []AliasBinding) (Batch, error) {
	content, err := c.Content(value)
	if err != nil {
		return Batch{}, err
	}
	return NewDocumentBatch(key, []Content{content}, lineage, aliases)
}

// DependentBatch returns one canonical document that depends on each of parents, and binds no alias.
func (c DocumentCodec[T]) DependentBatch(key string, value T, parents ...ID) (Batch, error) {
	return c.Batch(key, value, DependencyLineage(c.Identity(value), parents...), nil)
}

// canonical returns value's canonical form and its encoding.
//   - owned <=> nothing else holds value, as with a value just decoded, so only a Clone that also normalizes runs on it
func (c DocumentCodec[T]) canonical(value T, owned bool) (T, []byte, DocumentContract, error) {
	if !owned || !c.cloneOnlyCopies {
		value = c.Clone(value)
	}
	c.SetIdentity(&value, ID{})
	if err := c.Canonicalize(&value); err != nil {
		return value, nil, DocumentContract{}, err
	}
	data, err := c.Encode(value)
	if err != nil {
		return value, nil, DocumentContract{}, err
	}
	return value, data, c.contract(value), nil
}

func (c DocumentCodec[T]) parseCanonical(data []byte) (T, []byte, DocumentContract, error) {
	var decoded T
	if err := c.Decode(data, &decoded); err != nil {
		return decoded, nil, DocumentContract{}, fmt.Errorf("%s: decode document: %w", c.Name, err)
	}
	value, canonical, contract, err := c.canonical(decoded, true)
	if err != nil {
		return decoded, nil, DocumentContract{}, err
	}
	if !bytes.Equal(canonical, data) {
		return decoded, nil, DocumentContract{}, fmt.Errorf("%s: non-canonical document", c.Name)
	}
	return value, canonical, contract, nil
}

func (c DocumentCodec[T]) validate() error {
	if c.Name == "" || c.Decode == nil || c.Encode == nil || c.Canonicalize == nil || c.Clone == nil ||
		c.Identity == nil || c.SetIdentity == nil || c.Contract.Kind == KindInvalid && c.ContractFor == nil {
		return errors.New("artifact: incomplete document codec")
	}
	return nil
}

func (c DocumentCodec[T]) contract(value T) DocumentContract {
	if c.ContractFor != nil {
		return c.ContractFor(value)
	}
	return c.Contract
}
