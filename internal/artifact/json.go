package artifact

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"overgo/internal/strictjson"
)

const JSONMediaType = "application/json"

// JSONContract returns one typed JSON artifact schema.
func JSONContract(kind Kind, schema string) DocumentContract {
	return DocumentContract{Kind: kind, MediaType: JSONMediaType, Schema: schema}
}

// JSONContent encodes a bounded content-addressed JSON document.
func JSONContent(contract DocumentContract, value any) (Content, error) {
	payload, err := json.Marshal(value)
	if err != nil {
		return Content{}, err
	}
	return contract.ContentBytes(payload)
}

// RequireJSON reads the document id names, requires it present and stored under contract, and decodes it strictly.
// It is the one read of a contracted JSON document; a reader adds only what its own type checks.
func RequireJSON[T any](ctx context.Context, reader Reader, contract DocumentContract, id ID) (T, error) {
	content, found, err := ReadContent(ctx, reader, id)
	if err != nil {
		var zero T
		return zero, fmt.Errorf("artifact: read %s document %s: %w", contract.Schema, id, err)
	}
	if !found {
		var zero T
		return zero, fmt.Errorf("artifact: %s document %s is absent", contract.Schema, id)
	}
	return DecodeJSON[T](contract, content, id)
}

// DecodeJSON requires content to be the document id names stored under contract, and decodes it strictly.
func DecodeJSON[T any](contract DocumentContract, content Content, id ID) (T, error) {
	var value T
	if err := contract.ValidateContent(content, id); err != nil {
		return value, fmt.Errorf("artifact: %s document %s: %w", contract.Schema, id, err)
	}
	if err := strictjson.DecodeBytes(content.Data, &value); err != nil {
		var zero T
		return zero, fmt.Errorf("artifact: decode %s document %s: %w", contract.Schema, id, err)
	}
	return value, nil
}

// RequireCanonicalJSON is RequireJSON for a value its content identifies: the value must be valid, and its canonical
// JSON must be the stored document, so id names exactly the value returned.
func RequireCanonicalJSON[T interface{ Validate() error }](ctx context.Context, reader Reader, contract DocumentContract, id ID) (T, error) {
	value, err := RequireJSON[T](ctx, reader, contract, id)
	return canonicalJSON(contract, id, value, err)
}

// DecodeCanonicalJSON makes the same check on a document before publication.
func DecodeCanonicalJSON[T interface{ Validate() error }](contract DocumentContract, content Content) (T, error) {
	id := content.Descriptor.ID
	value, err := DecodeJSON[T](contract, content, id)
	return canonicalJSON(contract, id, value, err)
}

func canonicalJSON[T interface{ Validate() error }](contract DocumentContract, id ID, value T, err error) (T, error) {
	var zero T
	if err != nil {
		return zero, err
	}
	if err := value.Validate(); err != nil {
		return zero, fmt.Errorf("artifact: invalid %s document %s: %w", contract.Schema, id, err)
	}
	if canonical, err := JSONID(id.Kind(), value); err != nil || canonical != id {
		return zero, errors.Join(fmt.Errorf("artifact: %s document %s is not canonical", contract.Schema, id), err)
	}
	return value, nil
}
