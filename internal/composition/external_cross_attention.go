package composition

import (
	"context"
	"errors"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/checked"
)

const (
	externalCrossAttentionDefinitionMediaType = "application/vnd.overgo.external-cross-attention-definition+json"
	externalCrossAttentionDefinitionSchema    = "overgo/external-cross-attention-definition/v1"
)

// ExternalCrossAttentionDefinition binds an adapter to explicit post-layer
// target seams and a bounded external source representation.
type ExternalCrossAttentionDefinition struct {
	Version          uint16      `json:"version"`
	Target           artifact.ID `json:"target"`
	Source           artifact.ID `json:"source"`
	Adapter          artifact.ID `json:"adapter"`
	Layers           []uint32    `json:"layers"`
	SourceChannels   uint64      `json:"source_channels"`
	HeadCount        uint64      `json:"head_count"`
	SourceTokenLimit uint64      `json:"source_token_limit"`
	ID               artifact.ID `json:"-"`
}

var externalCrossAttentionDefinitionCodec = sync.OnceValue(func() artifact.DocumentCodec[ExternalCrossAttentionDefinition] {
	return artifact.JSONDocumentCodec(
		"external cross-attention definition", artifact.KindProfile,
		externalCrossAttentionDefinitionMediaType, externalCrossAttentionDefinitionSchema,
		canonicalizeExternalCrossAttentionDefinition,
		func(value ExternalCrossAttentionDefinition) artifact.ID { return value.ID },
		func(value *ExternalCrossAttentionDefinition, id artifact.ID) { value.ID = id },
	)
})

// NewExternalCrossAttentionDefinition validates and identifies an immutable
// recipe authority.
func NewExternalCrossAttentionDefinition(value ExternalCrossAttentionDefinition) (ExternalCrossAttentionDefinition, error) {
	return externalCrossAttentionDefinitionCodec().NewInitial(value)
}

// ValidateIdentity verifies the exact definition content identity.
func (value ExternalCrossAttentionDefinition) ValidateIdentity() error {
	return externalCrossAttentionDefinitionCodec().ValidateIdentity(value)
}

// Content returns the canonical definition document.
func (value ExternalCrossAttentionDefinition) Content() (artifact.Content, error) {
	return externalCrossAttentionDefinitionCodec().Content(value)
}

// Lineage binds the definition to both models and adapter weights.
func (value ExternalCrossAttentionDefinition) Lineage() []artifact.Lineage {
	return artifact.DependencyLineage(value.ID, value.Source, value.Target, value.Adapter)
}

// LoadExternalCrossAttentionDefinition resolves exact immutable definition authority.
func LoadExternalCrossAttentionDefinition(
	ctx context.Context,
	reader artifact.Reader,
	id artifact.ID,
) (ExternalCrossAttentionDefinition, error) {
	value, err := externalCrossAttentionDefinitionCodec().Require(ctx, reader, id)
	if err != nil {
		return ExternalCrossAttentionDefinition{}, err
	}
	canonical, err := NewExternalCrossAttentionDefinition(value)
	if err != nil || canonical.ID != id {
		return ExternalCrossAttentionDefinition{}, errors.Join(
			err, errors.New("composition: external cross-attention definition authority differs"),
		)
	}
	return value, nil
}

func canonicalizeExternalCrossAttentionDefinition(value *ExternalCrossAttentionDefinition) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion ||
		value.Target.Kind() != artifact.KindModel || value.Source.Kind() != artifact.KindModel ||
		value.Target == value.Source || value.Adapter.Kind() != artifact.KindAdapter ||
		!checked.Nonzero(value.SourceChannels) || !checked.Nonzero(value.HeadCount) ||
		!checked.Nonzero(value.SourceTokenLimit) || !checked.Nonzero(len(value.Layers)) {
		return errors.New("composition: external cross-attention definition is invalid")
	}
	slices.Sort(value.Layers)
	if len(slices.Compact(slices.Clone(value.Layers))) != len(value.Layers) {
		return errors.New("composition: external cross-attention layer seam is duplicated")
	}
	return nil
}
