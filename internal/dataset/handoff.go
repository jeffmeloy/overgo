package dataset

import (
	"context"
	"errors"
	"slices"

	"overgo/internal/artifact"
)

const (
	// MixedReleaseAlias names the dataset used by local composition experiments.
	MixedReleaseAlias = "datasets/composition/release"
	// HandoffAlias names the proof published with that exact version.
	HandoffAlias = "datasets/composition/handoff"
)

// Handoff names the release and the runs consumers can inspect without opening any example.
type Handoff struct {
	Release      artifact.ID `json:"release"`
	Retrieval    artifact.ID `json:"retrieval_run"`
	Continuation artifact.ID `json:"continuation_run"`
	Greedy       artifact.ID `json:"greedy_run"`
	MOSS         artifact.ID `json:"moss_run"`
	Receipt      artifact.ID `json:"receipt,omitzero"`
}

var handoffContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/composition-handoff/v1"}

// Content encodes a complete proof and never includes its own identity.
func (h Handoff) Content() (artifact.Content, error) {
	if h.Release.Kind() != artifact.KindDataset {
		return artifact.Content{}, errors.New("dataset: incomplete handoff")
	}
	runs := [...]artifact.ID{h.Retrieval, h.Continuation, h.Greedy, h.MOSS}
	for i, run := range runs {
		if run.Kind() != artifact.KindRun || slices.Contains(runs[:i], run) {
			return artifact.Content{}, errors.New("dataset: missing or repeated consumer run")
		}
	}
	h.Receipt = artifact.ID{}
	return artifact.JSONContent(handoffContract, h)
}

// CurrentHandoff requires matching aliases. Nothing is current when neither has ever been published.
func CurrentHandoff(ctx context.Context, reader artifact.Reader) (*Handoff, error) {
	id, found, err := artifact.ResolveAlias(ctx, reader, HandoffAlias)
	if err != nil {
		return nil, err
	}
	release, exists, err := artifact.ResolveAlias(ctx, reader, MixedReleaseAlias)
	if err != nil {
		return nil, err
	}
	if !exists && !found {
		return nil, nil
	}
	if !exists || !found {
		return nil, errors.New("dataset: partial mixed release")
	}
	proof, err := artifact.RequireJSON[Handoff](ctx, reader, handoffContract, id)
	if err != nil {
		return nil, err
	}
	content, err := proof.Content()
	if err != nil || content.Descriptor.ID != id || proof.Release != release {
		return nil, errors.Join(err, errors.New("dataset: mixed release and proof disagree"))
	}
	version, ok, err := Load(ctx, reader, release)
	if err != nil || !ok || version.Type != TypeVersion {
		return nil, errors.Join(err, errors.New("dataset: mixed release is missing"))
	}
	proof.Receipt = id
	return &proof, nil
}
