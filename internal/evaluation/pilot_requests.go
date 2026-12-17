package evaluation

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/recipe"
)

// A pilotEncoder returns the rendered bytes, token IDs and cumulative byte ends of one prompt.
type pilotEncoder func(string) (string, []int, []int, error)

type pilotSequence struct {
	IDs  []int `json:"ids"`
	Ends []int `json:"ends"`
}

type pilotPair struct {
	Case   artifact.ID   `json:"case,omitzero"`
	Native pilotSequence `json:"native"`
	Donor  pilotSequence `json:"donor"`
	composition.TokenAlignment
}

type pilotRequests struct {
	Baseline    artifact.ID `json:"baseline"`
	Negative    pilotPair   `json:"negative"`
	Fit         []pilotPair `json:"fit"`
	Development []pilotPair `json:"development"`
}

func (encode pilotEncoder) read(prompt string) (string, pilotSequence, error) {
	text, ids, ends, err := encode(prompt)
	if err != nil {
		return "", pilotSequence{}, err
	}
	if len(ids) == 0 || len(ids) != len(ends) || ends[len(ends)-1] != len(text) || slices.Min(ids) < 0 {
		return "", pilotSequence{}, errors.New("evaluation: missing or truncated conditioning rows")
	}
	return text, pilotSequence{slices.Clone(ids), slices.Clone(ends)}, nil
}

// requests walks only the two open views. The empty negative prompt is a control,
// never another fit example. The linear bridge requires a row for every native position.
func (slice ControlSlice) requests(baseline artifact.ID, native, donor pilotEncoder) (pilotRequests, error) {
	if baseline.Kind() != artifact.KindProfile {
		return pilotRequests{}, errors.New("evaluation: incomplete pilot inputs")
	}
	result := pilotRequests{Baseline: baseline}
	var err error
	result.Negative, err = slice.tokenize(native, donor, pilotRole{composition.FitView, &result.Fit}, pilotRole{composition.DevelopmentView, &result.Development})
	return result, err
}

type pilotRole struct {
	view composition.SearchView
	out  *[]pilotPair
}

func (slice ControlSlice) tokenize(native, donor pilotEncoder, roles ...pilotRole) (pilotPair, error) {
	if native == nil || donor == nil {
		return pilotPair{}, errors.New("evaluation: missing pilot encoder")
	}
	if err := controlSliceCodec().ValidateIdentity(slice.Declaration); err != nil {
		return pilotPair{}, err
	}
	var witness string
	pair := func(prompt string) (pilotPair, error) {
		a, n, err := native.read(prompt)
		if err != nil {
			return pilotPair{}, err
		}
		b, d, err := donor.read(prompt)
		if err != nil {
			return pilotPair{}, err
		}
		if a != b {
			return pilotPair{}, errors.New("evaluation: donor and native rendered different text")
		}
		if prompt == "" {
			witness = a
		}
		match, err := composition.AlignTokens(prompt, a, witness, d.Ends, n.Ends)
		if err != nil {
			return pilotPair{}, err
		}
		if len(match.Excluded) != 0 || prompt != "" && !slices.Contains(match.Content, true) {
			return pilotPair{}, fmt.Errorf("evaluation: incomplete conditioning alignment: %v", match.Excluded)
		}
		return pilotPair{Native: n, Donor: d, TokenAlignment: match}, nil
	}
	negative, err := pair("")
	if err != nil {
		return pilotPair{}, err
	}
	for _, role := range roles {
		var expected []artifact.ID
		for _, family := range slice.Declaration.Families {
			if family.View == role.view.View() {
				expected = append(expected, family.Cases...)
			}
		}
		cases := slice.Cases(role.view)
		if len(cases) == 0 || len(cases) != len(expected) {
			return pilotPair{}, errors.New("evaluation: incomplete open role")
		}
		for i, c := range cases {
			digest, err := artifact.JSONID(artifact.KindEvidence, c)
			if err != nil || digest != expected[i] || c.Prompt == "" {
				return pilotPair{}, errors.Join(err, errors.New("evaluation: prompt outside frozen role"))
			}
			bound, err := pair(c.Prompt)
			if err != nil {
				return pilotPair{}, fmt.Errorf("evaluation: %s case %s: %w", role.view.View(), digest, err)
			}
			bound.Case = digest
			*role.out = append(*role.out, bound)
		}
	}
	return negative, nil
}

var requestContract = artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/conditioning-requests/v1"}

// RecordPilotRequests binds both processors to the just-replayed baseline before capture.
func (q *QualifiedRelease) RecordPilotRequests(ctx context.Context, store artifact.Repository, local recipe.Definition, native, donor pilotEncoder) (artifact.ID, error) {
	q.requests = artifact.ID{}
	d := q.slice.Declaration
	baseline := q.baseline
	definition, found := local.PrimaryDependency(recipe.DependencyDefinition)
	if !found || local.ValidateIdentity() != nil || definition != q.donor || local.ID != d.Control.Recipe || local.Model != d.Control.Model {
		return artifact.ID{}, errors.New("evaluation: local donor differs from the frozen control")
	}
	requests, err := q.slice.requests(baseline, native, donor)
	if err != nil {
		return artifact.ID{}, err
	}
	content, err := artifact.JSONContent(requestContract, requests)
	if err != nil {
		return artifact.ID{}, err
	}
	id := content.Descriptor.ID
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/conditioning-requests/" + id.String(), Contents: []artifact.Content{content}, Lineage: artifact.DependencyLineage(id, baseline, d.ID, definition)})
	if err == nil {
		q.requests = id
	}
	return id, err
}
