package composition

import (
	"errors"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
)

// PilotBaseline freezes the common inputs of the explicit bridge and the folded projection.
// Slice identifies the sealed case digests, protocol and budget. Handoff binds both text suites,
// the released role memberships and the native run. Retrieval supplies no image labels.
type PilotBaseline struct {
	Handoff     artifact.ID                  `json:"handoff"`
	Slice       artifact.ID                  `json:"slice"`
	Kernels     artifact.ID                  `json:"kernels"`
	Native      artifact.ID                  `json:"native_receipt"`
	Generator   artifact.ID                  `json:"generator"`
	Donor       artifact.ID                  `json:"donor"`
	DonorPolicy artifact.ID                  `json:"donor_policy"`
	Source      artifact.ID                  `json:"source_contract"`
	Target      artifact.ID                  `json:"target_contract"`
	Site        modelrecipe.ConditioningSite `json:"site"`
}

var pilotContract = artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/conditioning-pilot/v2"}

// Freeze compares a freshly reconstructed baseline with the published handoff and any earlier freeze.
// A replay can never silently switch weight, policy, source, protocol or kernel identities.
func (p PilotBaseline) Freeze(current artifact.ID, prior artifact.ID) (artifact.Content, error) {
	if current.Kind() != artifact.KindEvidence || current != p.Handoff {
		return artifact.Content{}, errors.New("composition: missing or stale qualified handoff")
	}
	if p.Kernels.Kind() != artifact.KindFile || p.Slice.Kind() != artifact.KindProfile || p.Native.Kind() != artifact.KindEvidence ||
		p.Generator.Kind() != artifact.KindRecipe || p.Donor.Kind() != artifact.KindRecipe || p.Generator == p.Donor || p.DonorPolicy.Kind() != artifact.KindProfile ||
		p.Source.Kind() != artifact.KindProfile || p.Target.Kind() != artifact.KindProfile || p.Source == p.Target ||
		p.Site.Weight.Kind() != artifact.KindTensorSet || p.Site.Name == "" || p.Site.Inputs == 0 || p.Site.Outputs == 0 {
		return artifact.Content{}, errors.New("composition: incomplete conditioning baseline")
	}
	content, err := artifact.JSONContent(pilotContract, p)
	if err != nil || prior.Valid() && prior != content.Descriptor.ID {
		return artifact.Content{}, errors.Join(err, errors.New("composition: pilot baseline changed"))
	}
	return content, nil
}

// SealFallback fixes every request to the native recipe when no bridge
// survived a complete development pass. A fit still needs packaging and
// calibration before an audit and cannot be closed as a decline.
func (p PilotBaseline) SealFallback(current, baseline, search, pass artifact.ID, limit, used time.Duration, fitness []CompositeFitnessVerdict) (artifact.Content, error) {
	if _, err := p.Freeze(current, baseline); err != nil {
		return artifact.Content{}, err
	}
	if !baseline.Valid() || search.Kind() != artifact.KindEvidence || pass.Kind() != artifact.KindEvidence || search == pass ||
		limit <= 0 || used != limit || len(fitness) == 0 {
		return artifact.Content{}, errors.New("composition: incomplete or over-budget development search")
	}
	seen := map[artifact.ID]bool{}
	for _, v := range fitness {
		for _, gain := range v.Improved {
			if slices.Contains(v.Regressed, gain) {
				return artifact.Content{}, errors.New("composition: conflicting pilot outcomes on the same measure")
			}
		}
		if v.Evaluation != pass || v.Composite.Kind() != artifact.KindModel || seen[v.Composite] || v.Fit ||
			len(v.Improved) > 0 && len(v.Regressed) == 0 {
			return artifact.Content{}, errors.New("composition: changed evidence or eligible bridge requires calibration")
		}
		seen[v.Composite] = true
	}
	return artifact.JSONContent(artifact.JSONContract(artifact.KindProfile, "overgo/pilot-native-fallback/v1"), struct {
		Baseline       artifact.ID               `json:"baseline"`
		Search         artifact.ID               `json:"search"`
		Pass           artifact.ID               `json:"pass"`
		Representation string                    `json:"representation"`
		Fallback       artifact.ID               `json:"fallback"`
		Limit          time.Duration             `json:"limit_ns"`
		Used           time.Duration             `json:"used_ns"`
		Fitness        []CompositeFitnessVerdict `json:"fitness"`
	}{baseline, search, pass, "native", p.Generator, limit, used, fitness})
}
