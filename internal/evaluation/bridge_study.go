package evaluation

import (
	"errors"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/runrecord"
)

// BridgeStudy carries an offline replay on one frozen control slice.
// Its fixed-order pass supplies the complete search budget.
type BridgeStudy struct {
	Slice  ControlSliceInputs        `json:"slice"`
	Pass   runrecord.ResourceFitness `json:"pass"`
	Replay composition.BridgeReplay  `json:"replay"`
}

// BridgeStudyResult identifies both the declaration and the full recording
// including failed fits. Replay never changes a recipe or starts a search.
type BridgeStudyResult struct {
	Slice artifact.ID `json:"slice"`
	Input artifact.ID `json:"input"`
	composition.BridgeReport
}

// ReplayDevelopment admits only the declared development cases. Draws
// cannot name their own families, views, controls or search budget.
func (s BridgeStudy) ReplayDevelopment() (BridgeStudyResult, error) {
	slice, err := FreezeControlSlice(s.Slice)
	if err != nil {
		return BridgeStudyResult{}, err
	}
	cap, err := slice.SearchCap(s.Pass)
	if err != nil {
		return BridgeStudyResult{}, err
	}
	if s.Pass.Scope.Surface != runrecord.SurfaceEvaluation {
		return BridgeStudyResult{}, errors.New("evaluation: expected a fixed-order evaluation pass")
	}
	d := slice.Declaration
	development := map[artifact.ID]string{}
	for _, f := range d.Families {
		if f.View != composition.DevelopmentView.View() {
			continue
		}
		for _, id := range f.Cases {
			development[id] = f.Family
		}
	}
	report, err := s.Replay.Replay(development, d.Protocol.Pool, d.Native.Model, d.Control.Model, len(d.Protocol.Progression), cap)
	if err != nil {
		return BridgeStudyResult{}, err
	}
	input, err := artifact.JSONID(artifact.KindEvidence, s)
	if err != nil {
		return BridgeStudyResult{}, err
	}
	return BridgeStudyResult{Slice: d.ID, Input: input, BridgeReport: report}, nil
}
