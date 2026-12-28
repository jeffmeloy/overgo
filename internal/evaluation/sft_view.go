package evaluation

import (
	"errors"
	"fmt"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/recipecontract"
	"overgo/internal/trainingprogram"
)

const (
	sftEvaluationViewMediaType = "application/vnd.overgo.sft-evaluation-view+json"
	sftEvaluationViewSchema    = "overgo/sft-evaluation-view/v1"
)

var sftEvaluationViewCodec = sync.OnceValue(func() artifact.DocumentCodec[SFTEvaluationView] {
	return artifact.JSONDocumentCodec(
		"SFT evaluation view", artifact.KindProfile, sftEvaluationViewMediaType, sftEvaluationViewSchema,
		canonicalizeSFTEvaluationView, func(value SFTEvaluationView) artifact.ID { return value.ID },
		func(value *SFTEvaluationView, id artifact.ID) { value.ID = id },
	)
})

// SFTEvaluationView binds an objective to its training membership and a disjoint held-out membership.
type SFTEvaluationView struct {
	ID                 artifact.ID                      `json:"-"`
	Version            uint16                           `json:"version"`
	Objective          artifact.ID                      `json:"objective"`
	Dataset            artifact.ID                      `json:"dataset"`
	TrainingMembership artifact.ID                      `json:"training_membership"`
	HeldoutMembership  artifact.ID                      `json:"heldout_membership"`
	Processors         []artifact.ID                    `json:"processors"`
	Projectors         []artifact.ID                    `json:"projectors,omitempty"`
	Codecs             []artifact.ID                    `json:"codecs,omitempty"`
	Signature          recipecontract.ModalitySignature `json:"signature"`
	Records            []dataset.Record                 `json:"records"`
}

// CheckHeldoutDesign admits a new comparison before training or scoring.
// Historical views still compile with their original, identity-ordered
// prefix so even an underpowered verdict can be reconstructed.
func CheckHeldoutDesign(heldout dataset.Membership, bound uint32) error {
	scored := heldoutRecords(heldout, bound)
	groups := make(map[string]bool)
	for _, r := range scored {
		groups[r.Group] = true
	}
	for _, r := range heldout.Records[len(scored):] {
		if groups[r.Group] {
			return fmt.Errorf("evaluation: held-out record cap %d cuts group %q", bound, r.Group)
		}
	}
	if p := HeldoutPower(len(groups), 0); p.Wins == 0 {
		return fmt.Errorf("evaluation: %d held-out records in %d groups, need at least %d independent groups at alpha %g: %s", len(scored), len(groups), MinimumHeldoutGroups(), p.Alpha, p.Reason)
	}
	return nil
}

func heldoutRecords(heldout dataset.Membership, bound uint32) []dataset.Record {
	if bound > 0 && uint64(bound) < uint64(len(heldout.Records)) {
		return heldout.Records[:bound]
	}
	return heldout.Records
}

// CompileSFTEvaluationView binds an objective to isolated training and held-out datasets.
func CompileSFTEvaluationView(
	objective trainingprogram.ObjectiveDocument,
	training, heldout dataset.Membership,
) (SFTEvaluationView, error) {
	if _, err := objective.Content(); err != nil {
		return SFTEvaluationView{}, err
	}
	if err := training.ValidateIdentity(); err != nil {
		return SFTEvaluationView{}, err
	}
	if err := heldout.ValidateIdentity(); err != nil {
		return SFTEvaluationView{}, err
	}
	if objective.Split != training.ID || objective.Dataset != training.Source || heldout.Source != objective.Dataset ||
		heldout.ID == training.ID || len(heldout.Records) == 0 {
		return SFTEvaluationView{}, errors.New("evaluation: held-out membership differs from training authority")
	}
	if err := dataset.ValidateSplitIsolation([]dataset.Membership{training, heldout}); err != nil {
		return SFTEvaluationView{}, err
	}
	// A bounded objective is judged on its first held-out records by
	// identity, the order a membership keeps them in: a subset no score
	// chose.
	records := slices.Clone(heldoutRecords(heldout, objective.HeldoutRecords))
	return sftEvaluationViewCodec().NewInitial(SFTEvaluationView{
		Objective: objective.ID, Dataset: objective.Dataset,
		TrainingMembership: training.ID, HeldoutMembership: heldout.ID,
		Processors: slices.Clone(objective.Processors), Projectors: slices.Clone(objective.Projectors),
		Codecs: slices.Clone(objective.Codecs), Signature: objective.Signature.Clone(),
		Records: records,
	})
}

// Content encodes the view as its canonical artifact document.
func (view SFTEvaluationView) Content() (artifact.Content, error) {
	return sftEvaluationViewCodec().Content(view)
}

// Batch stages the view with lineage to its objective, dataset, memberships, and components.
func (view SFTEvaluationView) Batch(key string) (artifact.Batch, error) {
	parents := []artifact.ID{
		view.Objective, view.Dataset, view.TrainingMembership, view.HeldoutMembership,
	}
	parents = append(parents, view.Processors...)
	parents = append(parents, view.Projectors...)
	parents = append(parents, view.Codecs...)
	return sftEvaluationViewCodec().DependentBatch(key, view, parents...)
}

func canonicalizeSFTEvaluationView(view *SFTEvaluationView) error {
	if view == nil || view.Version != artifact.InitialDocumentVersion || view.Objective.Kind() != artifact.KindProfile ||
		view.Dataset.Kind() != artifact.KindDataset || view.TrainingMembership.Kind() != artifact.KindDatasetShard ||
		view.HeldoutMembership.Kind() != artifact.KindDatasetShard || view.TrainingMembership == view.HeldoutMembership ||
		len(view.Processors) == 0 || len(view.Records) == 0 || view.Signature.Validate() != nil {
		return errors.New("evaluation: invalid SFT evaluation view")
	}
	for _, declaration := range []struct {
		ids  []artifact.ID
		kind artifact.Kind
	}{{view.Processors, artifact.KindProfile}, {view.Projectors, artifact.KindProjector}, {view.Codecs, artifact.KindProfile}} {
		for index, id := range declaration.ids {
			if id.Kind() != declaration.kind || index > 0 && declaration.ids[index-1] == id {
				return errors.New("evaluation: invalid SFT component identity")
			}
		}
	}
	for index, record := range view.Records {
		if record.ID == "" || record.Group == "" || index > 0 && view.Records[index-1].ID >= record.ID {
			return errors.New("evaluation: invalid SFT held-out record")
		}
	}
	return nil
}

// viewHoldsCases checks that a target suite of one kind has a case for each of the held-out view's records and none for another.
func viewHoldsCases[C any](view SFTEvaluationView, kind string, cases []C, record func(C) string) error {
	if _, err := view.Content(); err != nil {
		return err
	}
	if len(cases) != len(view.Records) {
		return errors.New("evaluation: " + kind + " target cases differ from held-out view")
	}
	records := make(map[string]struct{}, len(view.Records))
	for _, held := range view.Records {
		records[held.ID] = struct{}{}
	}
	for _, target := range cases {
		if _, found := records[record(target)]; !found {
			return errors.New("evaluation: " + kind + " target record is outside held-out view")
		}
	}
	return nil
}
