package trainingworkflow

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/trainingprogram"
)

// CheckpointReading is reconstructed from immutable evidence. The input
// check covers the selection and scored references of that run, not every
// suite a person might subsequently evaluate.
type CheckpointReading struct {
	Base     artifact.ID
	Shared   *int
	Selected int
	Suites   []evaluation.Retention
}

// ReadRetention follows the checkpoint's own verdict and the model it
// published, including evaluations made after explicit onboarding. Reading
// these records neither charges a held-out read nor activates the model.
func ReadRetention(ctx context.Context, store *overgodb.Store, id artifact.ID) (CheckpointReading, error) {
	var reading CheckpointReading
	content, err := evaluation.RequireContent(ctx, store, id)
	if err != nil {
		return reading, err
	}
	checkpoint, err := trainingprogram.ParseCheckpoint(content.Data)
	if err != nil || checkpoint.ID() != id {
		return reading, errors.Join(err, fmt.Errorf("training: invalid checkpoint %s", id))
	}
	reading.Base = checkpoint.Model
	children, err := store.Children(ctx, id)
	if err != nil {
		return reading, err
	}
	for _, edge := range children {
		child := edge.Child
		if edge.Relation == artifact.RelationProducedBy && child.Kind() == artifact.KindModel {
			suites, err := evaluation.SuiteRetention(ctx, store, checkpoint.Model, child)
			if err != nil {
				return reading, err
			}
			reading.Suites = append(reading.Suites, suites...)
			continue
		}
		if edge.Relation != artifact.RelationDependsOn {
			continue
		}
		d, _, err := store.Artifact(ctx, child)
		if err != nil {
			return reading, err
		}
		switch d.Schema {
		case inputContract.Schema:
			inputs, err := artifact.RequireJSON[checkedInputs](ctx, store, inputContract, child)
			if err != nil || inputs.Checkpoint != id || inputs.Dataset != checkpoint.Dataset || inputs.Resume != checkpoint.Resume || inputs.Policy.Kind() != artifact.KindEvidence || len(inputs.Selected) == 0 {
				return reading, errors.Join(err, fmt.Errorf("training: invalid input evidence %s", child))
			}
			if inputs.References != nil {
				policy, err := artifact.JSONID(artifact.KindEvidence, inputs.References)
				if err != nil || policy != inputs.Policy {
					return reading, errors.Join(err, fmt.Errorf("training: invalid reference set in %s", child))
				}
			}
			if inputs.Shared != nil && (*inputs.Shared < 0 || *inputs.Shared > len(inputs.Selected)) {
				return reading, fmt.Errorf("training: invalid overlap count in %s", child)
			}
			reading.Shared, reading.Selected = inputs.Shared, len(inputs.Selected)
		case evaluation.HeldoutVerdictSchema:
			facts, err := evaluation.ReadHeldoutVerdict(ctx, store, child)
			if err != nil || facts.Trained != id {
				return reading, errors.Join(err, fmt.Errorf("training: invalid verdict %s", child))
			}
			reading.Suites = append(reading.Suites, facts.Retention)
		}
	}
	return reading, nil
}
