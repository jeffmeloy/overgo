package evaluation

import (
	"context"
	"errors"
	"fmt"
	"math"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
	"overgo/internal/trainingprogram"
)

// LoadObjectiveAlias loads the objective an alias names, refusing an alias
// the store does not bind.
func LoadObjectiveAlias(ctx context.Context, reader artifact.Reader, alias string) (trainingprogram.ObjectiveDocument, error) {
	id, bound, err := reader.ResolveAlias(ctx, alias)
	if err != nil {
		return trainingprogram.ObjectiveDocument{}, err
	}
	if !bound {
		return trainingprogram.ObjectiveDocument{}, fmt.Errorf("training workflow: objective alias %q is absent", alias)
	}
	return trainingprogram.LoadObjective(ctx, reader, id)
}

// ObjectiveMemberships loads the objective's training membership and the
// held-out membership its published split pairs it with.
func ObjectiveMemberships(ctx context.Context, reader artifact.Reader, objective trainingprogram.ObjectiveDocument) (dataset.Membership, dataset.Membership, error) {
	training, found, err := dataset.LoadMembership(ctx, reader, objective.Split)
	if err != nil {
		return dataset.Membership{}, dataset.Membership{}, err
	}
	if !found {
		return dataset.Membership{}, dataset.Membership{}, fmt.Errorf("training workflow: objective %q names no committed training membership", objective.Name)
	}
	heldout, err := dataset.SplitPartner(ctx, reader, training.ID)
	if err != nil {
		return dataset.Membership{}, dataset.Membership{}, fmt.Errorf("training workflow: objective %q: %w", objective.Name, err)
	}
	return training, heldout, nil
}

// TrainingTargetEnvironment carries the scorecard key whose one recorded
// attempt started this command. Its presence alone grants no authority.
const TrainingTargetEnvironment = "OVERGO_TRAINING_TARGET"

type SuiteConfirmation struct {
	partition runrecord.SplitPartition
	Grant     artifact.ID
}

// CheckTrainingTarget is the loop's read-only preflight. The scorecard pins
// the objective, which pins its suite, training membership and both v1
// evidence documents. Only the owner supplies those identities.
func CheckTrainingTarget(ctx context.Context, store *overgodb.Store, alias string) (artifact.ID, error) {
	reader := store.ReadAtHead()
	objective, err := LoadObjectiveAlias(ctx, reader, alias)
	if err != nil {
		return artifact.ID{}, err
	}
	if objective.Kind != trainingprogram.ObjectiveTokenPrediction {
		return objective.ID, errors.New("training target: the declared -objective command requires a text objective")
	}
	target, err := ReadSuiteTarget(ctx, reader, objective, true)
	if err == nil {
		_, err = target.CheckBalance(ctx, reader, artifact.ID{}, nil)
	}
	return objective.ID, err
}

func ReadSuiteTarget(ctx context.Context, reader artifact.Reader, objective trainingprogram.ObjectiveDocument, required bool) (SuiteConfirmation, error) {
	p, grant, err := runrecord.ConfirmationGrant(ctx, reader, objective.Evidence)
	if err != nil {
		return SuiteConfirmation{}, err
	}
	if !grant.Valid() {
		if required {
			return SuiteConfirmation{}, errors.New("training target: no declared partition and confirmation budget")
		}
		return SuiteConfirmation{}, nil
	}
	if p.Dataset != objective.Dataset {
		return SuiteConfirmation{}, errors.New("training target: declared suite differs from the objective")
	}
	training, heldout, err := ObjectiveMemberships(ctx, reader, objective)
	if err != nil {
		return SuiteConfirmation{}, err
	}
	if err := CheckHeldoutDesign(heldout, objective.HeldoutRecords); err != nil {
		return SuiteConfirmation{}, err
	}
	if err := p.CheckSuite(ctx, reader, training, heldout); err != nil {
		return SuiteConfirmation{}, err
	}
	c := SuiteConfirmation{partition: p, Grant: grant}
	return c, nil
}

func (c SuiteConfirmation) CheckBalance(ctx context.Context, reader artifact.Reader, attempt artifact.ID, candidate *artifact.ID) (uint64, error) {
	if _, err := dataset.CheckTrainingUse(ctx, reader, c.partition.Dataset, nil); err != nil {
		return 0, err
	}
	if err := c.partition.CheckPriorExposure(ctx, reader, c.Grant); err != nil {
		return 0, err
	}
	budget, charges, err := runrecord.BudgetCharges(ctx, reader, c.Grant)
	if err != nil {
		return 0, err
	}
	// MaxInt64 is the unbounded exposure counter used by ChargeHeldoutRead.
	if budget.Authority != c.partition.ID || budget.Split != c.partition.Promotion || budget.Unit != "confirmation" || budget.Issued >= math.MaxInt64 {
		return 0, errors.New("training target: need a finite confirmation grant on the declared promotion membership")
	}
	if err := runrecord.ValidateBlinding(c.partition, budget, charges); err != nil {
		return 0, err
	}
	left, err := runrecord.BudgetBalance(budget, charges)
	if err != nil || left == 0 {
		return 0, errors.Join(err, errors.New("training target: confirmation budget exhausted"))
	}
	for _, charge := range charges {
		if charge.Consumer == attempt || candidate != nil && charge.Purpose == candidate.String() {
			return 0, errors.New("training target: repeated confirmation")
		}
	}
	return budget.Issued - left, nil
}
