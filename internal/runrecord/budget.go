package runrecord

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
)

const (
	SplitPartitionMediaType = "application/vnd.overgo.split-partition+json"
	SplitPartitionSchema    = "overgo/split-partition/v1"
	BudgetMediaType         = "application/vnd.overgo.budget+json"
	BudgetSchema            = "overgo/budget/v1"
	BudgetChargeMediaType   = "application/vnd.overgo.budget-charge+json"
	BudgetChargeSchema      = "overgo/budget-charge/v1"
)

// SplitPartition binds one dataset to four DISTINCT shards, one per role, and
// names the proposer the blinding rule applies to.
// The v1 field names are part of the digest.
type SplitPartition struct {
	Version     uint16      `json:"version"`
	Dataset     artifact.ID `json:"dataset"`
	Development artifact.ID `json:"development"`
	Selection   artifact.ID `json:"selection"`
	Promotion   artifact.ID `json:"promotion"`
	Audit       artifact.ID `json:"audit"`
	Proposer    artifact.ID `json:"proposer"`
	ID          artifact.ID `json:"-"`
}

// views translates the original wire fields without rewriting a shard or
// its grant. The two blinded views remain comparison (promotion) and audit.
func (p SplitPartition) views() map[string]artifact.ID {
	return map[string]artifact.ID{
		dataset.SliceViewFit:         p.Selection,
		dataset.SliceViewDevelopment: p.Development,
		dataset.SliceViewComparison:  p.Promotion,
		dataset.SliceViewAudit:       p.Audit,
	}
}

// Budget is an immutable query-budget grant for one split. Consumption is
// derived from committed charges; there is no mutable counter to drift.
type Budget struct {
	Version   uint16      `json:"version"`
	Unit      string      `json:"unit"`
	Split     artifact.ID `json:"split"`
	Issued    uint64      `json:"issued"`
	Authority artifact.ID `json:"authority"`
	ID        artifact.ID `json:"-"`
}

// BudgetCharge consumes part of a grant for one named consumer and purpose.
type BudgetCharge struct {
	Version  uint16      `json:"version"`
	Budget   artifact.ID `json:"budget"`
	Amount   uint64      `json:"amount"`
	Consumer artifact.ID `json:"consumer"`
	Purpose  string      `json:"purpose"`
	ID       artifact.ID `json:"-"`
}

var splitPartitionCodec = sync.OnceValue(func() artifact.DocumentCodec[SplitPartition] {
	return artifact.JSONDocumentCodec(
		"split partition", artifact.KindEvidence, SplitPartitionMediaType, SplitPartitionSchema,
		canonicalizeSplitPartition,
		func(value SplitPartition) artifact.ID { return value.ID },
		func(value *SplitPartition, id artifact.ID) { value.ID = id },
	)
})

var budgetCodec = sync.OnceValue(func() artifact.DocumentCodec[Budget] {
	return artifact.JSONDocumentCodec(
		"budget", artifact.KindEvidence, BudgetMediaType, BudgetSchema,
		canonicalizeBudget,
		func(value Budget) artifact.ID { return value.ID },
		func(value *Budget, id artifact.ID) { value.ID = id },
	)
})

var budgetChargeCodec = sync.OnceValue(func() artifact.DocumentCodec[BudgetCharge] {
	return artifact.JSONDocumentCodec(
		"budget charge", artifact.KindEvidence, BudgetChargeMediaType, BudgetChargeSchema,
		canonicalizeBudgetCharge,
		func(value BudgetCharge) artifact.ID { return value.ID },
		func(value *BudgetCharge, id artifact.ID) { value.ID = id },
	)
})

func ParseSplitPartition(data []byte) (SplitPartition, error) {
	return splitPartitionCodec().Parse(data)
}

func ParseBudget(data []byte) (Budget, error) {
	return budgetCodec().Parse(data)
}

func ParseBudgetCharge(data []byte) (BudgetCharge, error) {
	return budgetChargeCodec().Parse(data)
}

func NewBudget(unit string, split artifact.ID, issued uint64, authority artifact.ID) (Budget, error) {
	return budgetCodec().NewInitial(Budget{
		Unit: unit, Split: split, Issued: issued, Authority: authority,
	})
}

func NewBudgetCharge(budget artifact.ID, amount uint64, consumer artifact.ID, purpose string) (BudgetCharge, error) {
	return budgetChargeCodec().NewInitial(BudgetCharge{
		Budget: budget, Amount: amount, Consumer: consumer, Purpose: purpose,
	})
}

func (value Budget) Content() (artifact.Content, error) { return budgetCodec().Content(value) }

func (value BudgetCharge) Content() (artifact.Content, error) {
	return budgetChargeCodec().Content(value)
}

func (value Budget) Lineage() []artifact.Lineage {
	return artifact.DependencyLineage(value.ID, value.Split, value.Authority)
}

func (value BudgetCharge) Lineage() []artifact.Lineage {
	return artifact.DependencyLineage(value.ID, value.Budget, value.Consumer)
}

func (value Budget) Batch(key string) (artifact.Batch, error) {
	return budgetCodec().Batch(key, value, value.Lineage(), nil)
}

func (value BudgetCharge) Batch(key string) (artifact.Batch, error) {
	return budgetChargeCodec().Batch(key, value, value.Lineage(), nil)
}

// BudgetCharges loads one committed budget grant and the charges the store
// holds against it: the budget charges among the records that depend on the
// grant, in the order of their identities. Nothing else counts what a budget
// has spent, so any process reads the same charges.
func BudgetCharges(ctx context.Context, reader artifact.Reader, grant artifact.ID) (Budget, []BudgetCharge, error) {
	budget, err := budgetCodec().Require(ctx, reader, grant)
	if err != nil {
		return Budget{}, nil, err
	}
	edges, err := reader.Children(ctx, grant)
	if err != nil {
		return Budget{}, nil, err
	}
	chargeSet := make(map[artifact.ID]struct{})
	for _, edge := range edges {
		if edge.Parent != grant || edge.Relation != artifact.RelationDependsOn {
			continue
		}
		descriptor, found, err := reader.Artifact(ctx, edge.Child)
		if err != nil {
			return Budget{}, nil, err
		}
		if !found {
			return Budget{}, nil, errors.New("run record: budget child is absent")
		}
		if descriptor.MediaType == BudgetChargeMediaType && descriptor.Schema == BudgetChargeSchema {
			chargeSet[edge.Child] = struct{}{}
		}
	}
	chargeIDs := slices.Collect(maps.Keys(chargeSet))
	if err := canonicalIDs(chargeIDs); err != nil {
		return Budget{}, nil, errors.Join(errors.New("run record: invalid budget charges"), err)
	}
	charges := make([]BudgetCharge, len(chargeIDs))
	for index, id := range chargeIDs {
		if charges[index], err = budgetChargeCodec().Require(ctx, reader, id); err != nil {
			return Budget{}, nil, err
		}
	}
	return budget, charges, nil
}

// BudgetBalance derives the remaining grant from committed charges. Charges
// against other budgets are refused rather than skipped, and consumption
// beyond the grant is an error naming the overrun: the balance can prove
// exhaustion but can never go silently negative.
func BudgetBalance(budget Budget, charges []BudgetCharge) (uint64, error) {
	if err := budget.ValidateIdentity(); err != nil {
		return 0, err
	}
	consumed := uint64(0)
	for _, charge := range charges {
		if err := charge.ValidateIdentity(); err != nil {
			return 0, err
		}
		if charge.Budget != budget.ID {
			return 0, fmt.Errorf("run record: charge %s belongs to budget %s, not %s", charge.ID, charge.Budget, budget.ID)
		}
		if charge.Amount > budget.Issued-consumed {
			return 0, fmt.Errorf("run record: budget %s exhausted: issued %d, next charge %d exceeds remaining %d",
				budget.ID, budget.Issued, charge.Amount, budget.Issued-consumed)
		}
		consumed += charge.Amount
	}
	return budget.Issued - consumed, nil
}

func (value SplitPartition) ValidateIdentity() error {
	return splitPartitionCodec().ValidateIdentity(value)
}

func (value Budget) ValidateIdentity() error { return budgetCodec().ValidateIdentity(value) }

func (value BudgetCharge) ValidateIdentity() error {
	return budgetChargeCodec().ValidateIdentity(value)
}

// ValidateBlinding enforces the blinding rule at the only place observations
// are recorded: the charge ledger. A query against a split is an observation
// of its results, so a charge by the partition's proposer against the
// promotion or audit split is refused by name. Budgets on splits this
// partition does not govern validate vacuously.
func ValidateBlinding(partition SplitPartition, budget Budget, charges []BudgetCharge) error {
	if err := partition.ValidateIdentity(); err != nil {
		return err
	}
	views := partition.views()
	for _, role := range []string{dataset.SliceViewComparison, dataset.SliceViewAudit} {
		if budget.Split != views[role] {
			continue
		}
		for _, charge := range charges {
			if charge.Consumer == partition.Proposer {
				return fmt.Errorf("run record: proposer %s is blinded from %s results (charge %s)",
					partition.Proposer, role, charge.ID)
			}
		}
	}
	return nil
}

func canonicalizeSplitPartition(value *SplitPartition) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || value.Dataset.Kind() != artifact.KindDataset ||
		value.Proposer.Kind() != artifact.KindEvidence {
		return errors.New("run record: invalid split partition envelope")
	}
	splits := slices.Collect(maps.Values(value.views()))
	for _, split := range splits {
		if split.Kind() != artifact.KindDatasetShard {
			return errors.New("run record: split partition role is not a dataset shard")
		}
	}
	if !distinctIDs(splits...) {
		return errors.New("run record: split partition roles must be distinct shards")
	}
	return nil
}

func canonicalizeBudget(value *Budget) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || value.Unit == "" ||
		value.Split.Kind() != artifact.KindDatasetShard || value.Issued == 0 ||
		value.Authority.Kind() != artifact.KindEvidence {
		return errors.New("run record: invalid budget grant")
	}
	return nil
}

func canonicalizeBudgetCharge(value *BudgetCharge) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || !value.Budget.Valid() ||
		value.Amount == 0 || value.Consumer.Kind() != artifact.KindEvidence || value.Purpose == "" {
		return errors.New("run record: invalid budget charge")
	}
	return nil
}

// ConfirmationGrant reads the partition and grant pinned by an objective's
// evidence. Other evidence alone describes an ordinary, unbudgeted objective.
// A partial declaration must never fall back to counting unlimited reads.
func ConfirmationGrant(ctx context.Context, reader artifact.Reader, evidence []artifact.ID) (SplitPartition, artifact.ID, error) {
	var partition, grant artifact.ID
	for _, id := range evidence {
		desc, _, err := reader.Artifact(ctx, id)
		if err != nil {
			return SplitPartition{}, artifact.ID{}, err
		}
		switch desc.Schema {
		case SplitPartitionSchema:
			if partition.Valid() {
				return SplitPartition{}, artifact.ID{}, errors.New("run record: multiple target partitions")
			}
			partition = id
		case BudgetSchema:
			if grant.Valid() {
				return SplitPartition{}, artifact.ID{}, errors.New("run record: multiple confirmation grants")
			}
			grant = id
		}
	}
	if !partition.Valid() && !grant.Valid() {
		return SplitPartition{}, artifact.ID{}, nil
	}
	if !partition.Valid() || !grant.Valid() {
		return SplitPartition{}, artifact.ID{}, errors.New("run record: a training target requires both partition and confirmation grant")
	}
	p, err := splitPartitionCodec().Require(ctx, reader, partition)
	return p, grant, err
}

// CheckSuite checks all four v1 roles against the suite's stored content,
// including the memberships the trainer must never open for examples.
func (p SplitPartition) CheckSuite(ctx context.Context, reader artifact.Reader, training, heldout dataset.Membership) error {
	if p.Dataset != training.Source || p.Selection != training.ID || p.Promotion != heldout.ID {
		return errors.New("run record: target partition differs from the objective's suite or split")
	}
	assigned, err := dataset.InventoryFamilyViews(ctx, reader, p.Dataset)
	if err != nil {
		return err
	}
	views := []dataset.Membership{training, heldout}
	for role, id := range p.views() {
		var view dataset.Membership
		switch role {
		case dataset.SliceViewFit:
			view = training
		case dataset.SliceViewComparison:
			view = heldout
		default:
			var found bool
			view, found, err = dataset.LoadMembership(ctx, reader, id)
			if err != nil || !found {
				return errors.Join(err, fmt.Errorf("run record: no %s membership for target suite", role))
			}
			views = append(views, view)
		}
		// Session admission requires "train". A two-part objective split
		// commonly calls the comparison membership "heldout".
		name := role
		if role == dataset.SliceViewFit {
			name = dataset.UseTrain
		}
		if view.Partition != name && !(role == dataset.SliceViewComparison && view.Partition == "heldout") {
			return fmt.Errorf("run record: target %s membership named %q", role, view.Partition)
		}
		if len(view.Records) == 0 || !slices.Equal(view.Records, assigned[role]) {
			return fmt.Errorf("run record: target %s differs from its content assignment", role)
		}
	}
	return dataset.ValidateSplitIsolation(views)
}

// CheckPriorExposure prevents another grant on the same membership from
// resetting confirmations or concealing an observation of the audit.
func (p SplitPartition) CheckPriorExposure(ctx context.Context, reader artifact.Reader, grant artifact.ID) error {
	for _, split := range []artifact.ID{p.Promotion, p.Audit} {
		edges, err := reader.Children(ctx, split)
		if err != nil {
			return err
		}
		for _, edge := range edges {
			if edge.Relation != artifact.RelationDependsOn || edge.Child == grant || edge.Child.Kind() != artifact.KindEvidence {
				continue
			}
			desc, _, err := reader.Artifact(ctx, edge.Child)
			if err != nil {
				return err
			}
			if desc.Schema != BudgetSchema {
				continue
			}
			budget, charges, err := BudgetCharges(ctx, reader, edge.Child)
			if err != nil {
				return err
			}
			if err := ValidateBlinding(p, budget, charges); err != nil {
				return err
			}
			if len(charges) != 0 {
				return fmt.Errorf("run record: prior exposure of %s on grant %s", split, budget.ID)
			}
		}
	}
	return nil
}
