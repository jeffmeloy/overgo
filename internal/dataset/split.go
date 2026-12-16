package dataset

import (
	"errors"
	"slices"
	"sort"
	"strconv"
	"sync"

	"overgo/internal/artifact"
)

const (
	MembershipVersion   uint16 = 1
	MembershipMediaType        = "application/vnd.overgo.dataset-membership+json"
	MembershipSchema           = "overgo/dataset-membership/v1"
)

var membershipContract = artifact.DocumentContract{
	Kind: artifact.KindDatasetShard, MediaType: MembershipMediaType, Schema: MembershipSchema,
}

var membershipCodec = sync.OnceValue(func() artifact.DocumentCodec[Membership] {
	return artifact.JSONDocumentCodec(
		"dataset membership", membershipContract.Kind, membershipContract.MediaType, membershipContract.Schema,
		canonicalizeMembership, func(value Membership) artifact.ID { return value.ID },
		func(value *Membership, id artifact.ID) { value.ID = id },
	)
})

type Record struct {
	ID    string `json:"id"`
	Group string `json:"group"`
}

// RecordID names the index-th record of a dataset asset: the one identity
// the training data materializer resolves records by, so a membership built
// from it selects the records training reads.
func RecordID(dataset artifact.ID, asset string, index uint64) string {
	return dataset.String() + "/" + asset + "/" + strconv.FormatUint(index, 10)
}

// Membership defines immutable group-safe partition assignment.
type Membership struct {
	Version   uint16      `json:"version"`
	Source    artifact.ID `json:"source"`
	Seed      uint64      `json:"seed"`
	Partition string      `json:"partition"`
	Records   []Record    `json:"records,omitempty"`
	ID        artifact.ID `json:"-"`
}

type SplitPlan struct {
	Memberships []Membership
	Views       []Document
	Split       Document
}

// PartitionRecords is the records one named partition of a split holds.
type PartitionRecords struct {
	Name    string
	Records []Record
}

// SplitOf builds the memberships, views and split document of records already
// divided into partitions, which list by name, the order a split canonicalizes
// them in; the plan's memberships and views follow that order.
func SplitOf(source artifact.ID, seed uint64, parts []PartitionRecords) (SplitPlan, error) {
	plan := SplitPlan{
		Memberships: make([]Membership, len(parts)),
		Views:       make([]Document, len(parts)),
	}
	partitionViews := make([]Partition, len(parts))
	for index, part := range parts {
		membership, err := NewMembership(source, seed, part.Name, part.Records)
		if err != nil {
			return SplitPlan{}, err
		}
		view, err := NewView(source, &membership.ID, nil)
		if err != nil {
			return SplitPlan{}, err
		}
		plan.Memberships[index] = membership
		plan.Views[index] = view
		partitionViews[index] = Partition{Name: part.Name, View: view.ID}
	}
	if err := ValidateSplitIsolation(plan.Memberships); err != nil {
		return SplitPlan{}, err
	}
	var err error
	plan.Split, err = NewSplit(source, partitionViews)
	return plan, err
}

func (m Membership) ValidateIdentity() error {
	return membershipCodec().ValidateIdentity(m)
}

func (m Membership) Content() (artifact.Content, error) {
	return membershipCodec().Content(m)
}

func (m Membership) Lineage() artifact.Lineage {
	return artifact.Lineage{Child: m.ID, Parent: m.Source, Relation: artifact.RelationDerivedFrom}
}

func (p SplitPlan) PublicationBatch(key string, aliases []artifact.AliasBinding) (artifact.Batch, error) {
	if err := p.validate(); err != nil {
		return artifact.Batch{}, err
	}
	documents := append(slices.Clone(p.Views), p.Split)
	batch, err := PublicationBatch(key, documents, aliases)
	if err != nil {
		return artifact.Batch{}, err
	}
	for _, membership := range p.Memberships {
		content, err := membership.Content()
		if err != nil {
			return artifact.Batch{}, err
		}
		batch.Contents = append(batch.Contents, content)
		batch.Lineage = append(batch.Lineage, membership.Lineage())
	}
	if err := batch.Validate(); err != nil {
		return artifact.Batch{}, err
	}
	return batch, nil
}

func (p SplitPlan) validate() error {
	if len(p.Memberships) != len(p.Views) || len(p.Views) < 2 ||
		len(p.Split.Partitions) != len(p.Views) || p.Split.Type != TypeSplit || p.Split.Source == nil {
		return errors.New("dataset: invalid split plan")
	}
	if err := p.Split.ValidateIdentity(); err != nil {
		return err
	}
	source := *p.Split.Source
	membershipByID := make(map[artifact.ID]Membership, len(p.Memberships))
	for _, membership := range p.Memberships {
		if err := membership.ValidateIdentity(); err != nil {
			return err
		}
		if membership.Source != source {
			return errors.New("dataset: split membership source differs")
		}
		if _, duplicate := membershipByID[membership.ID]; duplicate {
			return errors.New("dataset: duplicate split membership")
		}
		membershipByID[membership.ID] = membership
	}
	viewByID := make(map[artifact.ID]Document, len(p.Views))
	for _, view := range p.Views {
		if err := view.ValidateIdentity(); err != nil {
			return err
		}
		if view.Type != TypeView || view.Source == nil || *view.Source != source || view.Selector == nil {
			return errors.New("dataset: split view differs from membership source")
		}
		if _, ok := membershipByID[*view.Selector]; !ok {
			return errors.New("dataset: split view selector is not a membership")
		}
		if _, duplicate := viewByID[view.ID]; duplicate {
			return errors.New("dataset: duplicate split view")
		}
		viewByID[view.ID] = view
	}
	usedMemberships := make(map[artifact.ID]struct{}, len(p.Memberships))
	for _, partition := range p.Split.Partitions {
		view, ok := viewByID[partition.View]
		if !ok {
			return errors.New("dataset: split partition view is absent")
		}
		membership := membershipByID[*view.Selector]
		if membership.Partition != partition.Name {
			return errors.New("dataset: split partition name differs from membership")
		}
		usedMemberships[membership.ID] = struct{}{}
	}
	if len(usedMemberships) != len(p.Memberships) {
		return errors.New("dataset: split plan has unused membership")
	}
	return ValidateSplitIsolation(p.Memberships)
}

// ValidateSplitIsolation checks that individually valid memberships describe
// one split and that neither records nor their related groups cross partitions.
func ValidateSplitIsolation(memberships []Membership) error {
	// Visit the largest partition last. Its membership already enforces
	// unique IDs, so only the smaller partitions need indexing.
	largest := 0
	for i, m := range memberships {
		if m.Source != memberships[0].Source || m.Seed != memberships[0].Seed {
			return errors.New("dataset: split memberships differ in source or seed")
		}
		if len(m.Records) > len(memberships[largest].Records) {
			largest = i
		}
	}
	records := make(map[string]struct{})
	groups := make(map[string]int)
	for offset := range memberships {
		i := (largest + 1 + offset) % len(memberships)
		for _, r := range memberships[i].Records {
			if _, found := records[r.ID]; found {
				return errors.New("dataset: record occurs in multiple split partitions")
			}
			if owner, found := groups[r.Group]; found && owner != i {
				return errors.New("dataset: group occurs in multiple split partitions")
			}
			if i != largest {
				records[r.ID] = struct{}{}
				groups[r.Group] = i
			}
		}
	}
	return nil
}

// NewMembership binds an explicit selection to its source without making the
// source inventory a child of the dataset. Records are canonicalized by identity.
func NewMembership(source artifact.ID, seed uint64, partition string, records []Record) (Membership, error) {
	membership := Membership{
		Version: MembershipVersion, Source: source, Seed: seed,
		Partition: partition, Records: slices.Clone(records),
	}
	return membershipCodec().New(membership)
}

func canonicalizeMembership(membership *Membership) error {
	if membership == nil || membership.Version != MembershipVersion ||
		membership.Source.Kind() != artifact.KindDataset || !ValidName(membership.Partition) {
		return errors.New("dataset: invalid membership")
	}
	return canonicalizeRecords(&membership.Records, true)
}

func canonicalizeRecords(records *[]Record, allowEmpty bool) error {
	if !allowEmpty && len(*records) == 0 {
		return errors.New("dataset: invalid split record count")
	}
	sort.Slice(*records, func(i, j int) bool { return (*records)[i].ID < (*records)[j].ID })
	for index, record := range *records {
		if !ValidName(record.ID) || !ValidName(record.Group) || index > 0 && (*records)[index-1].ID == record.ID {
			return errors.New("dataset: invalid split record")
		}
	}
	return nil
}
