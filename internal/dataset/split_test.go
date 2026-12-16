package dataset

import (
	"errors"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestGroupSplitPublishesMembershipSelectors(t *testing.T) {
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	source := testutil.ArtifactID(t, artifact.KindDataset, "source")
	if _, err := store.Commit(ctx, artifact.Batch{
		Key: "fixture/source", Artifacts: []artifact.Descriptor{{ID: source}},
	}); err != nil {
		t.Fatal(err)
	}
	plan := testcheck.Must(SplitOf(source, 7, []PartitionRecords{
		{Name: "test", Records: []Record{{ID: "c", Group: "c"}}},
		{Name: "train", Records: []Record{{ID: "a", Group: "a"}, {ID: "b", Group: "b"}}},
	}))(t)
	batch := testcheck.Must(plan.PublicationBatch("fixture/split", nil))(t)
	if _, err := store.Commit(ctx, batch); err != nil {
		t.Fatal(err)
	}
	for _, membership := range plan.Memberships {
		content := testcheck.Must(membership.Content())(t)
		if _, err := membershipCodec().Parse(content.Data); err != nil {
			t.Fatal(err)
		}
		if _, ok, err := artifact.ReadContent(ctx, store, membership.ID); err != nil || !ok {
			t.Fatalf("membership content = (%t, %v)", ok, err)
		}
	}
}

func TestDuplicateLineageRequiresSameArtifactKind(t *testing.T) {
	duplicate := testutil.ArtifactID(t, artifact.KindDatasetShard, "duplicate")
	canonical := testutil.ArtifactID(t, artifact.KindDatasetShard, "canonical")
	edge, err := DuplicateLineage(duplicate, canonical)
	if err != nil || edge.Relation != artifact.RelationDuplicateOf {
		t.Fatalf("duplicate edge = (%+v, %v)", edge, err)
	}
	if _, err := DuplicateLineage(duplicate, testutil.ArtifactID(t, artifact.KindFile, "file")); err == nil {
		t.Fatal("cross-kind duplicate accepted")
	}
}

func TestSplitPublicationRejectsCrossWiredPlan(t *testing.T) {
	source := testutil.ArtifactID(t, artifact.KindDataset, "source")
	parts := []PartitionRecords{
		{Name: "test", Records: []Record{{ID: "c", Group: "c"}}},
		{Name: "train", Records: []Record{{ID: "a", Group: "a"}, {ID: "b", Group: "b"}}},
	}
	first := testcheck.Must(SplitOf(source, 7, parts))(t)
	second := testcheck.Must(SplitOf(source, 8, parts))(t)
	first.Memberships[0] = second.Memberships[0]
	if _, err := first.PublicationBatch("fixture/cross-wired", nil); err == nil {
		t.Fatal("cross-wired split plan accepted")
	}
}

// DuplicateLineage returns a validated duplicate-to-canonical lineage edge.
func DuplicateLineage(duplicate, canonical artifact.ID) (artifact.Lineage, error) {
	edge := artifact.Lineage{Child: duplicate, Parent: canonical, Relation: artifact.RelationDuplicateOf}
	if duplicate.Kind() != canonical.Kind() {
		return artifact.Lineage{}, errors.New("dataset: duplicate kinds differ")
	}
	if err := edge.Validate(); err != nil {
		return artifact.Lineage{}, err
	}
	return edge, nil
}

// TestReleasedViewsPreventAuditFamilyLeakage exercises construction and
// publication independently. A valid document identity alone cannot
// distinguish a mixed release from a coherent one.
func TestReleasedViewsPreventAuditFamilyLeakage(t *testing.T) {
	source := testutil.ArtifactID(t, artifact.KindDataset, "release")
	related := testcheck.Must(GroupRelated([]RelatedRecord{
		{ID: "a", Keys: []string{"text"}},
		{ID: "b", Keys: []string{"text", "media"}},
		{ID: "c", Keys: []string{"media"}},
		{ID: "d"},
	}))(t)
	parts := []PartitionRecords{
		{Name: "audit", Records: related[3:]},
		{Name: "fit", Records: related[:3]},
		{Name: "tune"},
	}
	const seed = 17
	good := testcheck.Must(SplitOf(source, seed, parts))(t)
	testcheck.Must(good.PublicationBatch("release/valid", nil))(t)
	for _, tc := range []struct {
		name   string
		record Record
		seed   uint64
	}{
		{"same id renamed group", Record{ID: "a", Group: "other"}, seed},
		{"transitive group", Record{ID: "copy", Group: related[2].Group}, seed},
		{"mixed seeds", related[3], seed + 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plan := testcheck.Must(SplitOf(source, seed, parts))(t)
			records := []Record{tc.record}
			if tc.seed == seed {
				bad := []PartitionRecords{{Name: "audit", Records: records}, parts[1], parts[2]}
				if _, err := SplitOf(source, seed, bad); err == nil {
					t.Error("constructed overlapping split")
				}
			}
			m := testcheck.Must(NewMembership(source, tc.seed, "audit", records))(t)
			v := testcheck.Must(NewView(source, &m.ID, nil))(t)
			plan.Memberships[0], plan.Views[0] = m, v
			plan.Split.Partitions[0].View = v.ID
			plan.Split = testcheck.Must(NewSplit(source, plan.Split.Partitions))(t)
			if _, err := plan.PublicationBatch("release/invalid", nil); err == nil {
				t.Error("published invalid split")
			}
		})
	}
}
