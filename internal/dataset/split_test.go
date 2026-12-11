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
