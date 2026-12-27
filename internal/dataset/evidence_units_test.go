package dataset_test

import (
	"fmt"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestSuiteEvidenceUnitsAndSplitVocabulary(t *testing.T) {
	t.Parallel()
	views := []string{dataset.SliceViewFit, dataset.SliceViewDevelopment, dataset.SliceViewComparison, dataset.SliceViewAudit}
	source := testutil.ArtifactID(t, artifact.KindDataset, "suite")
	var parts []dataset.Membership
	for i, view := range views {
		group := fmt.Sprintf("%016x", i)
		if got := testcheck.Must(dataset.FamilyView(group))(t); got != view {
			t.Fatalf("view %d = %s, want %s", i, got, view)
		}
		parts = append(parts, testcheck.Must(dataset.NewMembership(source, 0, view, []dataset.Record{
			{ID: view + "/first", Group: group}, {ID: view + "/second", Group: group},
		}))(t))
	}
	testcheck.NoError(t, dataset.ValidateSplitIsolation(parts))
	base := testcheck.Must(dataset.EvidenceUnits([]dataset.RelatedRecord{
		{ID: "first", Keys: []string{"scene-a", "setup"}},
		{ID: "other", Keys: []string{"scene-b"}},
	}))(t)
	repeated := testcheck.Must(dataset.EvidenceUnits([]dataset.RelatedRecord{
		{ID: "renamed", Keys: []string{"scene-a", "setup"}},
		{ID: "copy", Keys: []string{"scene-a", "detail"}},
		{ID: "linked", Keys: []string{"scene-c", "detail"}},
	}))(t)
	if base["first"] == "" || base["first"] == base["other"] || len(repeated) != 3 {
		t.Fatalf("unit identities %v, %v", base, repeated)
	}
	for caseID, unit := range repeated {
		if unit != base["first"] {
			t.Errorf("%s moved from %s to %s after renaming or repeating its source", caseID, base["first"], unit)
		}
	}
}
