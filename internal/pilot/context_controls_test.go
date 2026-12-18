package pilot

import (
	"encoding/json"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestRetrievalUsesOnlyBoundDevelopmentQueries checks that a query sees no answer or synthetic edit.
func TestRetrievalUsesOnlyBoundDevelopmentQueries(t *testing.T) {
	t.Parallel()
	panel := curation.ContextPanel{
		Source: testutil.ArtifactID(t, artifact.KindDataset, "source"), Split: testutil.ArtifactID(t, artifact.KindDataset, "split"),
		Membership: testutil.ArtifactID(t, artifact.KindDatasetShard, "development"), Protocol: "case-number/v1",
	}
	type pair struct{ Family, Query, Text string }
	expected := []pair{{"one", "Which case?", "Case 11"}, {"two", "Which number?", "Number 22"}}
	for _, p := range expected {
		panel.Cases = append(panel.Cases, curation.ContextCase{Family: p.Family, Question: p.Query, Original: curation.ContextVariant{Context: p.Text}, Relevant: curation.ContextVariant{Context: "excluded relevant"}, Irrelevant: curation.ContextVariant{Context: "excluded irrelevant"}})
	}
	panel.ID = testcheck.Must(artifact.JSONID(artifact.KindProfile, panel))(t)
	raw := testcheck.Must(ContextSuite(panel, "retrieval"))(t)
	data := testcheck.Must(json.Marshal(raw))(t)
	var got []pair
	testcheck.NoError(t, json.Unmarshal(data, &got))
	if !reflect.DeepEqual(got, expected) {
		t.Fatalf("got %s", data)
	}
	panel.Membership = testutil.ArtifactID(t, artifact.KindDatasetShard, "audit")
	if _, err := ContextSuite(panel, "retrieval"); err == nil {
		t.Fatal("read with another membership")
	}
	panel.Cases[1].Family = panel.Cases[0].Family
	panel.ID = artifact.ID{}
	panel.ID = testcheck.Must(artifact.JSONID(artifact.KindProfile, panel))(t)
	if _, err := ContextSuite(panel, "retrieval"); err == nil {
		t.Fatal("two entries for one family")
	}
}
