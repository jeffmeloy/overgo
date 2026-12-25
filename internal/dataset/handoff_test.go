package dataset

import (
	"fmt"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestHandoffRejectsReusedConsumerRuns checks every pair of distinct consumer protocols.
func TestHandoffRejectsReusedConsumerRuns(t *testing.T) {
	t.Parallel()
	h := Handoff{Release: testutil.ArtifactID(t, artifact.KindDataset, "mixed")}
	runs := []*artifact.ID{&h.Retrieval, &h.Continuation, &h.Greedy, &h.MOSS}
	for i, run := range runs {
		*run = testutil.ArtifactID(t, artifact.KindRun, fmt.Sprint(i))
	}
	testcheck.Must(h.Content())(t)
	for i, run := range runs {
		original := *run
		for _, other := range runs[:i] {
			*run = *other
			if _, err := h.Content(); err == nil {
				t.Errorf("accepted a reused consumer run %s for role %d", *run, i)
			}
		}
		*run = original
	}
}
