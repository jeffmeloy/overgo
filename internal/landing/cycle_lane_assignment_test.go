package landing

import (
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestNarrowCycleLanesExcludeOnlyTheirNamedTests verifies that narrow tagged cycle lanes
// (needle-reference on internal/seq2seq, sequences on internal/overgodb) claim only their
// exact named tests rather than excluding their entire packages from models:
//   - internal/seq2seq stays in models (carrying sibling CycleTags tests like
//     TestRealTextGeneration and TestNeedleRealGSM8KTrainingPair) with only
//     TestNeedleCallsMatchUpstreamOnEvaluationCases excluded;
//   - internal/overgodb stays out of models because its only CycleTags test
//     (TestLongStoreLifecycles) is claimed by sequences;
//   - internal/audioparity stays out of models because audio claims the whole package.
func TestNarrowCycleLanesExcludeOnlyTheirNamedTests(t *testing.T) {
	t.Parallel()
	pkgs := testcheck.Must(modelsLanePackages(moduleRoot()))(t)
	if !slices.Contains(pkgs, "./internal/seq2seq") {
		t.Fatalf("modelsLanePackages omitted ./internal/seq2seq despite unclaimed CycleTags tests: %v", pkgs)
	}
	if slices.Contains(pkgs, "./internal/audioparity") {
		t.Fatalf("modelsLanePackages included ./internal/audioparity, which audio owns whole: %v", pkgs)
	}
	if slices.Contains(pkgs, "./internal/overgodb") {
		t.Fatalf("modelsLanePackages included ./internal/overgodb, whose only CycleTags test belongs to sequences: %v", pkgs)
	}
	lanes := CycleLanes()
	at := slices.IndexFunc(lanes, func(c CycleLane) bool { return c.Name == "models" })
	if at < 0 {
		t.Fatal("CycleLanes missing models")
	}
	excluded := lanes[at].Excluded["./internal/seq2seq"]
	want := []string{"TestNeedleCallsMatchUpstreamOnEvaluationCases"}
	if !slices.Equal(excluded, want) {
		t.Fatalf("models.Excluded[./internal/seq2seq] = %v, want %v", excluded, want)
	}
}
