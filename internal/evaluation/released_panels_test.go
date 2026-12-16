package evaluation

import (
	"context"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
)

// reportedOpening changes only the denominators from the known per-document scores.
type reportedOpening struct {
	wordMemory
	carried, reset uint64
}

func (m reportedOpening) ScoreCarried(ctx context.Context, text string, chunks, opening int) (sequencescore.Score, sequencescore.Score, error) {
	c, r, err := m.wordMemory.ScoreCarried(ctx, text, chunks, opening)
	c.Tokens, r.Tokens = m.carried, m.reset
	return c, r, err
}

// TestReleasedPanelsReproduceIntervalsAndContinuationScores checks the scoring denominators.
// TestReleasedSelectionsKeepOneItemPerFamily checks the intervals on the actual family sample.
func TestReleasedPanelsReproduceIntervalsAndContinuationScores(t *testing.T) {
	t.Parallel()
	suite := CarriedContinuationSuite{Kind: carriedContinuationKind, Schema: "fixture/v1", Source: "paired openings", Chunks: 4, Opening: 2, Cases: []CarriedContinuationCase{{Name: "one", Text: "one two three four five six seven eight"}}}
	compiled := testcheck.Must(compileCarriedContinuation(suite))(t)
	plan := testcheck.Must(bindCarriedContinuation(compiled, ExactAuthorities{
		ModelDefinition: planID(t, artifact.KindModelDefinition, "model"), RuntimeRecipe: planID(t, artifact.KindRecipe, "recipe"), CodeCommit: planTestCommit, Environment: planEnvironment(t, "environment"), Execution: ExecutionPolicy{Lifecycle: LifecycleResident},
	}))(t)
	for _, counts := range [][2]uint64{{1, 2}, {2, 1}, {1, 1}, {3, 3}, {2, 2}} {
		store := overgodbtest.Open(t, t.TempDir())
		publishPlanFixtureAuthorities(t, store, plan)
		var asked []string
		report, err := evaluateCarriedContinuation(t.Context(), store, reportedOpening{wordMemory{&asked}, counts[0], counts[1]}, compiled, plan)
		if len(asked) != 1 {
			t.Fatalf("scored %d documents: %v", len(asked), err)
		}
		if counts != [2]uint64{2, 2} {
			if err == nil || len(report.Observations) != 0 {
				t.Errorf("scoring %v tokens of the same two-token opening gave gain %g, err %v", counts, report.CarriedGain, err)
			}
			continue
		}
		testcheck.NoError(t, err)
		if report.CarriedLoss != 1 || report.ResetLoss != 4 || report.CarriedGain != 3 {
			t.Errorf("wrong per-token scores %+v", report)
		}
	}
}
