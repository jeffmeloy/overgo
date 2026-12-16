package evaluation

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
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

// TestReleasedPanelsReproduceIntervalsAndContinuationScores checks both sampling and scoring denominators.
func TestReleasedPanelsReproduceIntervalsAndContinuationScores(t *testing.T) {
	t.Parallel()
	checkReleasedIntervals(t)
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

// releasedDesign is the recorded allocation on the pinned stage conversations.
// Sample scores are a fixed binary hash of each designated conversation ID.
// They exercise the estimator with no live-model or held-out-quality claim.
type releasedDesign struct {
	Settings struct {
		Design string
		Width  float64 `json:"half_width,string"`
	}
	Areas []struct {
		Area                               string
		Available, Needed, Take, Shortfall int
		P                                  float64 `json:"p,string"`
		Weight                             string
		Width                              string `json:"half_width"`
	}
	Scores    map[string][]float64
	Intervals map[string][2]string
	Overall   string
	Count     int
}

// checkReleasedIntervals reproduces evalsets/allocate.py for two designs.
// An estimate draws families without replacement. A farthest-point panel
// supplies no sampling interval, even if its item count reaches the target.
func checkReleasedIntervals(t *testing.T) {
	t.Helper()
	var ref struct {
		Z                          float64
		Estimate, Sample, Distinct releasedDesign
	}
	data := testcheck.Must(os.ReadFile("../dataset/testdata/combine_sharegpt_panels.json"))(t)
	if artifact.SHA256Hex(data) != "d29153d617b38a922af9e8985602eb07a0751ed0124ad5f4cdde21318e5bf16d" {
		t.Fatal("unexpected scores or allocation in the pinned family selection")
	}
	testcheck.NoError(t, json.Unmarshal(data, &ref))
	for _, design := range []releasedDesign{ref.Estimate, ref.Sample, ref.Distinct} {
		screen := design.Settings.Design == "panel"
		if len(design.Areas) == 0 || screen && (design.Intervals != nil || design.Overall != "") || !screen && len(design.Intervals) != len(design.Areas)+1 {
			t.Fatal("empty release or panel claims an interval")
		}
		var planned, observed, total float64
		var count int
		weight := 1 / float64(len(design.Areas))
		for _, a := range design.Areas {
			h := design.Settings.Width
			variance := a.P * (1 - a.P)
			needed := int(math.Ceil(ref.Z * ref.Z * variance / (h * h)))
			n := min(needed, a.Available)
			if n == 0 || needed != a.Needed || n != a.Take || needed-n != a.Shortfall || fmt.Sprintf("%.9f", weight) != a.Weight {
				t.Fatalf("allocation %s needs %d, takes %d with weight %g, recorded %+v", a.Area, needed, n, weight, a)
			}
			if screen {
				if a.Width != "" {
					t.Fatal("diversity panel claims a population interval")
				}
				continue
			}
			values := design.Scores[a.Area]
			if len(values) != n {
				t.Fatalf("%s scored %d of %d", a.Area, len(values), n)
			}
			count += n
			factor := 0.0
			if n < a.Available {
				factor = float64(a.Available-n) / float64(a.Available-1)
			}
			plannedArea := variance * factor / float64(n)
			if a.Width != fmt.Sprintf("%.6f", ref.Z*math.Sqrt(plannedArea)) {
				t.Fatalf("planned half-width in %s differs", a.Area)
			}
			var hits float64
			for _, v := range values {
				if v != 0 && v != 1 {
					t.Fatalf("nonbinary score %g", v)
				}
				hits += v
			}
			p := hits / float64(n)
			actualArea := p * (1 - p) * factor / float64(n)
			if pair := [2]string{fmt.Sprintf("%.9f", p), fmt.Sprintf("%.9f", ref.Z*math.Sqrt(actualArea))}; pair != design.Intervals[a.Area] {
				t.Fatalf("%s got %v, want %v", a.Area, pair, design.Intervals[a.Area])
			}
			total += weight * p
			planned += weight * weight * plannedArea
			observed += weight * weight * actualArea
		}
		if !screen {
			pair := [2]string{fmt.Sprintf("%.9f", total), fmt.Sprintf("%.9f", ref.Z*math.Sqrt(observed))}
			if count != design.Count || design.Overall != fmt.Sprintf("%.6f", ref.Z*math.Sqrt(planned)) || pair != design.Intervals["(overall)"] {
				t.Fatalf("overall %d families, planned %g, estimate %v", count, ref.Z*math.Sqrt(planned), pair)
			}
		}
	}
}
