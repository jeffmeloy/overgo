package evaluation

import (
	"slices"
	"testing"

	"overgo/internal/runrecord"
)

// TestASuiteReadAgainstItsSourceClipsCompiles holds the motion metrics of a suite whose clips have source clips (VidGen
// renders with -encoder) to what an acceptance policy admits (motion-source-metric): the share of clips stiller than
// their source is a diagnostic recorded neutral, which a record keeps and the policy's contract had refused, so every
// such suite failed with "invalid acceptance metric" before a question was asked.
func TestASuiteReadAgainstItsSourceClipsCompiles(t *testing.T) {
	t.Parallel()
	motion := ClipMotion{Encoder: "fixture",
		Clips:   map[string]FrameSimilarity{"a dog runs": {Neighbours: []float64{0.9, 0.8}, Mean: 0.85, Lowest: 0.8}},
		Sources: map[string]FrameSimilarity{"a dog runs": {Neighbours: []float64{0.7, 0.6}, Mean: 0.65, Lowest: 0.6}},
	}
	metrics := motion.Metrics()
	if !slices.ContainsFunc(metrics, func(metric runrecord.Metric) bool { return metric.Name == StillerThanSourceMetric }) {
		t.Fatalf("a suite read against its source clips records %v; want %s among them", metrics, StillerThanSourceMetric)
	}
	if _, err := newAcceptancePolicy(metrics); err != nil {
		t.Fatalf("the motion metrics of a suite read against its source clips make no acceptance policy: %v", err)
	}
}
