package trainingworkflow

import (
	"encoding/json"
	"errors"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingprogram"
)

func TestTrainingReusesMatchingBaseHeldoutReport(t *testing.T) {
	t.Parallel()
	var documents []string
	for i := range 24 {
		documents = append(documents, strings.Repeat([]string{"abcd", "dcba", "acdb"}[i%3], 24)[:64+i])
	}
	text := registerTextObjective(t, documents, trainingprogram.MetricTokenAccuracy)
	weights, shapes := testutil.DenseCausalWeights(t, testutil.DenseCausalSpec{Vocab: 8, Hidden: 32, Heads: 2, HeadDim: 16, KVHeads: 1, Intermediate: 64, Layers: 2, Seed: 5})
	writeModelDocument(t, text.model, weights, shapes, `{"model_type":"llama","num_attention_heads":2,"head_dim":16,"max_position_embeddings":64,"rope_theta":10000.0,"rms_norm_eps":1e-6,"tie_word_embeddings":true}`)
	ctx := atCodeRevision(t.Context(), strings.Repeat("a", 40), nil)
	run := func(name string, steps, sequence int, order uint64, source artifact.ID) HeldoutResult {
		t.Helper()
		start := time.Now()
		result := testcheck.Must(RunTextHeldout(ctx, text.store, TextHeldoutRequest{
			Alias: text.alias, ModelDirectory: text.model, OutputDirectory: filepath.Join(text.root, name),
			Steps: steps, MaximumSequence: sequence, Order: order, Host: true,
		}))(t)
		wall := time.Since(start)
		content := testcheck.Must(evaluation.RequireContent(ctx, text.store, result.Verdict))(t)
		var verdict struct {
			Passes struct {
				BaseNS      time.Duration `json:"base_ns"`
				CandidateNS time.Duration `json:"candidate_ns"`
				BaseSource  artifact.ID   `json:"base_source,omitzero"`
			}
		}
		testcheck.NoError(t, json.Unmarshal(content.Data, &verdict))
		p := verdict.Passes
		t.Logf("%s wall=%s base=%s reused=%t candidate=%s cases=%d reads=%d", name, wall, p.BaseNS, p.BaseSource.Valid(), p.CandidateNS, result.Gain.Cases, result.Reads)
		if p.BaseSource != source || p.BaseNS <= 0 || p.CandidateNS <= 0 {
			t.Errorf("%s passes = %+v, want both measured and base source=%s", name, p, source)
		}
		return result
	}
	first := run("first", 12, 64, 1, artifact.ID{})
	replay := run("replay", 12, 64, 1, first.Verdict)
	if first.Baseline != replay.Baseline || first.Candidate != replay.Candidate || first.Gain != replay.Gain ||
		first.Verdict == replay.Verdict || first.Observation == replay.Observation || first.Reads != 1 || replay.Reads != 1 {
		t.Fatalf("repeat changed answers, reused a verdict or charged twice: first=%+v replay=%+v", first, replay)
	}
	facts := testcheck.Must(evaluation.ReadHeldoutVerdict(ctx, text.store, replay.Verdict))(t)
	if facts.Retention.Baseline != first.Baseline || facts.Retention.Candidate != replay.Candidate || facts.Observation != replay.Observation {
		t.Fatalf("reconstructed replay = %+v", facts)
	}
	// The order seed shuffles training alone. Every new checkpoint still pays for its answer.
	another := run("another", 18, 64, 2, first.Verdict)
	if another.Baseline != first.Baseline || another.Trained == first.Trained || another.Candidate == first.Candidate || another.Reads != 2 {
		t.Fatalf("another candidate = %+v", another)
	}
	changed := run("shorter", 12, 32, 1, artifact.ID{})
	if changed.Plan == first.Plan || changed.Baseline == first.Baseline || changed.Reads != 3 {
		t.Fatalf("changed held-out window = %+v", changed)
	}
	// The plan and held-out stream alone cannot identify the scorer.
	ctx = atCodeRevision(t.Context(), strings.Repeat("b", 40), nil)
	fresh := run("revised", 12, 64, 1, artifact.ID{})
	if fresh.Baseline != replay.Baseline || fresh.Candidate != replay.Candidate || fresh.Gain != replay.Gain {
		t.Fatalf("fresh answers differ from replay: %+v vs %+v", fresh, replay)
	}
	ctx = atCodeRevision(t.Context(), "", errors.New("unknown scoring code"))
	run("unknown", 12, 64, 1, artifact.ID{})
}
