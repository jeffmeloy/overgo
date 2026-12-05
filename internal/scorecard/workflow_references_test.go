package scorecard

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestWorkflowReferencesMatchComfyFixtures holds internal/scorecard/workflow_references.json
// to the exact warm wall time in fixtures/comfy/wan-official/pass_budget.json and the tighter
// of pass-1/pass-2 peak_card_bytes in fixtures/comfy/wan-official/recordings so the embedded
// scorecard ceilings can never drift from the recorded ComfyUI fixtures.
func TestWorkflowReferencesMatchComfyFixtures(t *testing.T) {
	t.Parallel()
	var budget struct {
		Workflows []struct {
			Variant     string  `json:"variant"`
			ComfyWarmMs float64 `json:"comfy_warm_ms"`
		} `json:"workflows"`
	}
	rawBudget := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/comfy/wan-official/pass_budget.json")))(t)
	testcheck.NoError(t, json.Unmarshal(rawBudget, &budget))
	warmByVariant := make(map[string]float64, len(budget.Workflows))
	for _, w := range budget.Workflows {
		warmByVariant[w.Variant] = w.ComfyWarmMs
	}
	if len(declaredWorkflowReferences) != 4 {
		t.Fatalf("declaredWorkflowReferences = %d, want 4 official Wan workflows", len(declaredWorkflowReferences))
	}
	for _, ref := range declaredWorkflowReferences {
		wantMs, ok := warmByVariant[ref.Variant]
		if !ok {
			t.Fatalf("pass_budget.json missing variant %q", ref.Variant)
		}
		if ref.WarmMs != wantMs {
			t.Errorf("%s (%s): warm_ms = %v, want %v from pass_budget.json", ref.Model, ref.Variant, ref.WarmMs, wantMs)
		}
		var wantPeak uint64
		for _, pass := range []string{"pass-1", "pass-2"} {
			recPath := testcheck.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", pass, ref.Variant+".json"))
			var rec struct {
				PeakCardBytes uint64 `json:"peak_card_bytes"`
			}
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(recPath))(t), &rec))
			if rec.PeakCardBytes == 0 {
				t.Fatalf("%s has zero peak_card_bytes", recPath)
			}
			if wantPeak == 0 || rec.PeakCardBytes < wantPeak {
				wantPeak = rec.PeakCardBytes
			}
		}
		if ref.PeakCardBytes != wantPeak {
			t.Errorf("%s (%s): peak_card_bytes = %d, want %d (min of pass-1/pass-2 recordings)", ref.Model, ref.Variant, ref.PeakCardBytes, wantPeak)
		}
	}
}

// TestWorkflowReferenceGapsFireOnTimeOrMemoryShortfall verifies that a user-size
// video-gen reading exceeding its ComfyUI reference wall time or peak memory
// files a KnownGapKey gap and clears as soon as both hold within the reference.
func TestWorkflowReferenceGapsFireOnTimeOrMemoryShortfall(t *testing.T) {
	t.Parallel()
	ref := WorkflowReference{
		Model:         "Wan2.1-T2V-1.3B",
		Task:          recipe.TaskVideoGen,
		Variant:       "t2v-81f",
		Reference:     "ComfyUI 0.46.0",
		WarmMs:        229230.02,
		PeakCardBytes: 13543333082,
	}
	src := testutil.ArtifactID(t, artifact.KindEvaluation, "wan-user-size")
	makeRow := func(ms, bytes float64) Record {
		return Record{Rows: []Row{{
			Name: ref.Model,
			Task: ref.Task,
			Warm: []Cell{
				{Value: ms, Unit: "ms", Direction: runrecord.DirectionMinimize, Source: src, Contract: Contract{Metric: userSizeTimeMetric}},
				{Value: bytes, Unit: "bytes", Direction: runrecord.DirectionMinimize, Source: src, Contract: Contract{Metric: userSizeMemoryMetric}},
			},
		}}}
	}
	if gaps := makeRow(210000, 10e9).workflowReferenceGaps([]WorkflowReference{ref}); len(gaps) != 0 {
		t.Fatalf("readings below reference filed %+v, want none", gaps)
	}
	gaps := makeRow(332000, 18e9).workflowReferenceGaps([]WorkflowReference{ref})
	if len(gaps) != 2 {
		t.Fatalf("readings above time and memory filed %d gaps (%+v), want 2", len(gaps), gaps)
	}
	for _, g := range gaps {
		if !KnownGapKey(g.Key) {
			t.Errorf("gap key %q is not recognized by KnownGapKey", g.Key)
		}
	}
	if !strings.Contains(gaps[0].Title, "wall time") || !strings.Contains(gaps[1].Title, "peak memory") {
		t.Errorf("unexpected gap titles: %q, %q", gaps[0].Title, gaps[1].Title)
	}
	if gaps[0].Key == gaps[1].Key {
		t.Error("time and memory reference gaps share a key")
	}
}
