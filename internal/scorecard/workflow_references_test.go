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
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestWorkflowReferencesMatchComfyFixtures holds internal/scorecard/workflow_references.json
// to the exact warm wall time in fixtures/comfy/wan-official/pass_budget.json and the tighter
// of pass-1/pass-2 peak_card_bytes in fixtures/comfy/wan-official/recordings so the embedded
// scorecard ceilings can never drift from the recorded ComfyUI fixtures, and each to the
// machine those were recorded on: Windows, whose environments in the store name it so, and
// whose references 835d439d4 declared without naming it (references-by-machine).
func TestWorkflowReferencesMatchComfyFixtures(t *testing.T) {
	t.Parallel()
	recordedOn := runrecord.Machine{Host: "AI", OS: "windows", Arch: "amd64"}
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
	if len(declaredWorkflowReferences()) != 4 {
		t.Fatalf("declaredWorkflowReferences = %d, want 4 official Wan workflows", len(declaredWorkflowReferences()))
	}
	for _, ref := range declaredWorkflowReferences() {
		if ref.Machine != recordedOn {
			t.Errorf("%s (%s): machine = %s, want %s, where the fixtures were recorded", ref.Model, ref.Variant, ref.Machine, recordedOn)
		}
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
// video-gen reading exceeding its ComfyUI reference wall time or peak memory, in a
// record of the machine the reference was measured on, files a KnownGapKey gap and
// clears as soon as both hold within the reference.
func TestWorkflowReferenceGapsFireOnTimeOrMemoryShortfall(t *testing.T) {
	t.Parallel()
	ref := WorkflowReference{
		Model:         "Wan2.1-T2V-1.3B",
		Task:          recipe.TaskVideoGen,
		Variant:       "t2v-81f",
		Reference:     "ComfyUI 0.46.0",
		Machine:       runrecord.Machine{Host: "fixture-host-reference", OS: "linux", Arch: "amd64"},
		WarmMs:        229230.02,
		PeakCardBytes: 13543333082,
	}
	src := testutil.ArtifactID(t, artifact.KindEvaluation, "wan-user-size")
	makeRow := func(ms, bytes float64) Record {
		return Record{Machine: ref.Machine, Rows: []Row{{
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

// TestTheScorecardSaysNoReferenceStandsOnItsMachine holds the notes a scorecard prints of the workflow references none
// of its readings is compared with: of a model and task whose every reference stands on another machine, or names
// none, it says no reference stands on its machine and where each was measured; of one with a reference on its
// machine, nothing. A verifier is refused a reference gap's key the record can never file, of a reference standing on
// another machine or of none declared, and judges one whose reference stands on its machine.
func TestTheScorecardSaysNoReferenceStandsOnItsMachine(t *testing.T) {
	t.Parallel()
	here := runrecord.Machine{Host: "fixture-host-here", OS: "linux", Arch: "amd64"}
	there := runrecord.Machine{Host: "fixture-host-there", OS: "windows", Arch: "amd64"}
	reference := func(model string, machine runrecord.Machine) WorkflowReference {
		return WorkflowReference{Model: model, Task: recipe.TaskVideoGen, Variant: "t2v-81f", Reference: "ComfyUI 0.46.0", Machine: machine, WarmMs: 1, PeakCardBytes: 1}
	}
	references := []WorkflowReference{reference("both", here), reference("both", there), reference("there", there), reference("unnamed", runrecord.Machine{})}
	notes := Record{Machine: here}.workflowReferenceNotes(references)
	for _, want := range []string{
		"- there video-gen: no reference stands on " + here.String() + ", so none of its readings is compared with one; ComfyUI 0.46.0's (t2v-81f) was measured on " + there.String() + ".",
		"- unnamed video-gen: no reference stands on " + here.String() + ", so none of its readings is compared with one; ComfyUI 0.46.0's (t2v-81f) names no machine it was measured on.",
	} {
		if !strings.Contains(notes, want) {
			t.Errorf("the notes of a record of %s =\n%s\nwant the line %q", here, notes, want)
		}
	}
	if strings.Contains(notes, "- both ") {
		t.Errorf("the notes of a record of %s speak of a model with a reference on it:\n%s", here, notes)
	}
	if notes := (Record{}).workflowReferenceNotes(references[:1]); !strings.Contains(notes, "no reference stands on the machine this record does not name") {
		t.Errorf("the notes of a record that names no machine = %q, want it to say no reference stands on it", notes)
	}
	if notes := (Record{Machine: here}).workflowReferenceNotes(references[:2]); notes != "" {
		t.Errorf("the notes of a record whose every model has a reference on its machine = %q, want none", notes)
	}

	for _, ref := range declaredWorkflowReferences() {
		key := ref.key(userSizeTimeMetric)
		if err := (Record{Machine: ref.Machine}).JudgesReference(key); err != nil {
			t.Errorf("a record of %s, where %s's reference stands, refused its key %s: %v", ref.Machine, ref.Model, key, err)
		}
		if err := (Record{Machine: here}).JudgesReference(key); err == nil || !strings.Contains(err.Error(), "is not judged here") || !strings.Contains(err.Error(), ref.Machine.String()) {
			t.Errorf("a record of %s judges the key %s of %s's reference measured on %s: %v", here, key, ref.Model, ref.Machine, err)
		}
	}
	if err := (Record{Machine: here}).JudgesReference(workflowReferenceKeyPrefix + "0123456789abcdef"); err == nil || !strings.Contains(err.Error(), "names no declared workflow reference") {
		t.Errorf("a reference key no declared reference has was judged: %v", err)
	}
	if err := (Record{Machine: here}).JudgesReference(gapKey(metric.Unmeasured, recipe.TaskVideoGen)); err != nil {
		t.Errorf("a key of no reference gap was refused: %v", err)
	}
}
