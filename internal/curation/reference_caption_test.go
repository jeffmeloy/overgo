package curation

import (
	"slices"
	"strconv"
	"testing"

	"overgo/internal/testcheck"
)

// TestMediaPanelsBindCalibrationAndModalityEvidence checks combine_sharegpt 6dfb8ff6 media/alignment.py.
// Stage 012 has too few moved captions. A default threshold must not acquire calibrated status.
func TestMediaPanelsBindCalibrationAndModalityEvidence(t *testing.T) {
	expected := pinnedStageEntry(t, "testdata/combine_sharegpt_caption.jsonl.gz", "012-caption-alignment.jsonl.gz")
	vectors := referenceStageVectorsAndEntries(t)
	run := stageRun(t, vectors, nil)
	space, images, _, _ := stageImages(t, vectors)
	pairs := testcheck.Must(run.captionPairs(space, images))(t)
	other := space
	other.Template = "different space"
	if _, err := run.captionPairs(other, images); len(pairs) != 8 || err == nil {
		t.Fatalf("got %d caption pairs or scored incompatible spaces", len(pairs))
	}
	const fallback = "0.2"
	moved := run.shiftedCaptionScores(pairs, images)
	// A second run of the pinned reducer with min_sample=2 exercises the
	// calibrated path on these same seven mismatches. Its result is local to that binding.
	if len(moved) != 7 {
		t.Fatalf("got %d moved pairs", len(moved))
	}
	const name = captionStage + ".max_similarity"
	recorded := ThresholdEvidence{}
	control := testcheck.Must(run.captionThreshold(space, pairs, moved, 2, recorded))(t)
	binding := testcheck.Must(run.captionThreshold(space, pairs, moved, captionMinimum, recorded))(t)
	if got := recorded.Resolve(name, fallback, ProducerOn(control)); !got.Calibrated || got.Value != "0.000000" {
		t.Fatalf("control threshold %+v", got)
	}
	active := recorded.Resolve(name, fallback, ProducerOn(binding))
	if active.Calibrated || active.Value != fallback {
		t.Fatalf("invalid calibration %+v", active)
	}
	reason := active.Reason
	evidence := dumpRow(map[string]any{"refused": reason, "inputs": testcheck.Must(bindingValue(binding))(t)})
	row := dumpRow(map[string]any{"name": name, "value": active.Value, "status": "uncalibrated", "evidence": evidence})
	if want := tableRows(t, expected, "threshold"); !slices.Equal([]string{row}, want) {
		t.Errorf("threshold %s, want %v", row, want)
	}
	threshold := testcheck.Must(strconv.ParseFloat(active.Value, 64))(t)
	var scores, flags []string
	for _, p := range pairs {
		score := roundDecimals(dot(images[p.image], run.vectors[p.hash]))
		flagged := 0
		if score <= threshold {
			flagged = 1
			flags = append(flags, dumpRow(map[string]any{"conv_id": p.id, "detail": "", "flag": "caption-misaligned", "stage": captionStage, "turn_idx": p.turn}))
		}
		scores = append(scores, dumpRow(map[string]any{"conv_id": p.id, "caption_turn": p.turn, "image": p.image, "similarity": decimals(score), "flagged": flagged}))
	}
	slices.Sort(scores)
	slices.Sort(flags)
	requireCloseRows(t, "caption_alignment", scores, tableRows(t, expected, "caption_alignment"), declaredTolerance(t, GoldenEntryTolerance))
	if !slices.Equal(flags, tableRows(t, expected, "conversation_flag")) {
		t.Errorf("wrong caption flags %v", flags)
	}
	t.Logf("moved %d scores %.6g", len(moved), moved)
}
