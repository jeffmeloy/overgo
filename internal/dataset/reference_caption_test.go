package dataset

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/embedding"
	"overgo/internal/testcheck"
)

const captionStage = "caption-alignment"

type captionPair struct {
	id, source, image, hash string
	turn                    int
}

// captionPairs selects the first assistant text after a sole user image in a shared vector space.
// Equal vector widths alone say nothing about whether a caption and image are comparable.
func (run *nearRun) captionPairs(t *testing.T, space embedding.VectorSpace, images map[string][]float32) []captionPair {
	t.Helper()
	shared := testcheck.Must(canonicalDigest(map[string]any{"model": run.identity.model, "dimension": run.identity.dimension}))(t)
	if space.Modality != "image" || space.Template != shared || space.Model != run.identity.model || space.Dimensions != run.identity.dimension {
		return nil
	}
	var pairs []captionPair
	for _, id := range run.keptIDs() {
		c := run.conversations[id]
		image := -1
		for i, turn := range c.turns {
			if turn.kind != "image" {
				continue
			}
			if image >= 0 || turn.role != roleUser {
				image = -1
				break
			}
			image = i
		}
		if image < 0 {
			continue
		}
		var blob string
		testcheck.NoError(t, json.Unmarshal([]byte(*c.turns[image].payload), &blob))
		for i := image + 1; i < len(c.turns); i++ {
			turn := c.turns[i]
			if turn.kind != turnText || turn.role != roleAssistant {
				continue
			}
			if images[blob] != nil && run.vectors[turn.textHash] != nil {
				pairs = append(pairs, captionPair{id, c.source, blob, turn.textHash, i})
			}
			break
		}
	}
	return pairs
}

// shiftedCaptionScores moves captions only within a source, in the pinned hash order.
func (run *nearRun) shiftedCaptionScores(pairs []captionPair, images map[string][]float32) []float64 {
	bySource := map[string][]captionPair{}
	for _, p := range pairs {
		bySource[p.source] = append(bySource[p.source], p)
	}
	var scores []float64
	for source, group := range bySource {
		if len(group) < 2 {
			continue
		}
		key := captionStage + ":" + source
		slices.SortStableFunc(group, func(a, b captionPair) int {
			return cmp.Compare(artifact.HashUniform(key, a.id), artifact.HashUniform(key, b.id))
		})
		for i, p := range group {
			other := group[(i+1)%len(group)]
			scores = append(scores, dot(images[p.image], run.vectors[other.hash]))
		}
	}
	slices.Sort(scores)
	return scores
}

// TestMediaPanelsBindCalibrationAndModalityEvidence checks combine_sharegpt 6dfb8ff6 media/alignment.py.
// Stage 012 has too few moved captions. A default threshold must not acquire calibrated status.
func TestMediaPanelsBindCalibrationAndModalityEvidence(t *testing.T) {
	expected := pinnedStageEntry(t, "testdata/combine_sharegpt_caption.jsonl.gz", "012-caption-alignment.jsonl.gz")
	vectors := referenceStageVectorsAndEntries(t)
	run := stageRun(t, vectors, nil)
	space, images, _, _ := stageImages(t, vectors)
	pairs := run.captionPairs(t, space, images)
	other := space
	other.Template = "different space"
	if len(pairs) != 8 || len(run.captionPairs(t, other, images)) != 0 {
		t.Fatalf("got %d caption pairs or scored incompatible spaces", len(pairs))
	}
	var members []any
	for _, p := range pairs {
		members = append(members, map[string]any{"conv_id": p.id, "source": p.source, "image": p.image, "caption_turn": p.turn, "caption_hash": p.hash})
	}
	// Defaults declared in CaptionAlignment.config_keys at this pin.
	const minimum = 30
	const fallback = "0.2"
	const chance = "0.01"
	inputs := map[string]any{"pairs": members, "space": []any{testcheck.Must(run.identity.vectorKey())(t), space.Processor}}
	keys := map[string]any{"chance": chance, "min_sample": minimum, "default": fallback}

	moved := run.shiftedCaptionScores(pairs, images)
	// A second run of the pinned reducer with min_sample=2 exercises the
	// calibrated path on these same seven mismatches. Its result is local to that binding.
	if len(moved) != 7 {
		t.Fatalf("got %d moved pairs", len(moved))
	}
	const name = captionStage + ".max_similarity"
	recorded := ThresholdEvidence{}
	calibrate := func(minSample int) CalibrationBinding {
		t.Helper()
		keys["min_sample"] = minSample
		bound := testcheck.Must(run.binding(captionStage, inputs, keys, nil))(t)
		if len(moved) < minSample {
			recorded.Record(name, bound, RefusedFor(fmt.Sprintf("%d moved pairs, fewer than min_sample %d", len(moved), minSample)))
		} else {
			tail := testcheck.Must(strconv.ParseFloat(chance, 64))(t)
			k := max(1, int(math.Ceil((1-tail)*float64(len(moved)))))
			recorded.Record(name, bound, CalibratedTo(decimals(moved[k-1])))
		}
		return bound
	}
	control := calibrate(2)
	binding := calibrate(minimum)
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
