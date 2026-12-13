package mediacapability

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/evaluation"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// TestAGuidancePresetIsOfferedOnlyOnAGain holds a page's read presets to a measured gain (common-controls/gain-only,
// the owner's direction of 2026-11-16: a canned choice is a speed tier, and a guidance method reaches a page only on a
// gain). A preset admitted on no loss beyond chance and showing no gain is not offered, though its reading admits it;
// one whose question or pairwise verdict shows a gain is, where neither shows a loss; one with a gain on one
// instrument and a loss on the other is not; a pending one is not; the speed preset, a speed tier, is offered on no
// loss beyond chance, gain or none, and not on a loss; and a preset the record does not read, a step count or a scale
// from its authors, is offered as declared, as is each preset of a model the record reads nothing of. On the embedded
// record every read preset a page offers but the speed preset shows a gain.
func TestAGuidancePresetIsOfferedOnlyOnAGain(t *testing.T) {
	t.Parallel()
	tie := evaluation.PresetVerdict{Wins: 12, Losses: 9, Ties: 59, Media: 80, Tail: 0.33, Admitted: true}
	gain := evaluation.PresetVerdict{Wins: 40, Losses: 5, Ties: 35, Media: 80, Tail: 0.0001, Admitted: true}
	loss := evaluation.PresetVerdict{Wins: 3, Losses: 55, Ties: 22, Media: 80, Tail: 1, Admitted: false}
	record := presetRecord{Readings: map[string]map[string]presetReading{"Model": {
		"tied":            {Verdict: &tie, Pairwise: &pairwiseReading{Verdict: tie}},
		"gaining":         {Verdict: &tie, Pairwise: &pairwiseReading{Verdict: gain}},
		"asked":           {Verdict: &gain},
		"split":           {Verdict: &gain, Pairwise: &pairwiseReading{Verdict: loss}},
		"tied unpairwise": {Verdict: &tie},
		"pending":         {},
		speedPreset:       {Verdict: &tie, Pairwise: &pairwiseReading{Verdict: tie}},
	}, "Losing": {
		speedPreset: {Verdict: &tie, Pairwise: &pairwiseReading{Verdict: loss}},
	}}}
	declared := []string{"asked", "draft", speedPreset, "gaining", "pending", "split", "tied", "tied unpairwise"}
	if offered := offeredPresets(record, "Model", declared); !slices.Equal(offered, []string{"asked", "draft", speedPreset, "gaining"}) {
		t.Errorf("a page offers %v; want the presets that gained on a reading with no loss, the speed preset with no loss, and the one not read", offered)
	}
	if offered := offeredPresets(record, "Losing", []string{speedPreset}); len(offered) != 0 {
		t.Errorf("a page offers %v, a speed preset whose pairwise reading shows a loss", offered)
	}
	// Another model's page reads none of these readings, so it offers each preset as declared.
	if offered := offeredPresets(record, "Other", declared); !slices.Equal(offered, declared) {
		t.Errorf("another model's page offers %v; want every preset it declares", offered)
	}

	embedded := testcheck.Must(presetReadings())(t)
	for model, presets := range embedded.Readings {
		for preset, reading := range presets {
			names := []string{preset}
			if offered := offeredPresets(embedded, model, names); len(offered) == 1 && preset != speedPreset &&
				!(reading.Verdict.Gained() || reading.Pairwise != nil && reading.Pairwise.Verdict.Gained()) {
				t.Errorf("%s's preset %s is offered with no gain on any reading", model, preset)
			}
		}
	}
}

// TestIncompletePresetEvidenceCannotBeOffered holds a page's read presets to readings of their model's whole suite
// (preset-evidence/do): with 0 and then 1 of a suite's 2 questions answered alike in both arms, AdmitPreset admitted the
// reading, and presetReading.offered offered the speed preset on it, a speed tier needing no gain. The record declares
// each read model's suite by its questions and media, and a record whose verdict or pairwise verdict counts fewer, or
// that reads a model whose suite it does not declare, is refused, so no page offers a preset on it; the speed preset
// read on the whole suite, by its questions and pairwise, is offered.
func TestIncompletePresetEvidenceCannotBeOffered(t *testing.T) {
	t.Parallel()
	// verdict is a verdict admitting the preset with ties alone, over as many media.
	verdict := func(ties uint64, media int) evaluation.PresetVerdict {
		return evaluation.PresetVerdict{Ties: ties, Media: media, Tail: 1, Admitted: true,
			Says: fmt.Sprintf("admitted on no loss beyond chance, which shows no gain: 0 wins, 0 losses and %d ties over %d media", ties, media)}
	}
	suite := map[string]any{"Model": map[string]any{"asks": "one question of each of two pictures", "questions": 2, "media": 2}}
	for name, read := range map[string]struct {
		suites            map[string]any
		verdict, pairwise evaluation.PresetVerdict
	}{
		"the whole suite":                   {suite, verdict(2, 2), verdict(2, 2)},
		"0 of 2 answers in both arms":       {suite, verdict(0, 0), verdict(2, 2)},
		"1 of 2 answers in both arms":       {suite, verdict(1, 1), verdict(2, 2)},
		"1 of 2 media answered pairwise":    {suite, verdict(2, 2), verdict(1, 1)},
		"a suite the record does not state": {nil, verdict(2, 2), verdict(2, 2)},
	} {
		// The record is written as the embedded one is, in JSON, and read as it is.
		data := testcheck.Must(json.Marshal(map[string]any{"judge": "a judge", "suites": read.suites, "readings": map[string]map[string]any{
			"Model": {speedPreset: map[string]any{"verdict": read.verdict, "pairwise": map[string]any{"verdict": read.pairwise}}},
		}}))(t)
		var record presetRecord
		err := strictjson.DecodeBytes(data, &record)
		offered := err == nil && slices.Contains(offeredPresets(record, "Model", []string{speedPreset}), speedPreset)
		if whole := name == "the whole suite"; offered != whole || !whole && (err == nil || !strings.Contains(err.Error(), "its suite declares")) {
			t.Errorf("the speed preset read on %s is offered %t, its record refused for %v; want it offered only on the whole suite, and the record refused otherwise for what its suite declares", name, offered, err)
		}
	}
}
