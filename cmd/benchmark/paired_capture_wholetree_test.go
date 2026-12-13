//go:build wholetree

package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/benchmarkrecord"
	"overgo/internal/decided"
	"overgo/internal/inference"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// TestGemmaProtocolTokensComeFromItsFixtures builds the frozen Gemma protocol's prompts and forced continuation as
// benchmark -measure-paired builds them on the card, from gemma-4-12B-it's fixtures and the case
// mmlu-pro/default/test/481, and holds them to the digests the protocol freezes, and its control's projections to a
// path the load's switch knows, so the card's measurement, the control-only calibration's and the candidate's alike,
// starts from the tokens the protocol names.
func TestGemmaProtocolTokensComeFromItsFixtures(t *testing.T) {
	root := testcheck.RepoRoot(t)
	protocol := testcheck.Must(readPairedProtocol(filepath.Join(root, "docs", "verification", "gemma-native-precision.json")))(t)
	prompts, forced, err := pairedFixtureTokens(root, protocol, "gemma-4-12B-it", "mmlu-pro/default/test/481")
	testcheck.NoError(t, err)
	for index, want := range protocol.Prompts {
		if got := pairedTokensDigest(prompts[index]); got != want {
			t.Errorf("prompt %d from the fixtures = %+v, want the protocol's %+v", index, got, want)
		}
	}
	if got := pairedTokensDigest(forced); got != protocol.Forced {
		t.Errorf("the forced continuation from the fixtures = %+v, want the protocol's %+v", got, protocol.Forced)
	}
	if _, err := inference.ParseProjectionPath(protocol.Control.Projections); err != nil {
		t.Fatalf("the protocol's control projections: %v", err)
	}
}

// TestGemmaProtocolBindsItsControlCalibration reads the frozen Gemma protocol (docs/verification/gemma-native-precision.json)
// as benchmark -check-paired does, and holds it to measured-rounds/2 frozen from its control-only calibration before
// any candidate comparison. Its inputs are those 57b645566 froze: as measured-rounds/1 froze them (measuredRoundsForm)
// it is ruledGemmaProtocol, the BF16 checkpoint, the aa109b1a8 control on native projections, the 312-, 4096- and
// 8504-token prompts, the seven forced tokens, the chunk and the warmup unchanged, and BF16 serving alone, FP8 being
// another checkpoint and another protocol. Its loss limits, confidence, power and calibration rounds are each an owner's
// decided number, no reading of the noise among them: each one's source cites its decision and the landing that
// recorded the answer ("decided <decision> at <landing>", as internal/decided's constants do) - gemma-throughput-loss
// for the limits, paired-judge-levels for the confidence and power every paired judge decides at, and
// paired-calibration-rounds for the calibration's rounds - and the answer that landing recorded
// (decided.RecordedAnswer) states the value, as a number or a percentage. Its calibration is recorded
// as benchmark -record-paired records it: the control-only record its source names, a mean and a spread at each prompt,
// and exactly the rounds those size, the protocol with two rounds fewer or more refused.
func TestGemmaProtocolBindsItsControlCalibration(t *testing.T) {
	root := testcheck.RepoRoot(t)
	path := filepath.Join(root, "docs", "verification", "gemma-native-precision.json")
	data := testcheck.Must(os.ReadFile(path))(t)
	protocol, err := benchmarkrecord.ParsePairedServingProtocol(data)
	if err != nil {
		t.Fatalf("the Gemma protocol = %v, want it read", err)
	}
	var frozen struct {
		Rounds int `json:"rounds"`
		Rule   struct {
			Version string `json:"version"`
		} `json:"rule"`
		Losses            []float64 `json:"losses"`
		FirstOutputLosses []float64 `json:"first_output_losses"`
		Confidence        float64   `json:"confidence"`
		Power             float64   `json:"power"`
		Calibration       struct {
			Rounds     int       `json:"rounds"`
			Record     string    `json:"record"`
			Means      []float64 `json:"means"`
			Deviations []float64 `json:"deviations"`
		} `json:"calibration"`
		Sources map[string]string `json:"sources"`
	}
	testcheck.NoError(t, json.Unmarshal(data, &frozen))
	calibration := frozen.Calibration
	if frozen.Rule.Version != "measured-rounds/2" || !strings.HasPrefix(calibration.Record, "evidence:") ||
		len(calibration.Means) != len(protocol.Prompts) || len(calibration.Deviations) != len(protocol.Prompts) {
		t.Fatalf("the Gemma protocol freezes %s with calibration %+v, want measured-rounds/2 with its control-only calibration recorded (benchmark -measure-paired, then -record-paired, on the card)",
			frozen.Rule.Version, calibration)
	}
	var fields map[string]any
	testcheck.NoError(t, json.Unmarshal(data, &fields))
	measuredRoundsForm(fields)
	var earlier benchmarkrecord.PairedServingProtocol
	testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(json.Marshal(fields))(t), &earlier))
	if id := testcheck.Must(earlier.ID())(t); id.String() != ruledGemmaProtocol {
		t.Errorf("the Gemma protocol's inputs as measured-rounds/1 froze them are %s, not %s: its checkpoint, control, prompts, forced tokens, chunk or warmup moved", id, ruledGemmaProtocol)
	}
	for _, rounds := range []int{frozen.Rounds - 2, frozen.Rounds + 2} {
		testcheck.NoError(t, json.Unmarshal(data, &fields))
		fields["rounds"] = rounds
		if _, err := benchmarkrecord.ParsePairedServingProtocol(testcheck.Must(json.Marshal(fields))(t)); err == nil {
			t.Errorf("the Gemma protocol at %d rounds, not its %d, was read: its calibration sizes no rounds", rounds, frozen.Rounds)
		}
	}
	if !strings.Contains(frozen.Sources["calibration"], calibration.Record) {
		t.Errorf("the calibration's source %q does not name its record %s", frozen.Sources["calibration"], calibration.Record)
	}
	cited, number := regexp.MustCompile(`decided ([a-z0-9-]+) at ([0-9a-f]{9,40})\b`), regexp.MustCompile(`[0-9]+(?:\.[0-9]+)?%?`)
	for name, field := range map[string]struct {
		decision string
		values   []float64
	}{
		"losses": {"gemma-throughput-loss", frozen.Losses}, "confidence": {"paired-judge-levels", []float64{frozen.Confidence}},
		"power": {"paired-judge-levels", []float64{frozen.Power}}, "calibration": {"paired-calibration-rounds", []float64{float64(calibration.Rounds)}},
		"first_output_losses": {"gemma-first-output-rule", frozen.FirstOutputLosses},
	} {
		citation := cited.FindStringSubmatch(frozen.Sources[name])
		if citation == nil || citation[1] != field.decision {
			t.Errorf("the source of the Gemma protocol's %s, %q, cites no decided number of decision %s (\"decided %s at <landing>\")", name, frozen.Sources[name], field.decision, field.decision)
			continue
		}
		_, answer, err := decided.RecordedAnswer(t.Context(), root, citation[2], citation[1])
		if err != nil {
			t.Errorf("the Gemma protocol's %s cites decision %s at %s, which %v", name, citation[1], citation[2], err)
			continue
		}
		var stated []float64
		for _, token := range number.FindAllString(answer, -1) {
			digits, percent := strings.CutSuffix(token, "%")
			value := testcheck.Must(strconv.ParseFloat(digits, 64))(t)
			if percent {
				value /= 100
			}
			stated = append(stated, value)
		}
		for _, value := range field.values {
			if !slices.Contains(stated, value) {
				t.Errorf("the Gemma protocol's %s freezes %g, which decision %s's answer at %s, %q, does not state", name, value, citation[1], citation[2], answer)
			}
		}
	}
}
