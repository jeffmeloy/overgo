package curation

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math/big"
	"slices"
	"strconv"

	"overgo/internal/pyrepr"
)

// combine_sharegpt 6dfb8ff6 rewrite/validity.py and calibration/rubrics/same_facts.yaml.
// The near-duplicate judge uses a different question and different score bands.
const sameFactsRubric = "Text A:\n{a}\n\nText B:\n{b}\n\nDo Text A and Text B state the same facts, with no fact added, removed or changed? Answer with exactly one word: yes or no."

var referenceValidity = calibrateSettings{
	cases: 60, perBand: 50, minSample: 30, bands: []string{"0.5", "0.7", "0.8", "0.9", "0.95", "1.000001"},
	target: "0.9", minYouden: "0.5",
}

type rewriteCalibration struct {
	Units          int         `json:"units"`
	Sample         string      `json:"sample"`
	Constructed    JudgeCounts `json:"constructed"`
	Judged         int         `json:"judged"`
	MeaningRefused string      `json:"meaning_refused,omitempty"`
	Scorer         bool        `json:"scorer"`
	FluencyRefused string      `json:"fluency_refused,omitempty"`
	Preserving     int         `json:"preserving"`
	Disfluent      int         `json:"disfluent"`
}

// fluencyMargin chooses the smallest nonnegative margin maximizing
// sensitivity + specificity. Compare integer counts before rounding.
func fluencyMargin(positive, negative []float64, minYouden string) (string, string) {
	p, n := len(positive), len(negative)
	if p == 0 || n == 0 {
		return "", fmt.Sprintf("no margin without both kinds of case: %d preserving, %d disfluent", p, n)
	}
	slices.Sort(positive)
	slices.Sort(negative)
	best := -1
	margin := 0.0
	for _, x := range append(slices.Concat(positive, negative), 0) {
		if x > 0 {
			continue
		}
		failed, _ := slices.BinarySearch(negative, x)
		missed, _ := slices.BinarySearch(positive, x)
		score := (p-missed)*n + failed*p
		if score > best || score == best && -x < margin {
			best, margin = score, max(0, -x)
		}
	}
	value := decimals(margin)
	if float64(int64(margin)) == margin {
		value = strconv.FormatInt(int64(margin), 10)
	}
	youden := new(big.Rat).SetFrac64(int64(best-p*n), int64(p*n))
	if youden.Cmp(fraction(minYouden)) < 0 {
		j, _ := youden.Float64()
		return "", fmt.Sprintf("the best margin %s reaches Youden's J %s, below min_youden %s", value, decimals(j), minYouden)
	}
	return value, ""
}

// calibrateRewrites derives both limits from this fit alone. Keep only
// the sample's first responses for reuse when the attempt loop starts.
func (run *nearRun) calibrateRewrites(ctx context.Context, table *phraseTable, units rewriteUnits, report *RewriteEvidence) (map[rewriteUnit]rewriteReply, error) {
	cfg := referenceValidity
	byID := make(map[string]rewriteUnit, len(units))
	for u := range units {
		sentence, previous, err := u.hashes()
		if err != nil {
			return nil, err
		}
		byID[sentence+":"+previous] = u
	}
	keys := slices.SortedFunc(maps.Keys(byID), func(a, b string) int { return sampleOrder("deslop-validity", a, b) })
	keys = keys[:min(len(keys), cfg.cases)]
	report.Settings = referenceRewrite
	report.Calibration = rewriteCalibration{Units: len(keys), Sample: digestOf(keys), Scorer: run.scorer != ""}
	result := &report.Calibration
	if len(keys) == 0 {
		result.MeaningRefused = "no rewrite units to calibrate on"
		result.FluencyRefused = result.MeaningRefused
		return nil, nil
	}
	texts := make([]string, len(keys))
	sources := make([][2]string, len(keys))
	checks := map[string]*rewriteCheck{}
	for i, key := range keys {
		u := byID[key]
		texts[i] = u.sentence
		sources[i] = [2]string{key, u.sentence}
		checks[key] = &rewriteCheck{unit: u, run: run, table: table, settings: report.Settings}
	}
	originals, err := run.embedTexts(texts, run.identity.documentTemplate)
	if err != nil {
		return nil, err
	}
	for i, key := range keys {
		checks[key].original = originals[i]
	}
	cases := buildCases(sources, perturbations)
	changed := make([]string, len(cases))
	for i, c := range cases {
		changed[i] = c.text
	}
	vectors, err := run.embedTexts(changed, run.identity.documentTemplate)
	if err != nil {
		return nil, err
	}
	var positives, fluent, broken []float64
	judge := &result.Constructed
	for i, c := range cases {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		check := checks[c.source]
		verdict, err := run.askJudge(sameFactsRubric, check.unit.sentence, c.text)
		if err != nil {
			return nil, err
		}
		if !c.kind.changing {
			positives = append(positives, dot(check.original, vectors[i]))
		}
		if verdict.label != "" {
			if c.kind.changing {
				judge.Negatives++
				if verdict.label == "no" {
					judge.TrueNegatives++
				}
			} else {
				judge.Positives++
				if verdict.label == "yes" {
					judge.TruePositives++
				}
			}
		}
		if result.Scorer && (!c.kind.changing || c.kind.name == "deleted_words" || c.kind.name == "shuffled_words") {
			delta, err := check.fluencyDelta(c.text)
			if err != nil {
				return nil, err
			}
			if c.kind.changing {
				broken = append(broken, roundDecimals(delta))
			} else {
				fluent = append(fluent, roundDecimals(delta))
			}
		}
	}
	result.Preserving, result.Disfluent = len(fluent), len(broken)
	if result.Scorer {
		margin, refused := fluencyMargin(fluent, broken, cfg.minYouden)
		result.FluencyRefused = refused
		if refused == "" {
			report.Settings.FluencyMargin = margin
		}
	} else {
		result.FluencyRefused = "no fluency_scorer role: the condition is unmeasured"
	}
	first := map[rewriteUnit]rewriteReply{}
	var sample []JudgedScore
	seen := make([]int, len(cfg.bands)-1)
	for _, key := range keys {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		check := checks[key]
		u := check.unit
		reply, err := run.rewriteCall(u, units[u], key, 0, report.Settings)
		if err != nil {
			return nil, err
		}
		first[u] = reply
		if reply.failure != "" || check.exactFailure(reply.output, map[string]string{}) != "" {
			continue
		}
		rows, err := run.embedTexts([]string{reply.output}, run.identity.documentTemplate)
		if err != nil {
			return nil, err
		}
		score := roundDecimals(dot(check.original, rows[0]))
		for i := range seen {
			if score < fractionFloat(cfg.bands[i]) || score >= fractionFloat(cfg.bands[i+1]) || seen[i] >= cfg.perBand {
				continue
			}
			seen[i]++
			verdict, err := run.askJudge(sameFactsRubric, u.sentence, reply.output)
			if err != nil {
				return nil, err
			}
			if verdict.label != "" {
				sample = append(sample, JudgedScore{Score: score, Yes: verdict.label == "yes"})
			}
			break
		}
	}
	result.Judged = len(sample)
	rule := ThresholdRule{Target: fractionFloat(cfg.target), MinYouden: fractionFloat(cfg.minYouden), MinSample: uint64(cfg.minSample)}
	choice, err := rule.Choose(sample, positives, *judge)
	if refusal, ok := errors.AsType[*CalibrationRefusal](err); ok {
		result.MeaningRefused = refusal.Reason
	} else if err != nil {
		return nil, err
	} else {
		report.Settings.Meaning = pyrepr.Float(choice.Value)
	}
	return first, nil
}
