package evaluation

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
)

// protocolSeparator joins the parts of a reading's protocol label: how the
// model was prompted, then each step its suite's texts were written by.
const protocolSeparator = ", "

// wordErrorMetrics are the names a word error rate is published under: a
// transcription report's, and a speech round trip's.
var wordErrorMetrics = []string{wordErrorRateMetric, roundTripErrorMetric}

// WordCounting says in words how a word error rate was counted, from the
// reading's metric and the protocol label it was scored under, so that a
// reader of two rates can see whether they are one measure. A rate counted
// with the recognizers' own normalizer charges a transcript nothing for its
// conventions; a rate counted over the words as each side wrote them charges
// "10" for "ten", and stands above what the same transcripts read the other
// way. It reports false for a metric that is no word error rate.
func WordCounting(metric, protocol string) (string, bool) {
	if !slices.Contains(wordErrorMetrics, metric) {
		return "", false
	}
	if slices.Contains(strings.Split(protocol, protocolSeparator), string(transcriptionWhisperEnglish)) {
		return "the reference and the transcript are both written by the English normalizer of Whisper's evaluation before their words are compared: numbers as digits, contractions and titles spelled out, and no hesitations, symbols or diacritics. It is how the Open ASR leaderboard and the recognizers' own model cards count, without that normalizer's table of British and American spellings, so a word spelled the other way is still an error", true
	}
	return "the reference and the transcript are lowercased, stripped of punctuation and compared word for word as each side wrote them, so a recognizer that writes \"10\" for \"ten\" or \"was not\" for \"wasn't\" is charged for it: the rate stands above what the same transcripts read counted the recognizers' way, and is not to be read against a rate counted that way", true
}

// namedCounting is the normalization a speech round-trip plan's suite names
// for its texts, which is part of how its reading was taken and so of its
// protocol label. A suite that names none, as every suite did before one
// could, adds nothing, and its label stays what it was; a profile that cannot be read is an error.
func namedCounting(ctx context.Context, reader artifact.Reader, plan Plan) ([]string, error) {
	profile, err := requireContent(ctx, reader, plan.body.CaseProfile)
	if err != nil {
		return nil, err
	}
	kind, err := suiteKind(profile.Data)
	if err != nil || kind != speechRoundTripKind {
		return nil, err
	}
	var suite SpeechRoundTripSuite
	if err := json.Unmarshal(profile.Data, &suite); err != nil {
		return nil, fmt.Errorf("evaluation: the speech round trip suite %s: %w", plan.body.CaseProfile, err)
	}
	steps := make([]string, 0, len(suite.Normalization))
	for _, step := range suite.Normalization {
		steps = append(steps, string(step))
	}
	return steps, nil
}

// suiteKind is the kind a suite's profile names.
func suiteKind(profile []byte) (string, error) {
	var named struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(profile, &named); err != nil {
		return "", fmt.Errorf("evaluation: the suite's kind: %w", err)
	}
	return named.Kind, nil
}
