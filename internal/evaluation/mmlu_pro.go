package evaluation

import (
	"context"
	"encoding/json"
	"fmt"

	"overgo/internal/artifact"
)

const (
	// mmluProReportMedia and mmluProReportSchema name an MMLU-Pro report the store holds.
	//   - an MMLU-Pro suite = a grouped-choice suite => a reading of it writes a grouped-choice report
	//   - a report of this form stays readable because the store keeps it
	mmluProReportMedia  = "application/vnd.overgo.mmlu-pro-report+json"
	mmluProReportSchema = "overgo/mmlu-pro-report/v1"
	// mmluProSchema names the task the store's MMLU-Pro suite is a port of.
	mmluProSchema = "lm-eval/leaderboard-mmlu-pro/v0.1"
	// gluedLetters is the part of a protocol label that marks a likelihood
	// reading of MMLU-Pro taken before its candidates were given the task's
	// target delimiter: each option letter was scored glued to the answer
	// cue, "Answer:A".
	gluedLetters = "letters glued to the cue"
)

// withoutDemonstrations is the part of a protocol label that marks a
// likelihood reading of MMLU-Pro whose questions were asked alone, without
// the five validation demonstrations lm-eval's leaderboard_mmlu_pro gives each
// (mmlu-pro-lm-eval): every such reading taken before the validation split was
// imported. It is no reading of the benchmark as its harness asks it, so it
// heads no MMLU-Pro cell.
const withoutDemonstrations = "without demonstrations"

// HeadsItsMeasure says a reading under protocol is its benchmark's figure, and so may head its measure's cell: a raw
// completion asked without the harness's demonstrations, or with its letters glued to the cue, is kept beside the
// headline until its model is read again the harness's way, and heads none (ChoiceProtocol, SQA-370).
func HeadsItsMeasure(protocol string) bool {
	apart := PromptingRawCompletion.Label() + protocolSeparator
	return protocol != apart+withoutDemonstrations && protocol != apart+gluedLetters
}

// mmluProPrefix reads a plan's case profile as MMLU-Pro's: the demonstrations
// every question follows, and whether the profile is MMLU-Pro's at all.
func mmluProPrefix(ctx context.Context, reader artifact.Reader, plan Plan) (prefix string, mmluPro bool, err error) {
	profile, err := RequireContent(ctx, reader, plan.body.CaseProfile)
	if err != nil {
		return "", false, err
	}
	var suite struct {
		Kind   string `json:"kind"`
		Schema string `json:"schema"`
		Prefix string `json:"prefix"`
	}
	if err := json.Unmarshal(profile.Data, &suite); err != nil {
		return "", false, fmt.Errorf("evaluation: the suite %s: %w", plan.body.CaseProfile, err)
	}
	if suite.Kind != MultipleChoiceKind || suite.Schema != mmluProSchema {
		return "", false, nil
	}
	return suite.Prefix, true, nil
}

// scoredGlued reports whether a plan is a likelihood scoring of MMLU-Pro
// that glued each option letter to the answer cue: the suite of that task,
// under a scorer that names no method, which is every likelihood plan of it
// bound before the delimiter was. Such a record is not a reading of the
// benchmark as its harness asks it, and its label says so.
func scoredGlued(ctx context.Context, reader artifact.Reader, plan Plan) (bool, error) {
	if _, mmluPro, err := mmluProPrefix(ctx, reader, plan); err != nil || !mmluPro {
		return false, err
	}
	scorer, err := RequireContent(ctx, reader, plan.body.Scorer)
	if err != nil {
		return false, err
	}
	var method struct {
		Method string `json:"method"`
	}
	if err := json.Unmarshal(scorer.Data, &method); err != nil {
		return false, fmt.Errorf("evaluation: the scorer %s: %w", plan.body.Scorer, err)
	}
	return method.Method == "", nil
}
