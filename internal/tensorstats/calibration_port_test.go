package tensorstats

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

// The calibration statistics of the dataset reference (combine_sharegpt, SPEC §14: calibration/estimate.py and
// calibration/select.py at the pin): the judge-corrected rate with its delta-method variance and clamped 95% interval,
// the Youden refusal, the threshold rule, and the threshold evidence bound to the inputs its producer ran on, with the
// one resolver of the value in force. No command calibrates a dataset threshold yet, so the port lives beside its test:
// the first calibrating stage that does (near-calibrate, system-leakage or deslop-validity) moves this file to
// calibration.go with that caller. Wilson intervals land with their first caller (embed selection's measures,
// deslop-validity's se and sp): no recorded vector holds one.

// judgeZ95 is the two-sided 95% normal quantile as the reference writes it (estimate.py Z95, SPEC §14).
const judgeZ95 = 1.959963984540054

// JudgeCounts are a judge's answers on constructed cases: TruePositives yes answers of Positives cases positive by
// construction, TrueNegatives no answers of Negatives cases negative by construction.
type JudgeCounts struct {
	TruePositives, Positives, TrueNegatives, Negatives uint64
}

// CorrectedRate is a rate with the judge's measured error removed (estimate.py Estimate): Rate may fall outside [0, 1]
// in a small sample, Low and High never do.
type CorrectedRate struct {
	Rate, Variance, Low, High float64
	Sensitivity, Specificity  float64
}

// CalibrationRefusal is a calibration that gives no number, with the reference's reason word for word.
type CalibrationRefusal struct {
	Reason string
}

// Error returns the reason.
func (r *CalibrationRefusal) Error() string { return r.Reason }

// JudgeCorrectedRate is the reference's corrected_rate: of samples real cases the judge answered yes yes times; with
// se and sp measured on constructed cases the rate is (p + sp - 1)/(se + sp - 1), refused when that denominator,
// Youden's J, is below minYouden. Where the reference divides by a J of zero (minYouden at or below zero) and raises,
// the port refuses with the same reason.
func JudgeCorrectedRate(yes, samples uint64, judge JudgeCounts, minYouden float64) (CorrectedRate, error) {
	if min(samples, judge.Positives, judge.Negatives) == 0 {
		return CorrectedRate{}, &CalibrationRefusal{Reason: "a sample is empty"}
	}
	n, positives, negatives := float64(samples), float64(judge.Positives), float64(judge.Negatives)
	p, se, sp := float64(yes)/n, float64(judge.TruePositives)/positives, float64(judge.TrueNegatives)/negatives
	youden := se + sp - 1
	if youden < minYouden || youden <= 0 {
		return CorrectedRate{}, &CalibrationRefusal{Reason: fmt.Sprintf("the judge separates too little: se + sp - 1 = %.4f, below %s", youden, referenceFloat(minYouden))}
	}
	rate := (p + sp - 1) / youden
	variance := (p*(1-p)/n + rate*rate*se*(1-se)/positives + (1-rate)*(1-rate)*sp*(1-sp)/negatives) / (youden * youden)
	half := judgeZ95 * math.Sqrt(variance)
	return CorrectedRate{Rate: rate, Variance: variance, Low: clampUnit(rate - half), High: clampUnit(rate + half), Sensitivity: se, Specificity: sp}, nil
}

// JudgedScore is one sampled pair: its score and whether the judge answered yes.
type JudgedScore struct {
	Score float64
	Yes   bool
}

// ThresholdRule is the §14 threshold rule (select.py choose_threshold): the least strict score value, among those
// with at least MinSample sampled pairs at or above it, whose corrected precision has its lower bound at or above
// Target and which Admissible, when set, admits. MinSample is the calibrating stage's configured key; the reference's
// default of 30 is every caller's configuration, not the rule's.
type ThresholdRule struct {
	Target, MinYouden float64
	MinSample         uint64
	Admissible        func(value float64) bool
}

// ThresholdChoice is a chosen value with its evidence: the corrected precision of the pairs at or above it, the recall
// of constructed positives at it (0 with none), and the counts it rests on.
type ThresholdChoice struct {
	Value              float64
	Precision          CorrectedRate
	Recall             float64
	Sampled, JudgedYes uint64
}

// Choose applies the rule to the judged sample. Ties are one candidate value, and every pair scoring at a value counts
// at or above it.
func (rule ThresholdRule) Choose(sample []JudgedScore, constructedPositives []float64, judge JudgeCounts) (ThresholdChoice, error) {
	ordered := slices.SortedFunc(slices.Values(sample), func(a, b JudgedScore) int { return cmp.Compare(a.Score, b.Score) })
	// yesFrom[i] is the yes answers among ordered[i:].
	yesFrom := make([]uint64, len(ordered)+1)
	for i := len(ordered) - 1; i >= 0; i-- {
		yesFrom[i] = yesFrom[i+1]
		if ordered[i].Yes {
			yesFrom[i]++
		}
	}
	for at := range ordered {
		if at > 0 && ordered[at].Score == ordered[at-1].Score {
			continue
		}
		above := uint64(len(ordered) - at)
		if above < rule.MinSample {
			break
		}
		estimate, err := JudgeCorrectedRate(yesFrom[at], above, judge, rule.MinYouden)
		if err != nil {
			return ThresholdChoice{}, err
		}
		value := ordered[at].Score
		if estimate.Low < rule.Target || rule.Admissible != nil && !rule.Admissible(value) {
			continue
		}
		var recall float64
		if len(constructedPositives) > 0 {
			reached := 0
			for _, score := range constructedPositives {
				if score >= value {
					reached++
				}
			}
			recall = float64(reached) / float64(len(constructedPositives))
		}
		return ThresholdChoice{Value: value, Precision: estimate, Recall: recall, Sampled: above, JudgedYes: yesFrom[at]}, nil
	}
	return ThresholdChoice{}, &CalibrationRefusal{Reason: fmt.Sprintf("no threshold reaches a corrected precision of %s at its lower bound", referenceFloat(rule.Target))}
}

// referenceFloat writes a float as the reference's messages do (Python's repr): the shortest digits that read back as
// the same float, a decimal point always, and an exponent only below 1e-4 or from 1e16 up.
func referenceFloat(value float64) string {
	mantissa, exponent, _ := strings.Cut(strconv.FormatFloat(value, 'e', -1, 64), "e")
	if power, _ := strconv.Atoi(exponent); value != 0 && (power < -4 || power >= 16) {
		return fmt.Sprintf("%se%+03d", mantissa, power)
	}
	text := strconv.FormatFloat(value, 'f', -1, 64)
	if !strings.Contains(text, ".") {
		text += ".0"
	}
	return text
}

// ProducerInputs are what a calibrating producer ran on (stage.py reduce_input): InputSet, the hash of its input set
// (its fit population and constructed cases, and the settings of other stages it reads), and Vectors, the search
// identity key of the vectors it reads (model, form, templates and instructions, dimension, chunk budget,
// precision), "none" with no embedder configured, or empty when it reads no vectors.
type ProducerInputs struct {
	InputSet, Vectors string
}

// Hash is the producer's input hash: the input set's alone when it reads no vectors, else the SHA-256 of the canonical
// JSON of [input set, vector key].
func (in ProducerInputs) Hash() string {
	if in.Vectors == "" {
		return in.InputSet
	}
	return digestOf([]string{in.InputSet, in.Vectors})
}

// CalibrationBinding is what a threshold's outcome is bound to (select.py binding): its producer, the producer's input
// hash (ProducerInputs.Hash), the hash of its own configuration, and the model of each of its roles, nil for a role not
// configured. The fields are in the canonical JSON's key order.
type CalibrationBinding struct {
	Config   string             `json:"config"`
	Inputs   string             `json:"inputs"`
	Producer string             `json:"producer"`
	Roles    map[string]*string `json:"roles"`
}

// Digest is the SHA-256 of the binding's canonical JSON, the key its outcome is kept by (select.py _digest).
func (b CalibrationBinding) Digest() string { return digestOf(b) }

// canonicalJSON encodes a value of hex digests, stage, role and model names as the reference's canonical_json does:
// keys in code point order (a struct's fields declared in it), no whitespace, raw UTF-8. Of what the reference escapes,
// encoding/json differs only at U+2028 and U+2029, which no such name holds.
func canonicalJSON(value any) []byte {
	var out bytes.Buffer
	encoder := json.NewEncoder(&out)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		panic(fmt.Sprintf("tensorstats: a binding of strings did not encode: %v", err))
	}
	return bytes.TrimSuffix(out.Bytes(), []byte("\n"))
}

func digestOf(value any) string {
	sum := sha256.Sum256(canonicalJSON(value))
	return hex.EncodeToString(sum[:])
}

// ThresholdOutcome is what one calibration run recorded for a threshold: a calibrated value, or a refusal that
// withdraws whatever an earlier run chose.
type ThresholdOutcome struct {
	calibrated bool
	value      string
	refused    string
}

// CalibratedTo is an outcome that calibrates the threshold to value (record_choice, record_constructed).
func CalibratedTo(value string) ThresholdOutcome {
	return ThresholdOutcome{calibrated: true, value: value}
}

// RefusedFor is an outcome that calibrates nothing, for reason (record_refusal).
func RefusedFor(reason string) ThresholdOutcome { return ThresholdOutcome{refused: reason} }

// ThresholdEvidence keeps every outcome by threshold and the digest of the binding it was recorded on, so a
// calibration stays addressable while the inputs move away from it and back (the reference's threshold row and
// threshold_evidence table). It holds fitted thresholds only: a producer's population enters it only through its
// binding's input hash.
type ThresholdEvidence map[thresholdKey]ThresholdOutcome

type thresholdKey struct{ name, binding string }

// Record keeps outcome for the threshold name on the binding, replacing what that binding held.
func (e ThresholdEvidence) Record(name string, on CalibrationBinding, outcome ThresholdOutcome) {
	e[thresholdKey{name: name, binding: on.Digest()}] = outcome
}

// ProducerState is what the resolver knows of a threshold's producer now: its binding on its current inputs
// (ProducerOn) or why it cannot run (ProducerCannotRun). The zero value is a threshold no stage calibrates.
type ProducerState struct {
	name      string
	current   CalibrationBinding
	cannotRun string
}

// ProducerOn is a producer that can run, on the inputs bound by current.
func ProducerOn(current CalibrationBinding) ProducerState {
	return ProducerState{name: current.Producer, current: current}
}

// ProducerCannotRun is a producer that cannot run now, for reason: a required role not configured
// ("models.judge is not configured"), or an input it cannot read.
func ProducerCannotRun(name, reason string) ProducerState {
	return ProducerState{name: name, cannotRun: reason}
}

// ResolvedThreshold is the value in force for a threshold, whether it is calibrated, and why not when it is not.
type ResolvedThreshold struct {
	Value      string
	Calibrated bool
	Reason     string
}

// Resolve is the reference's resolve_thresholds for one threshold: the outcome recorded on the producer's current
// binding applies, a calibration being reused whenever the inputs match it again; a refusal on them, no outcome for
// them, a producer that cannot run, or no producer at all leaves configured in force, uncalibrated, with the reason.
// configured is the reading stage's configured value (a producer that computes its own, related-groups, passes the
// value it last recorded, as the reference reads it back).
func (e ThresholdEvidence) Resolve(name, configured string, producer ProducerState) ResolvedThreshold {
	uncalibrated := func(reason string) ResolvedThreshold { return ResolvedThreshold{Value: configured, Reason: reason} }
	switch {
	case producer.name == "":
		return uncalibrated("no stage calibrates it")
	case producer.cannotRun != "":
		return uncalibrated(producer.name + " cannot run: " + producer.cannotRun)
	}
	outcome, recorded := e[thresholdKey{name: name, binding: producer.current.Digest()}]
	switch {
	case !recorded:
		return uncalibrated(producer.name + " has not run on the current inputs")
	case outcome.calibrated:
		return ResolvedThreshold{Value: outcome.value, Calibrated: true}
	}
	return uncalibrated(outcome.refused)
}
