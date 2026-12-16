package benchmarkrecord

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/strictjson"
	"overgo/internal/tensorstats"
)

const (
	// PairedServingMediaType identifies the record of one load that served a frozen paired protocol.
	PairedServingMediaType = "application/vnd.overgo.paired-serving+json"
	// PairedServingSchema identifies its wire contract: v2 binds the observed environment and load, each arm's
	// projections, the execution order and each decode's graph reuse, which a v1 record did not, so none is read.
	PairedServingSchema = "overgo/paired-serving/v2"
	// PairedServingAliasRoot scopes the newest record of each protocol and measured tree (PairedServingAlias) and the
	// one record of each set of inputs.
	PairedServingAliasRoot = "benchmarks/paired-serving/"
)

// PairedServingProtocol is a paired serving comparison frozen before a candidate is measured: the checkpoint both arms
// load, the control path and the commit its code is, the candidate path, the prompts and the forced continuation every
// pass decodes, the prompt chunk the load reads them in, how many warmup and measured passes each prompt takes, and the
// rule its records are judged by (Rule). A rule that judges throughput by a loss limit (PairedServingRuleLossLimit)
// also freezes the most of the control's mean throughput the candidate may lose at each prompt (Losses, a fraction of
// it), the most of the control's mean first output it may lose there (FirstOutputLosses, likewise, owner's
// gemma-first-output-rule), the one-sided confidence each bound on a mean loss is taken at (Confidence), the chance it
// gives a candidate no slower than the control of holding each bound (Power), and the control-only calibration that
// sizes its rounds (Calibration): its rounds are none until that calibration is recorded. Sources says where each field's value came
// from; it explains the protocol and is no part of the identity a record binds (ID), which the rule, the limits and the
// calibration are: judged by another rule or limit, or sized by another calibration, the same measurements are
// evidence of another protocol.
type PairedServingProtocol struct {
	Model             artifact.ID              `json:"model"`
	Control           PairedServingPath        `json:"control"`
	Candidate         PairedServingPath        `json:"candidate"`
	Prompts           []PairedServingTokens    `json:"prompts"`
	Forced            PairedServingTokens      `json:"forced"`
	Chunk             int                      `json:"chunk_tokens"`
	Warmups           int                      `json:"warmups"`
	Rounds            int                      `json:"rounds,omitzero"`
	Rule              PairedServingRule        `json:"rule,omitzero"`
	Losses            []float64                `json:"losses,omitzero"`
	FirstOutputLosses []float64                `json:"first_output_losses,omitzero"`
	Confidence        float64                  `json:"confidence,omitzero"`
	Power             float64                  `json:"power,omitzero"`
	Calibration       PairedServingCalibration `json:"calibration,omitzero"`
	Sources           map[string]string        `json:"sources"`
}

// PairedServingCalibration is the control-only measurement a loss-limit protocol is sized by, its design frozen before
// it runs and its readings after: how many measured rounds each prompt takes, both arms the control (Rounds, balanced
// between the arms' two orders), and once recorded, the record that measured them (PublishPairedServing, under the
// protocol as Calibrating answers it), the mean of the control's throughput readings at each prompt (Means), which
// each prompt's loss limit is a fraction of, and how far the paired difference between the arms moved within each
// order at each prompt (Deviations, tokens a second), which sizes the protocol's rounds; and for a protocol that
// freezes first-output limits, the same two of the control's first output (FirstOutputMeans and FirstOutputDeviations,
// milliseconds), which size them too.
type PairedServingCalibration struct {
	Rounds                int         `json:"rounds"`
	Record                artifact.ID `json:"record,omitzero"`
	Means                 []float64   `json:"means,omitzero"`
	Deviations            []float64   `json:"deviations,omitzero"`
	FirstOutputMeans      []float64   `json:"first_output_means,omitzero"`
	FirstOutputDeviations []float64   `json:"first_output_deviations,omitzero"`
}

// lossLimit is one metric a loss-limit protocol judges by a frozen limit: the metric, its unit, how a reading reads it,
// the protocol's limit at each prompt as a fraction of the control's calibrated mean, and the calibration's mean and
// within-order spread of it at each prompt.
type lossLimit struct {
	metric            metric.Name
	unit              string
	read              func(PairedServingReading) float64
	fractions         []float64
	means, deviations []float64
}

// lossLimits are the metrics protocol judges by a loss limit: throughput, and first output where it freezes limits for
// it, which a loss-limit protocol frozen before first output was judged so does not.
func (protocol PairedServingProtocol) lossLimits() []lossLimit {
	calibration := protocol.Calibration
	limits := []lossLimit{{metric.Throughput, "tokens a second", func(reading PairedServingReading) float64 { return reading.ThroughputTokensPerSecond },
		protocol.Losses, calibration.Means, calibration.Deviations}}
	if protocol.FirstOutputLosses != nil {
		limits = append(limits, lossLimit{metric.FirstOutput, "milliseconds", func(reading PairedServingReading) float64 { return reading.FirstOutputMilliseconds },
			protocol.FirstOutputLosses, calibration.FirstOutputMeans, calibration.FirstOutputDeviations})
	}
	return limits
}

// PairedServingRule is the decision rule a protocol freezes with itself before its first record: its version, which
// names what the judge does (judgePairedServing), and the parts of it a reader checks against the version, each fixed
// by it - the bounds it protects, the margin a round is held within and when the measurement stops. A rule is one a
// version defines whole (pairedServingRules), so a changed rule is a new version, and a new version a new protocol ID.
// A protocol frozen before rules were (its rule absent) is replayed (ReplayPairedServing), never measured again.
type PairedServingRule struct {
	Version string        `json:"version"`
	Metrics []metric.Name `json:"metrics"`
	Margin  string        `json:"margin"`
	Stop    string        `json:"stop"`
}

// The decision rules a version names. PairedServingRuleMeasuredRounds judges every protected bound by its measured
// rounds alone. PairedServingRuleLossLimit is the owner's measured-rounds/2 (86be5a6fb, gemma-throughput-qualification):
// it judges throughput at each prompt by the one-sided upper confidence bound on its mean paired loss against a loss
// limit frozen in advance, which no noise raises, over rounds a control-only calibration sizes, and every other bound
// as measured-rounds/1 does. pairedServingRuleDecodeDigest is 1e3b98766's, which held a throughput bound where both
// arms executed the same decode in every round whatever the rounds read: the owner refused it (313367b7b), so no
// protocol freezes it and it judges only the replay of the records it judged (ReplayPairedServing).
const (
	PairedServingRuleMeasuredRounds = "measured-rounds/1"
	PairedServingRuleLossLimit      = "measured-rounds/2"
	pairedServingRuleDecodeDigest   = "decode-digest/1"
	// pairedServingMarginControlSpread holds a round within the control's own movement between consecutive rounds
	// (tensorstats.ConsecutiveSpread), no multiple of it.
	pairedServingMarginControlSpread = "control-consecutive-spread"
	// pairedServingMarginLossLimit holds throughput at a prompt where the one-sided upper confidence bound on the mean
	// paired loss lies below the protocol's limit there, and every other bound as pairedServingMarginControlSpread does.
	pairedServingMarginLossLimit = "throughput-loss-limit"
	// pairedServingStopFixedRounds measures exactly the protocol's warmups and rounds, never more, and takes no pass
	// again.
	pairedServingStopFixedRounds = "fixed-rounds"
	// pairedServingStopCalibratedRounds measures exactly the rounds the protocol's calibration sizes, as
	// pairedServingStopFixedRounds measures its rounds: never more, no pass again, and no look at the candidate's
	// readings before the last.
	pairedServingStopCalibratedRounds = "calibrated-rounds"
	// pairedServingOrders is how many orders a pass can run its two arms in, the control first or the candidate first:
	// a balanced design gives each as many rounds, and a within-order spread takes one degree of freedom from each.
	pairedServingOrders = 2
)

// pairedServingRules are the rules each version defines: every protected metric at each prompt, then the load's usable
// context, within the control's own movement over the fixed rounds, or throughput within its loss limit over the
// calibrated rounds.
func pairedServingRules() map[string]PairedServingRule {
	metrics := []metric.Name{metric.FirstOutput, metric.Throughput, metric.PeakMemory, usableContext}
	rules := map[string]PairedServingRule{
		PairedServingRuleLossLimit: {Version: PairedServingRuleLossLimit, Metrics: metrics, Margin: pairedServingMarginLossLimit, Stop: pairedServingStopCalibratedRounds},
	}
	for _, version := range []string{PairedServingRuleMeasuredRounds, pairedServingRuleDecodeDigest} {
		rules[version] = PairedServingRule{Version: version, Metrics: metrics, Margin: pairedServingMarginControlSpread, Stop: pairedServingStopFixedRounds}
	}
	return rules
}

// equal reports whether rule is other, part for part.
func (rule PairedServingRule) equal(other PairedServingRule) bool {
	return rule.Version == other.Version && slices.Equal(rule.Metrics, other.Metrics) && rule.Margin == other.Margin && rule.Stop == other.Stop
}

// PairedServingPath names a serving path as an arm's record names it, the commit its code is, and the projections its
// load runs it on (inference.ProjectionPath's name), which an arm's executed arithmetic must be. A candidate's commit
// and projections are the code a record measured and the path that code serves (PairedServingRecord.Surface binds
// it), which no protocol frozen before it can name.
type PairedServingPath struct {
	Name        string `json:"name"`
	Commit      string `json:"commit,omitzero"`
	Projections string `json:"projections,omitzero"`
}

// PairedServingTokens names a token sequence by its length and the digest of its IDs.
type PairedServingTokens struct {
	Tokens int    `json:"tokens"`
	Digest string `json:"digest"`
}

// ParsePairedServingProtocol reads a frozen protocol: every field its rule uses set, each with its source, and no
// other, two named paths of which only the control names a commit, distinct prompts, a decision rule a measurement may
// freeze, whole as its version defines it, and the rounds and limits that rule takes (sized). A protocol without a rule
// was frozen before rules were, and is replayed (ReplayPairedServing).
func ParsePairedServingProtocol(data []byte) (PairedServingProtocol, error) {
	var protocol PairedServingProtocol
	if err := strictjson.DecodeBytes(data, &protocol); err != nil {
		return PairedServingProtocol{}, fmt.Errorf("benchmark: paired serving protocol: %w", err)
	}
	digests := make([]string, 0, len(protocol.Prompts))
	for _, prompt := range protocol.Prompts {
		if !validTokens(prompt) || slices.Contains(digests, prompt.Digest) {
			return PairedServingProtocol{}, errors.New("benchmark: paired serving protocol names an empty or repeated prompt")
		}
		digests = append(digests, prompt.Digest)
	}
	if protocol.Model.Kind() != artifact.KindModel || strings.TrimSpace(protocol.Control.Name) == "" ||
		!validCodeCommit(protocol.Control.Commit) || strings.TrimSpace(protocol.Control.Projections) == "" ||
		strings.TrimSpace(protocol.Candidate.Name) == "" || protocol.Candidate.Commit != "" ||
		protocol.Candidate.Projections != "" || protocol.Candidate.Name == protocol.Control.Name ||
		len(protocol.Prompts) == 0 || !validTokens(protocol.Forced) || protocol.Chunk <= 0 || protocol.Warmups < 0 {
		return PairedServingProtocol{}, errors.New("benchmark: paired serving protocol is incomplete")
	}
	if err := measuredRule(protocol.Rule); err != nil {
		return PairedServingProtocol{}, err
	}
	if err := protocol.sized(); err != nil {
		return PairedServingProtocol{}, err
	}
	// A field a protocol may leave out (omitzero) and does is not one it sources.
	value, sourced := reflect.ValueOf(protocol), 0
	for field := range value.Type().Fields() {
		name, options, _ := strings.Cut(field.Tag.Get("json"), ",")
		if name == "sources" || options == "omitzero" && value.FieldByIndex(field.Index).IsZero() {
			continue
		}
		sourced++
		if strings.TrimSpace(protocol.Sources[name]) == "" {
			return PairedServingProtocol{}, fmt.Errorf("benchmark: paired serving protocol does not say where its %s comes from", name)
		}
	}
	if len(protocol.Sources) != sourced {
		return PairedServingProtocol{}, errors.New("benchmark: paired serving protocol sources a field it does not have")
	}
	return protocol, nil
}

// sized refuses a protocol whose rounds and limits are not its rule's. One judged by measured rounds alone measures at
// least two rounds, the fewest with a distance between them that says how far the control moves on its own, and
// freezes no loss limit, confidence, power or calibration. One judged by a loss limit freezes a throughput limit at
// each prompt, above none and below the whole of the control's throughput, a first-output limit at each prompt alike,
// a confidence and a power above the median of Student's distribution, where a bound starts to say more than a coin,
// and below one, and a calibration whose rounds give the arms' orders as many rounds each and more than one each, so
// the paired difference has a spread within each order. Until that calibration is recorded it names no record,
// readings or rounds; once recorded, the control-only record, the control's mean and the paired difference's spread of
// each limited metric at each prompt, and exactly the rounds those size (pairedServingRounds). Only a protocol whose
// calibration was recorded before first output was judged by a limit (owner's gemma-first-output-rule) freezes no
// first-output limit: dropped from a calibrated protocol, the limits leave it another protocol than its calibration
// measured (Calibrating).
func (protocol PairedServingProtocol) sized() error {
	calibration := protocol.Calibration
	if protocol.Rule.Version != PairedServingRuleLossLimit {
		if protocol.Rounds < 2 || protocol.Losses != nil || protocol.FirstOutputLosses != nil || protocol.Confidence != 0 || protocol.Power != 0 ||
			!reflect.ValueOf(calibration).IsZero() {
			return fmt.Errorf("benchmark: a %s protocol measures two rounds or more and freezes no loss limit, confidence, power or calibration", protocol.Rule.Version)
		}
		return nil
	}
	fractions := func(losses []float64) bool {
		return len(losses) == len(protocol.Prompts) && !slices.ContainsFunc(losses, func(loss float64) bool { return !finitePositive(loss) || loss >= 1 })
	}
	if !fractions(protocol.Losses) || protocol.FirstOutputLosses != nil && !fractions(protocol.FirstOutputLosses) ||
		!tensorstats.ValidLevel(protocol.Confidence) || !tensorstats.ValidLevel(protocol.Power) ||
		calibration.Rounds%pairedServingOrders != 0 || calibration.Rounds <= pairedServingOrders {
		return fmt.Errorf("benchmark: a %s protocol freezes a loss limit at each prompt, a fraction above none and below the control's whole throughput, a confidence and a power above one half and below one, and a calibration of rounds balanced between the arms' %d orders, more than one in each", PairedServingRuleLossLimit, pairedServingOrders)
	}
	if calibration.Record == (artifact.ID{}) {
		if protocol.FirstOutputLosses == nil {
			return fmt.Errorf("benchmark: a %s protocol whose calibration is not yet recorded freezes a first-output loss limit at each prompt (first_output_losses)", PairedServingRuleLossLimit)
		}
		if !reflect.DeepEqual(calibration, PairedServingCalibration{Rounds: calibration.Rounds}) || protocol.Rounds != 0 {
			return errors.New("benchmark: a paired serving protocol whose calibration names no record names no calibrated readings or rounds: its calibration sizes them (benchmark -record-paired)")
		}
		return nil
	}
	if protocol.FirstOutputLosses == nil && (calibration.FirstOutputMeans != nil || calibration.FirstOutputDeviations != nil) {
		return errors.New("benchmark: a paired serving protocol that freezes no first-output limit names no calibrated first output")
	}
	for _, limited := range protocol.lossLimits() {
		if calibration.Record.Kind() != artifact.KindEvidence || len(limited.means) != len(protocol.Prompts) || len(limited.deviations) != len(protocol.Prompts) ||
			slices.ContainsFunc(limited.means, func(mean float64) bool { return !finitePositive(mean) }) ||
			slices.ContainsFunc(limited.deviations, func(deviation float64) bool { return !finiteNonnegative(deviation) }) {
			return fmt.Errorf("benchmark: a paired serving protocol's calibration names its control-only record, and the control's mean %s and the paired difference's spread at each prompt", limited.metric)
		}
	}
	if sized := pairedServingRounds(protocol); protocol.Rounds != sized {
		return fmt.Errorf("benchmark: the paired serving protocol measures %d rounds, not the %d its calibration sizes", protocol.Rounds, sized)
	}
	return nil
}

// pairedServingRounds is how many rounds a loss-limit protocol's calibration sizes it to (ParsePairedServingProtocol
// requires exactly these): the most any limited metric at any prompt takes of tensorstats.NoninferiorityTrials, the
// fewest rounds, as many in each of the arms' two orders, at which its one-sided bound at the protocol's confidence
// resolves its limit, its loss fraction of the control's calibrated mean there, with the protocol's power, for a
// candidate whose rounds move as the calibration's did within each order and whose true loss is none: the larger of
// what throughput and first output need. Noise sizes the experiment and never raises its budget. A protocol without a
// recorded calibration has no rounds.
func pairedServingRounds(protocol PairedServingProtocol) int {
	if protocol.Rule.Version != PairedServingRuleLossLimit {
		return 0
	}
	sized := 0
	for _, limited := range protocol.lossLimits() {
		if len(limited.means) != len(limited.fractions) || len(limited.deviations) != len(limited.fractions) {
			return 0
		}
		for index, fraction := range limited.fractions {
			sized = max(sized, tensorstats.NoninferiorityTrials(fraction*limited.means[index], limited.deviations[index], protocol.Confidence, protocol.Power, pairedServingOrders))
		}
	}
	return sized
}

// measuredRule refuses a rule no measurement may freeze: none, the refused decode-digest rule, or one other than its
// version defines.
func measuredRule(rule PairedServingRule) error {
	switch defined, known := pairedServingRules()[rule.Version]; {
	case rule.Version == "":
		return errors.New("benchmark: paired serving protocol freezes no decision rule: it was frozen before rules were, and its records are replayed (benchmark -replay-paired), never measured again")
	case rule.Version == pairedServingRuleDecodeDigest:
		return fmt.Errorf("benchmark: paired serving protocol freezes the %s rule, which held throughput by the same decode whatever the rounds read, and which only replays the records it judged", rule.Version)
	case !known:
		return fmt.Errorf("benchmark: paired serving protocol freezes the %s rule, which no judge defines", rule.Version)
	case !rule.equal(defined):
		return fmt.Errorf("benchmark: paired serving protocol changes the %s rule (%+v, not %+v): a changed rule is a new version and a new protocol", rule.Version, rule, defined)
	}
	return nil
}

// ID identifies what the protocol freezes, its sources aside, its decision rule, loss limits, confidence, power and
// calibration among it: a record measured under another protocol, judged by another rule or limit, or sized by another
// calibration, is no evidence for this one.
func (protocol PairedServingProtocol) ID() (artifact.ID, error) {
	protocol.Sources = nil
	return artifact.JSONID(artifact.KindProfile, protocol)
}

// Calibrating is the protocol a loss-limit protocol's control-only calibration measures, to which PublishPairedServing
// binds its record: the protocol as frozen before the calibration ran, its loss limits, confidence, power and
// calibration rounds among it, with no calibration readings and no rounds. A limit, confidence or power changed after
// the calibration is another protocol, which the calibration did not measure, so no reading of the noise sets a limit.
func (protocol PairedServingProtocol) Calibrating() PairedServingProtocol {
	protocol.Rounds = 0
	protocol.Calibration = PairedServingCalibration{Rounds: protocol.Calibration.Rounds}
	return protocol
}

// CalibratePairedServing records record, a loss-limit protocol's control-only calibration, into protocol, whose
// calibration is not yet recorded (pairedServingCalibration): it answers the protocol with the record, the control's
// mean throughput and the paired difference's spread within each order at each prompt, and the rounds those size
// (pairedServingRounds).
func CalibratePairedServing(protocol PairedServingProtocol, record PairedServingRecord) (PairedServingProtocol, error) {
	if protocol.Rule.Version != PairedServingRuleLossLimit || protocol.Calibration.Record != (artifact.ID{}) {
		return PairedServingProtocol{}, fmt.Errorf("benchmark: only a %s protocol whose calibration is not yet recorded takes a calibration, not a %s protocol calibrated by %s", PairedServingRuleLossLimit, protocol.Rule.Version, protocol.Calibration.Record)
	}
	calibration, err := pairedServingCalibration(protocol, record)
	if err != nil {
		return PairedServingProtocol{}, err
	}
	protocol.Calibration = calibration
	protocol.Rounds = pairedServingRounds(protocol)
	return protocol, nil
}

// pairedServingCalibration reads record as the control-only calibration of protocol: a record of the protocol as
// Calibrating answers it, on its checkpoint, forced continuation and chunk, whose two arms are both its control, that
// ran each of its prompts' warmups and its calibration's rounds one after another in its order, each decode replaying
// its captured graphs, every pass of both arms executing one path and none failing, and no round beside other work. It answers the calibration with the
// record, the mean of the control's throughput readings in the rounds of each prompt and the spread within each order
// of the paired difference between the pass that led and the one that followed (pairedServingEstimate), or every way the
// record is not that calibration.
func pairedServingCalibration(protocol PairedServingProtocol, record PairedServingRecord) (PairedServingCalibration, error) {
	id, err := protocol.Calibrating().ID()
	if err != nil {
		return PairedServingCalibration{}, err
	}
	calibration := PairedServingCalibration{Rounds: protocol.Calibration.Rounds, Record: record.ID}
	var refused, contention []string
	if record.Protocol != id {
		refused = append(refused, fmt.Sprintf("it measured protocol %s, not the calibration's %s", record.Protocol, id))
	}
	if record.Model != protocol.Model || record.Forced != protocol.Forced.Digest || record.Chunk != protocol.Chunk {
		refused = append(refused, "it loaded another checkpoint, decoded another forced continuation or read prompts in another chunk")
	}
	for _, arm := range []PairedServingArm{record.Control, record.Candidate} {
		if arm.Path != protocol.Control.Name || arm.Commit != protocol.Control.Commit || arm.Projections != protocol.Control.Projections {
			refused = append(refused, fmt.Sprintf("an arm ran %q at %s on %s projections, not the control, %q at %s on %s", arm.Path, arm.Commit, arm.Projections, protocol.Control.Name, protocol.Control.Commit, protocol.Control.Projections))
		}
	}
	ordered, reused, controlPaths, candidatePaths := pairedServingPasses(protocol.Forced.Tokens, record.Prompts)
	if !ordered || !reused {
		refused = append(refused, "its passes did not run one after another in the protocol's order, or a decode replayed no captured graph")
	}
	if paths := slices.Compact(slices.Sorted(slices.Values(slices.Concat(controlPaths, candidatePaths)))); len(paths) != 1 {
		refused = append(refused, fmt.Sprintf("its arms executed %d paths, not the control's one", len(paths)))
	}
	if len(record.Prompts) != len(protocol.Prompts) {
		refused = append(refused, fmt.Sprintf("it measured %d prompts, not the protocol's %d", len(record.Prompts), len(protocol.Prompts)))
	}
	for index, want := range protocol.Prompts {
		if index >= len(record.Prompts) {
			break
		}
		prompt := record.Prompts[index]
		if prompt.Tokens != want.Tokens || prompt.Digest != want.Digest || len(prompt.Warmups) != protocol.Warmups || len(prompt.Rounds) != calibration.Rounds {
			refused = append(refused, fmt.Sprintf("it holds %d warmups and %d rounds of a %d-token prompt in the place of the protocol's %d-token prompt, not %d and %d", len(prompt.Warmups), len(prompt.Rounds), prompt.Tokens, want.Tokens, protocol.Warmups, calibration.Rounds))
			continue
		}
		if contended, clean, work := contendedRounds(prompt.Rounds); len(contended) > 0 {
			contention = append(contention, fmt.Sprintf("rounds %v of the %d-token prompt ran beside other work (%s), leaving %d clean of the %d a calibration sizes the protocol from", contended, want.Tokens, strings.Join(work, ", "), len(clean), calibration.Rounds))
		}
		for pass, turn := range slices.Concat(prompt.Warmups, prompt.Rounds) {
			if turn.Control.Failure != "" || turn.Candidate.Failure != "" {
				refused = append(refused, fmt.Sprintf("pass %d of the %d-token prompt failed", pass, want.Tokens))
			}
		}
		every := make([]int, len(prompt.Rounds))
		for round := range every {
			every[round] = round
		}
		for _, limited := range protocol.lossLimits() {
			var readings, differences []float64
			for _, turn := range prompt.Rounds {
				first, second := limited.read(turn.Control), limited.read(turn.Candidate)
				readings, differences = append(readings, first, second), append(differences, first-second)
			}
			estimate, ok := pairedServingEstimate(differences, protocol.Warmups, every)
			if !ok {
				refused = append(refused, fmt.Sprintf("the rounds of the %d-token prompt leave no spread of %s within each order", want.Tokens, limited.metric))
				continue
			}
			mean := 0.0
			for _, reading := range readings {
				mean += reading / float64(len(readings))
			}
			if limited.metric == metric.FirstOutput {
				calibration.FirstOutputMeans, calibration.FirstOutputDeviations = append(calibration.FirstOutputMeans, mean), append(calibration.FirstOutputDeviations, estimate.Deviation)
			} else {
				calibration.Means, calibration.Deviations = append(calibration.Means, mean), append(calibration.Deviations, estimate.Deviation)
			}
		}
	}
	if len(refused) > 0 {
		return PairedServingCalibration{}, fmt.Errorf("benchmark: paired serving record %s is not the protocol's control-only calibration: %s", record.ID, strings.Join(slices.Concat(refused, contention), "; "))
	}
	if len(contention) > 0 {
		return PairedServingCalibration{}, fmt.Errorf("benchmark: paired serving record %s: %w: %s", record.ID, errCalibrationContended, strings.Join(contention, "; "))
	}
	return calibration, nil
}

// pairedServingEstimate reads losses, a prompt's paired loss in each of rounds, its measured rounds by their place
// after warmups passes, as the two orders its rounds alternate (tensorstats.EstimateLoss): the control leads even
// passes and the candidate odd ones, so each round's order is its pass's parity, kept where some rounds are left out,
// and what running first or second does to a pass leaves the estimate and its spread.
func pairedServingEstimate(losses []float64, warmups int, rounds []int) (tensorstats.LossEstimate, bool) {
	var orders [pairedServingOrders][]float64
	for at, loss := range losses {
		order := (warmups + rounds[at]) % pairedServingOrders
		orders[order] = append(orders[order], loss)
	}
	return tensorstats.EstimateLoss(orders[:]...)
}

// contendedRounds are the rounds a pass of which ran beside other work (PairedServingReading.Competing), the rounds
// left clean, and the work that ran beside them, each name once.
func contendedRounds(rounds []PairedServingTurn) (contended, clean []int, work []string) {
	for round, turn := range rounds {
		if beside := slices.Concat(turn.Control.Competing, turn.Candidate.Competing); len(beside) > 0 {
			contended, work = append(contended, round), append(work, beside...)
			continue
		}
		clean = append(clean, round)
	}
	slices.Sort(work)
	return contended, clean, slices.Compact(work)
}

// errCalibrationContended marks an otherwise complete control-only calibration.
var errCalibrationContended = errors.New("control-only calibration interrupted by competing work")

// contentionOnly permits a retry only when the same checks that judge the
// record find no independent reason to reject it (SQA-855).
func contentionOnly(ctx context.Context, reader artifact.Reader, protocol PairedServingProtocol, record PairedServingRecord) (bool, error) {
	if protocol.Rule.Version == PairedServingRuleLossLimit && !protocol.Calibration.Record.Valid() {
		_, err := pairedServingCalibration(protocol, record)
		return errors.Is(err, errCalibrationContended), nil
	}
	judged := judgePairedServing(protocol, record.Protocol, record, record.Surface, record.Environment.Host)
	if !judged.contentionOnly {
		return false, nil
	}
	checked, err := calibratedVerdict(ctx, reader, protocol, record, judged)
	return checked.contentionOnly, err
}

// PairedServingAlias names the newest record of the protocol identified by protocol that a tree whose inference surface
// is surface measured: each measured tree's verdict stays its own, a later candidate's beside an earlier's.
func PairedServingAlias(protocol artifact.ID, surface string) string {
	return PairedServingAliasRoot + protocol.String() + "/" + surface
}

// PairedServingRecord is what one load measured of a frozen protocol: on the model, in the environment the load ran in
// (its host, card and device libraries, read after the load), a binary whose inference surface
// (inferencesurface.Digest) is Surface ran both arms through every pass of each prompt in the protocol's order, the
// control leading pass i of a prompt where i is even, warmups counted first, each decoding the forced tokens, and each
// reading numbered by its place in the load's order from 1 (PairedServingReading.Sequence). It keeps every pass,
// warmups and failures among them, and each arm's own peak, and states no verdict: CheckPairedServing derives it. A
// loss-limit protocol's control-only calibration is a record whose arms are both the control (pairedArms), of the
// protocol as Calibrating answers it.
type PairedServingRecord struct {
	Version     uint16                `json:"version"`
	Protocol    artifact.ID           `json:"protocol"`
	Model       artifact.ID           `json:"model"`
	Environment runrecord.Environment `json:"environment"`
	Load        PairedServingLoad     `json:"load"`
	Surface     string                `json:"surface"`
	Forced      string                `json:"forced"`
	Chunk       int                   `json:"chunk_tokens"`
	Control     PairedServingArm      `json:"control"`
	Candidate   PairedServingArm      `json:"candidate"`
	Prompts     []PairedServingPrompt `json:"prompts"`
	ID          artifact.ID           `json:"-"`
}

// PairedServingLoad is the one load a record measured: the card it loaded on, as its environment names it, the recipe
// it served the model by and the residency its weights realized.
type PairedServingLoad struct {
	Device    string      `json:"device"`
	Recipe    artifact.ID `json:"recipe"`
	Residency string      `json:"residency"`
}

// PairedServingArm is one arm of a load: the path the protocol names it by, the commit its code is, the projections
// the load ran it on (inference.ProjectionPath's name), and the longest context the load could serve on it, its usable
// context.
type PairedServingArm struct {
	Path          string `json:"path"`
	Commit        string `json:"commit"`
	Projections   string `json:"projections"`
	ContextTokens int    `json:"context_tokens"`
}

// PairedServingPrompt is one prompt's passes, its warmups and then its measured rounds.
type PairedServingPrompt struct {
	Tokens  int                 `json:"tokens"`
	Digest  string              `json:"digest"`
	Warmups []PairedServingTurn `json:"warmups"`
	Rounds  []PairedServingTurn `json:"rounds"`
}

// PairedServingTurn is one pass of both arms at a prompt, one after the other.
type PairedServingTurn struct {
	Control   PairedServingReading `json:"control"`
	Candidate PairedServingReading `json:"candidate"`
}

// PairedServingReading is what one arm read in one pass, the pass's place in the load's order (Sequence): the time to
// its first output, the forced tokens it decoded a second after that, the most device memory it held from the pass's
// start, a digest of the arithmetic its graphs executed (executor.RecordPrecision), which a fallback changes, a digest
// of the arithmetic its forced decode alone executed (DecodeExecuted), absent from records made before it, and the
// captured graphs its decode launched and instantiated, which show it reused them; or why it failed, with no reading.
// Either way it names the build and test work that ran beside it on the machine (Competing, read as it started and as
// it ended, sorted and each once, absent where none ran and from records made before it): a pass with any is contended,
// and its round is compared with nothing.
type PairedServingReading struct {
	Sequence                  int      `json:"sequence"`
	FirstOutputMilliseconds   float64  `json:"first_output_ms,omitzero"`
	ThroughputTokensPerSecond float64  `json:"throughput_tokens_per_second,omitzero"`
	PeakDeviceBytes           uint64   `json:"peak_device_bytes,omitzero"`
	Executed                  string   `json:"executed,omitzero"`
	DecodeExecuted            string   `json:"decode_executed,omitzero"`
	GraphLaunches             uint64   `json:"graph_launches,omitzero"`
	GraphInstantiations       uint64   `json:"graph_instantiations,omitzero"`
	Failure                   string   `json:"failure,omitzero"`
	Competing                 []string `json:"competing,omitzero"`
	// Selected holds the greedy pick after the prompt and after each forced
	// token. These are observations, independent of the timing verdict. Old
	// records have none and say nothing about agreement.
	Selected greedyPicks `json:"selected,omitzero"`
	// All three counters are absent from historical passes. Zero is an observation.
	KernelLaunches                *uint64 `json:"kernel_launches,omitempty"`
	GraphUpdates                  *uint64 `json:"graph_updates,omitempty"`
	ComputeStreamSynchronizations *uint64 `json:"compute_stream_synchronizations,omitempty"`
}

func (reading PairedServingReading) hasCounters() bool {
	return reading.KernelLaunches != nil && reading.GraphUpdates != nil && reading.ComputeStreamSynchronizations != nil
}

type greedyPicks []int32

// UnmarshalJSON refuses nulls, which decoding into integers would turn
// into valid vocabulary ID zero. A historical reading omits the field.
func (p *greedyPicks) UnmarshalJSON(data []byte) error {
	var picks []*int32
	if err := json.Unmarshal(data, &picks); err != nil {
		return err
	}
	if len(picks) == 0 {
		return errors.New("benchmark: empty greedy picks")
	}
	ids := make(greedyPicks, len(picks))
	for i, pick := range picks {
		if pick == nil || *pick < 0 {
			return fmt.Errorf("benchmark: invalid greedy picks at step %d", i)
		}
		ids[i] = *pick
	}
	*p = ids
	return nil
}

var pairedServingCodec = sync.OnceValue(func() artifact.DocumentCodec[PairedServingRecord] {
	return artifact.JSONDocumentCodec(
		"paired serving record", artifact.KindEvidence, PairedServingMediaType, PairedServingSchema,
		canonicalizePairedServing,
		func(value PairedServingRecord) artifact.ID { return value.ID },
		func(value *PairedServingRecord, id artifact.ID) { value.ID = id },
	)
})

// PublishPairedServing commits the record data holds, with the environment it ran in, as the newest of protocol that
// the tree whose inference surface is surface measured (PairedServingAlias), citing the checkpoint it loaded and the
// environment. The committing tree is the measured code: a record of another protocol, or whose inference surface is
// not surface, the committing tree's, is refused. Its inputs, every field but the readings, hold one record: the same
// record again is answered as committed, and other readings at the same inputs are refused, so a measurement taken
// again of unchanged code on an unchanged load cannot replace the one before. Only a record short solely because
// rounds ran beside other work may give way (contentionOnly): at 937a35ed0 a Gemma comparison
// four of whose rounds ran beside another session's tests held its inputs, and its clean re-measurement was refused.
func PublishPairedServing(ctx context.Context, repository artifact.Repository, protocol PairedServingProtocol, data []byte, surface string) (PairedServingRecord, error) {
	id, err := protocol.ID()
	if err != nil {
		return PairedServingRecord{}, err
	}
	var value PairedServingRecord
	if err := strictjson.DecodeBytes(data, &value); err != nil {
		return PairedServingRecord{}, fmt.Errorf("benchmark: paired serving record: %w", err)
	}
	if value.Protocol != id || value.Surface != surface {
		return PairedServingRecord{}, fmt.Errorf("benchmark: the paired serving record measured protocol %s and inference surface %s, not %s and this tree's %s", value.Protocol, value.Surface, id, surface)
	}
	// A record predating pick capture has no selections on any pass.
	// Mixing old and new readings would silently lose part of a comparison.
	var present, absent, counted, uncounted bool
	for _, prompt := range value.Prompts {
		for _, turn := range slices.Concat(prompt.Warmups, prompt.Rounds) {
			for _, reading := range []PairedServingReading{turn.Control, turn.Candidate} {
				if reading.Failure != "" {
					continue
				}
				counted = counted || reading.hasCounters()
				uncounted = uncounted || !reading.hasCounters()
				if reading.Selected == nil {
					absent = true
					continue
				}
				present = true
				if len(reading.Selected)-1 != protocol.Forced.Tokens {
					return PairedServingRecord{}, fmt.Errorf("benchmark: invalid greedy picks in pass %d", reading.Sequence)
				}
			}
		}
	}
	if present && absent {
		return PairedServingRecord{}, errors.New("benchmark: incomplete greedy picks across paired passes")
	}
	if counted && uncounted {
		return PairedServingRecord{}, errors.New("benchmark: incomplete decode counters across paired passes")
	}
	record, err := pairedServingCodec().NewInitial(value)
	if err != nil {
		return PairedServingRecord{}, err
	}
	inputs, err := pairedServingInputsAlias(record)
	if err != nil {
		return PairedServingRecord{}, err
	}
	committed, found, err := pairedServingCodec().Resolve(ctx, repository, inputs)
	var replaced artifact.ID
	switch {
	case err != nil:
		return PairedServingRecord{}, err
	case found && committed.ID == record.ID:
		return committed, nil
	case found:
		retry, err := contentionOnly(ctx, repository, protocol, committed)
		if err != nil {
			return PairedServingRecord{}, err
		}
		if !retry {
			return PairedServingRecord{}, fmt.Errorf("benchmark: the store holds paired serving record %s at the inputs of %s: other readings of unchanged code on an unchanged load are refused", committed.ID, record.ID)
		}
		replaced = committed.ID
	}
	environment, err := record.Environment.Batch(inputs + "/environment")
	if err != nil {
		return PairedServingRecord{}, err
	}
	// An environment an earlier record ran in is held already, which changes nothing.
	if _, err := artifact.Publish(ctx, repository, environment); err != nil {
		return PairedServingRecord{}, err
	}
	alias := PairedServingAlias(id, surface)
	previous, _, err := artifact.ResolveAlias(ctx, repository, alias)
	if err != nil {
		return PairedServingRecord{}, err
	}
	// A batch key names one content: a record that replaces a contended one is committed under a key naming it.
	key := inputs
	if replaced.Valid() {
		key = inputs + "/replacing/" + replaced.String()
	}
	batch, err := pairedServingCodec().Batch(key, record, artifact.DependencyLineage(record.ID, record.Model, record.Environment.ID),
		[]artifact.AliasBinding{artifact.AliasMove(inputs, record.ID, replaced), artifact.AliasMove(alias, record.ID, previous)})
	if err != nil {
		return PairedServingRecord{}, err
	}
	_, err = artifact.CommitBatch(ctx, repository, batch)
	return record, err
}

// pairedServingInputsAlias names the one record of record's inputs: every field of it but its readings.
func pairedServingInputsAlias(record PairedServingRecord) (string, error) {
	inputs := record
	inputs.ID = artifact.ID{}
	inputs.Prompts = slices.Clone(record.Prompts)
	for index := range inputs.Prompts {
		inputs.Prompts[index].Warmups, inputs.Prompts[index].Rounds = nil, nil
	}
	id, err := artifact.JSONID(artifact.KindProfile, inputs)
	return PairedServingAliasRoot + "inputs/" + id.String(), err
}

func canonicalizePairedServing(value *PairedServingRecord) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || value.Protocol.Kind() != artifact.KindProfile ||
		value.Model.Kind() != artifact.KindModel ||
		!validLowerDigest(value.Surface, 32) || !validLowerDigest(value.Forced, 32) || value.Chunk <= 0 ||
		!validArm(value.Control) || !validArm(value.Candidate) || !pairedArms(value.Control, value.Candidate) || len(value.Prompts) == 0 {
		return errors.New("run record: incomplete paired serving identity")
	}
	environment, err := runrecord.NewEnvironment(value.Environment)
	if err != nil {
		return fmt.Errorf("run record: paired serving environment: %w", err)
	}
	libraries := environment.Libraries
	if environment.Device != value.Load.Device || strings.TrimSpace(value.Load.Device) == "" ||
		libraries.Driver == "" || libraries.CUDA <= 0 || len(libraries.Numeric) == 0 ||
		value.Load.Recipe.Kind() != artifact.KindRecipe || strings.TrimSpace(value.Load.Residency) == "" {
		return errors.New("run record: a paired serving load names no card it ran on, the device libraries it ran on, its recipe or its residency")
	}
	value.Environment = environment
	for _, prompt := range value.Prompts {
		if !validTokens(PairedServingTokens{Tokens: prompt.Tokens, Digest: prompt.Digest}) {
			return errors.New("run record: paired serving prompt is unnamed")
		}
		for _, pass := range slices.Concat(prompt.Warmups, prompt.Rounds) {
			if !validReading(pass.Control) || !validReading(pass.Candidate) {
				return fmt.Errorf("run record: a pass of the %d-token prompt is neither a reading nor a failure", prompt.Tokens)
			}
		}
	}
	return nil
}

// pairedArms reports whether a record's arms are a comparison, two paths on two projections, or a control-only
// calibration, one path at one commit on one projections in both.
func pairedArms(control, candidate PairedServingArm) bool {
	same := control.Path == candidate.Path && control.Commit == candidate.Commit && control.Projections == candidate.Projections
	return same || control.Path != candidate.Path && control.Projections != candidate.Projections
}

func validArm(arm PairedServingArm) bool {
	return strings.TrimSpace(arm.Path) != "" && validCodeCommit(arm.Commit) && strings.TrimSpace(arm.Projections) != "" &&
		arm.ContextTokens > 0
}

func validTokens(tokens PairedServingTokens) bool {
	return tokens.Tokens > 0 && validLowerDigest(tokens.Digest, 32)
}

// validReading is a pass at its place in the load's order that failed, with no reading, or read every metric, the
// arithmetic it executed and its decode's graphs, none instantiated past those launched; the work beside it named, if
// any ran, each name once and in order.
func validReading(reading PairedServingReading) bool {
	competing := reading.Competing
	if reading.Sequence <= 0 || slices.Contains(competing, "") || !slices.IsSorted(competing) || len(slices.Compact(slices.Clone(competing))) != len(competing) {
		return false
	}
	if reading.Failure != "" {
		return reflect.DeepEqual(reading, PairedServingReading{Sequence: reading.Sequence, Failure: reading.Failure, Competing: competing})
	}
	if !reading.hasCounters() && (reading.KernelLaunches != nil || reading.GraphUpdates != nil || reading.ComputeStreamSynchronizations != nil) {
		return false
	}
	return finitePositive(reading.FirstOutputMilliseconds) && finitePositive(reading.ThroughputTokensPerSecond) &&
		reading.PeakDeviceBytes > 0 && validLowerDigest(reading.Executed, 32) && reading.GraphInstantiations <= reading.GraphLaunches &&
		(reading.DecodeExecuted == "" || validLowerDigest(reading.DecodeExecuted, 32))
}

// PairedServingOutcome is what a paired serving record says of its candidate.
type PairedServingOutcome string

const (
	// PairedServingPass is complete comparable evidence with every protected bound held.
	PairedServingPass PairedServingOutcome = "pass"
	// PairedServingFail is measured harm: a candidate that failed a pass, or broke a protected bound.
	PairedServingFail PairedServingOutcome = "fail"
	// PairedServingInconclusive is missing, mismatched or short evidence, which is never a pass.
	PairedServingInconclusive PairedServingOutcome = "inconclusive"
)

// PairedServingVerdict is the outcome, every protected bound judged, and every fact that made it short of a pass.
type PairedServingVerdict struct {
	// contentionOnly is derived locally, never accepted from a saved verdict.
	contentionOnly bool
	Protocol       artifact.ID          `json:"protocol"`
	Record         artifact.ID          `json:"record,omitzero"`
	Outcome        PairedServingOutcome `json:"outcome"`
	Bounds         []PairedServingBound `json:"bounds,omitempty"`
	Reasons        []string             `json:"reasons,omitempty"`
}

// PairedServingBound is one protected metric at one prompt, or at none for the load's usable context: the median of
// each arm's measured rounds, how far the control moved between consecutive rounds of its own
// (tensorstats.ConsecutiveSpread), and how much worse than the control the candidate read in each round. It is broken
// when the candidate read worse in every round by more than the control moves alone, and held when it read worse by no
// more than that in every round: positive evidence, round by round, that the candidate keeps the bound. A bound neither
// broken nor held is mixed, rounds of harm beside rounds within the control's own movement, or unread, a prompt the
// record holds no complete passes of (no harms): evidence of neither. A bound on the forced decode alone (throughput)
// also says whether both arms executed the same decode in every round (SameDecode): which arithmetic ran, never whether
// the bound holds, which its rounds alone decide, since the same arithmetic is not the same time. A throughput or
// first-output bound a loss limit judges (PairedServingRuleLossLimit) also reports the limit, the mean paired loss its
// rounds estimate, the spread of that loss within each order, and the one-sided bounds on the mean at the protocol's
// confidence: it is held where the upper bound lies below the limit, broken where the lower lies above it, and mixed
// otherwise, too little evidence to decide either way, which retains the incumbent.
type PairedServingBound struct {
	Tokens    int         `json:"tokens,omitzero"`
	Metric    metric.Name `json:"metric"`
	Control   float64     `json:"control"`
	Candidate float64     `json:"candidate"`
	Noise     float64     `json:"noise"`
	Harms     []float64   `json:"harms"`
	Broken    bool        `json:"broken"`
	Held      bool        `json:"held"`
	// SameDecode is both arms executing the same decode in every round (sameDecode), which explains the arithmetic a
	// throughput bound's rounds ran and judges nothing.
	SameDecode bool `json:"same_decode,omitzero"`
	// Limit is the most mean loss a loss limit accepts at the prompt, its fraction of the control's calibrated mean
	// throughput; Loss the mean loss the rounds estimate (pairedServingEstimate), Deviation its spread within each order,
	// and Lower and Upper its one-sided bounds at the protocol's confidence, all in the metric's unit.
	Limit     float64 `json:"limit,omitzero"`
	Loss      float64 `json:"loss,omitzero"`
	Deviation float64 `json:"deviation,omitzero"`
	Lower     float64 `json:"lower,omitzero"`
	Upper     float64 `json:"upper,omitzero"`
}

// usableContext names the longest context a load serves on an arm: no scorecard column, and a bound of the load.
const usableContext metric.Name = "usable-context"

// pairedServingMetrics are the bounds each prompt protects, each read from an arm's reading, whether more of it is
// better, and whether it reads the forced decode alone, whose arithmetic its bound reports (SameDecode).
var pairedServingMetrics = []struct {
	name   metric.Name
	read   func(PairedServingReading) float64
	higher bool
	decode bool
}{
	{metric.FirstOutput, func(reading PairedServingReading) float64 { return reading.FirstOutputMilliseconds }, false, false},
	{metric.Throughput, func(reading PairedServingReading) float64 { return reading.ThroughputTokensPerSecond }, true, true},
	{metric.PeakMemory, func(reading PairedServingReading) float64 { return float64(reading.PeakDeviceBytes) }, false, false},
}

// CheckPairedServing judges the newest record in reader of the protocol that a tree whose inference surface is surface
// measured (PairedServingAlias), for that tree on the machine named host. A tree no record measured is inconclusive.
func CheckPairedServing(ctx context.Context, reader artifact.Reader, protocol PairedServingProtocol, surface, host string) (PairedServingVerdict, error) {
	id, err := protocol.ID()
	if err != nil {
		return PairedServingVerdict{}, err
	}
	record, found, err := pairedServingCodec().Resolve(ctx, reader, PairedServingAlias(id, surface))
	if err != nil {
		return PairedServingVerdict{}, err
	}
	if !found {
		return PairedServingVerdict{Protocol: id, Outcome: PairedServingInconclusive,
			Reasons: []string{"no record measured the protocol on this tree: run its paired serving measurement first"}}, nil
	}
	return calibratedVerdict(ctx, reader, protocol, record, judgePairedServing(protocol, id, record, surface, host))
}

// calibratedVerdict is verdict, the judgement of record under protocol, made inconclusive where protocol's rule takes a
// calibration the store in reader does not bear out: its record absent, not the protocol's control-only calibration
// (pairedServingCalibration), reading other means or spreads than the protocol freezes, or measured on another card
// than record. A limit sized by readings the store does not hold sizes nothing.
func calibratedVerdict(ctx context.Context, reader artifact.Reader, protocol PairedServingProtocol, record PairedServingRecord, verdict PairedServingVerdict) (PairedServingVerdict, error) {
	recorded := protocol.Calibration.Record
	if protocol.Rule.Version != PairedServingRuleLossLimit || recorded == (artifact.ID{}) {
		return verdict, nil
	}
	calibration, found, err := pairedServingCodec().Read(ctx, reader, recorded)
	if err != nil {
		return PairedServingVerdict{}, err
	}
	var mismatched []string
	switch measured, err := pairedServingCalibration(protocol, calibration); {
	case !found:
		mismatched = append(mismatched, fmt.Sprintf("the store holds no calibration record %s, which sized the protocol", recorded))
	case err != nil:
		mismatched = append(mismatched, err.Error())
	case !reflect.DeepEqual(measured, protocol.Calibration):
		mismatched = append(mismatched, fmt.Sprintf("calibration record %s reads %+v, not the protocol's %+v", recorded, measured, protocol.Calibration))
	case calibration.Load.Device != record.Load.Device:
		mismatched = append(mismatched, fmt.Sprintf("the calibration ran on card %s and the candidate on %s, not one card", calibration.Load.Device, record.Load.Device))
	}
	if len(mismatched) > 0 {
		verdict.contentionOnly = false
		verdict.Outcome, verdict.Reasons = PairedServingInconclusive, slices.Concat(mismatched, verdict.Reasons)
	}
	return verdict, nil
}

// judgePairedServing decides what record says of its candidate under protocol, identified by id, for a tree whose
// inference surface is surface on the machine named host. Evidence of another protocol, checkpoint, control or its
// projections, candidate path, chunk, forced continuation, code or machine, whose arms executed one path or changed
// path between passes, whose passes did not run one after another on one load in the protocol's order (their
// sequence), or whose decode replayed no graph it captured, compares nothing: inconclusive. Otherwise a candidate
// that failed a pass or broke a bound of a fully measured prompt or of the load is measured harm: fail. Otherwise a
// prompt the record lacks or holds other than the protocol's warmups and rounds of, a control that failed, or a bound
// the rounds hold mixed evidence of, leaves the evidence short: inconclusive. Only complete evidence with every bound
// held passes. The verdict reports each protected metric at each of the protocol's prompts and the load's usable
// context, the unread among them.
//
// A bound is broken when the candidate read worse than the control in every measured round by more than the control
// moved between consecutive rounds of its own, its noise as the scorecard measures a cell's (record.go judged), and held
// when it read worse by no more than that in every round. The scorecard allows a reading eight times that noise, a
// multiple it fitted to readings taken in separate runs beside other work; the arms here alternate on one load, so what
// moves both between runs is in neither arm's difference, and a bound asks every round to agree, so one noisy round
// neither breaks a bound nor holds it: four rounds that lose 10 ms and one that ties, against a control that does not
// move, are no evidence the candidate keeps its first output, and no more evidence it loses it than the tie denies. A
// peak memory or context that repeats to the unit has no noise: the candidate breaks it by holding more memory, or
// serving less context, in every round, and holds it by holding no more, or serving no less, in every round. Arms that
// executed the same decode arithmetic are judged by their rounds as any others are: the same arithmetic is not the same
// time, and a verdict reports it beside the throughput bound only to say what ran (SameDecode). The rule is the
// protocol's, frozen with it before the measurements it judges (PairedServingRule): no more rounds than the protocol's,
// no margin past the control's own; only the replay of a record 1e3b98766's rule judged (ReplayPairedServing) holds a
// throughput bound by the same decode, as that rule did.
//
// A loss-limit rule (PairedServingRuleLossLimit) judges throughput, and first output where the protocol freezes limits
// for it (lossLimits, owner's gemma-first-output-rule), at each prompt by its own rounds against its own limit, a
// fraction of the control's calibrated mean there frozen before any candidate ran: the mean paired
// loss, each order's rounds weighed alike (pairedServingEstimate), and its one-sided bounds at the protocol's confidence
// (Student's t at the degrees the within-order spread leaves). The bound holds where the upper bound lies below the
// limit, and breaks where the lower lies above it: a fail. Otherwise the rounds are too few or too noisy to tell, the
// evidence is short, and the incumbent stays, however close the mean. Every prompt is judged apart, so a gain at one
// prompt hides no loss at another, and as every bound must hold, each prompt's chance of holding a loss past its limit
// bounds the whole verdict's, no correction across prompts needed; the rounds are the calibration's, no more, so no
// look at the candidate's readings stops them early. What ran on the device, the decode's arithmetic and its captured
// graphs, is reported and decides nothing past the order and reuse every rule requires. Peak device memory and usable
// context, which repeat to the unit, keep the exact every-round rule, and so does first output under a protocol
// calibrated before first output was judged by a limit. A protocol whose calibration is not yet recorded has no limit
// in its metric's unit, and compares nothing.
//
// A round either pass of which ran beside other work on the machine (PairedServingReading.Competing) is kept apart from
// every bound, which the prompt's clean rounds alone judge, each in its own order, and leaves the record fewer clean
// rounds than the protocol measures: short, never a pass, and no more rounds are taken in its place, while harm the
// clean rounds show still fails it.
func judgePairedServing(protocol PairedServingProtocol, id artifact.ID, record PairedServingRecord, surface, host string) PairedServingVerdict {
	verdict := PairedServingVerdict{Protocol: id, Record: record.ID}
	var mismatched, harmed, short, contention []string
	if record.Protocol != id {
		mismatched = append(mismatched, fmt.Sprintf("the record measured protocol %s", record.Protocol))
	}
	if record.Model != protocol.Model {
		mismatched = append(mismatched, fmt.Sprintf("the record loaded %s, not the protocol's checkpoint %s", record.Model, protocol.Model))
	}
	if record.Surface != surface {
		mismatched = append(mismatched, fmt.Sprintf("the record measured inference surface %s, not the checked tree's %s", record.Surface, surface))
	}
	if record.Environment.Host != host {
		mismatched = append(mismatched, fmt.Sprintf("the record ran on %s, not on this machine, %s", record.Environment.Host, host))
	}
	if record.Control.Path != protocol.Control.Name || record.Control.Commit != protocol.Control.Commit ||
		record.Control.Projections != protocol.Control.Projections {
		mismatched = append(mismatched, fmt.Sprintf("the control ran %q at %s on %s projections, not %q at %s on %s", record.Control.Path, record.Control.Commit, record.Control.Projections, protocol.Control.Name, protocol.Control.Commit, protocol.Control.Projections))
	}
	if record.Candidate.Path != protocol.Candidate.Name {
		mismatched = append(mismatched, fmt.Sprintf("the candidate ran %q, not %q", record.Candidate.Path, protocol.Candidate.Name))
	}
	if record.Forced != protocol.Forced.Digest || record.Chunk != protocol.Chunk {
		mismatched = append(mismatched, "the record decoded another forced continuation or read prompts in another chunk")
	}
	limited := protocol.Rule.Version == PairedServingRuleLossLimit
	calibrated := !limited || !slices.ContainsFunc(protocol.lossLimits(), func(limit lossLimit) bool {
		return len(limit.means) != len(protocol.Prompts) || len(limit.deviations) != len(protocol.Prompts)
	})
	if !calibrated {
		mismatched = append(mismatched, "the protocol's control-only calibration is not recorded, so its loss limits have no size: record it first (benchmark -measure-paired, then -record-paired)")
	}
	ordered, reused, controlPaths, candidatePaths := pairedServingPasses(protocol.Forced.Tokens, record.Prompts)
	if !ordered {
		mismatched = append(mismatched, "the record's passes did not run one after another on one load in the protocol's order, the control leading each prompt's even passes")
	}
	if !reused {
		mismatched = append(mismatched, "a pass's decode launched fewer captured graphs than its steps, or replayed none, which a served greedy decode's does")
	}
	if len(controlPaths) > 1 || len(candidatePaths) > 1 || len(controlPaths) == 1 && slices.Equal(controlPaths, candidatePaths) {
		mismatched = append(mismatched, fmt.Sprintf("the control executed %d paths and the candidate %d, which must be one each and differ", len(controlPaths), len(candidatePaths)))
	}
	if len(record.Prompts) > len(protocol.Prompts) {
		mismatched = append(mismatched, fmt.Sprintf("the record measured %d prompts, more than the protocol's %d", len(record.Prompts), len(protocol.Prompts)))
	}
	// unread reports each protected metric of a prompt the record holds no complete passes of, with no harms.
	unread := func(tokens int) {
		for _, protected := range pairedServingMetrics {
			verdict.Bounds = append(verdict.Bounds, PairedServingBound{Tokens: tokens, Metric: protected.name})
		}
	}
	for index, want := range protocol.Prompts {
		if index >= len(record.Prompts) || record.Prompts[index].Tokens != want.Tokens || record.Prompts[index].Digest != want.Digest {
			short = append(short, fmt.Sprintf("the record holds no passes of the protocol's %d-token prompt in its place", want.Tokens))
			unread(want.Tokens)
			continue
		}
		prompt := record.Prompts[index]
		complete := len(prompt.Warmups) == protocol.Warmups && len(prompt.Rounds) == protocol.Rounds
		if !complete {
			short = append(short, fmt.Sprintf("the %d-token prompt holds %d warmups and %d rounds, not the protocol's %d and %d", want.Tokens, len(prompt.Warmups), len(prompt.Rounds), protocol.Warmups, protocol.Rounds))
		}
		for pass, turn := range slices.Concat(prompt.Warmups, prompt.Rounds) {
			if turn.Candidate.Failure != "" {
				harmed = append(harmed, fmt.Sprintf("the candidate failed pass %d of the %d-token prompt: %s", pass, want.Tokens, turn.Candidate.Failure))
				complete = false
			}
			if turn.Control.Failure != "" {
				short = append(short, fmt.Sprintf("the control failed pass %d of the %d-token prompt: %s", pass, want.Tokens, turn.Control.Failure))
				complete = false
			}
		}
		contended, clean, work := contendedRounds(prompt.Rounds)
		if len(contended) > 0 {
			contention = append(contention, fmt.Sprintf("rounds %v of the %d-token prompt ran beside other work (%s): they are kept apart from every bound, and the %d clean rounds left are fewer than the protocol's %d", contended, want.Tokens, strings.Join(work, ", "), len(clean), protocol.Rounds))
		}
		if !complete || !calibrated || len(clean) == 0 {
			unread(want.Tokens)
			continue
		}
		turns := make([]PairedServingTurn, len(clean))
		for at, round := range clean {
			turns[at] = prompt.Rounds[round]
		}
		for _, protected := range pairedServingMetrics {
			controls, candidates := make([]float64, len(turns)), make([]float64, len(turns))
			for at, pass := range turns {
				controls[at], candidates[at] = protected.read(pass.Control), protected.read(pass.Candidate)
			}
			bound := pairedServingBound(want.Tokens, protected.name, controls, candidates, protected.higher)
			bound.SameDecode = protected.decode && sameDecode(turns)
			if bound.SameDecode && protocol.Rule.Version == pairedServingRuleDecodeDigest {
				bound.Broken, bound.Held = false, true
			}
			if at := slices.IndexFunc(protocol.lossLimits(), func(limit lossLimit) bool { return limit.metric == protected.name }); limited && at >= 0 {
				limit := protocol.lossLimits()[at]
				bound = lossLimitBound(bound, limit, protocol, index, clean)
				verdict.Bounds = append(verdict.Bounds, bound)
				switch {
				case bound.Broken:
					harmed = append(harmed, fmt.Sprintf("%s at %d tokens: the candidate loses %.9g %s on the mean of its rounds, each order alike, at least %.9g at %g confidence, past the protocol's limit of %.9g", bound.Metric, bound.Tokens, bound.Loss, limit.unit, bound.Lower, protocol.Confidence, bound.Limit))
				case !bound.Held:
					short = append(short, fmt.Sprintf("%s at %d tokens: the candidate's mean loss of %.9g %s is at most %.9g at %g confidence, not below the protocol's limit of %.9g, and at least %.9g, not past it: rounds that moved by %.9g within each order, against the calibration's %.9g, are too few to decide, and the incumbent stays", bound.Metric, bound.Tokens, bound.Loss, limit.unit, bound.Upper, protocol.Confidence, bound.Limit, bound.Lower, bound.Deviation, limit.deviations[index]))
				}
				continue
			}
			verdict.Bounds = append(verdict.Bounds, bound)
			switch {
			case bound.Broken:
				harmed = append(harmed, fmt.Sprintf("%s at %d tokens: the candidate read %.9g against the control's %.9g, worse in every round by %v, more than the control's own %.9g", bound.Metric, bound.Tokens, bound.Candidate, bound.Control, bound.Harms, bound.Noise))
			case !bound.Held:
				short = append(short, fmt.Sprintf("%s at %d tokens: the candidate read worse than the control by more than the control's own %.9g in some rounds and not in others (%v), evidence neither that it keeps the bound nor that it breaks it", bound.Metric, bound.Tokens, bound.Noise, bound.Harms))
			}
		}
	}
	usable := pairedServingBound(0, usableContext, []float64{float64(record.Control.ContextTokens)}, []float64{float64(record.Candidate.ContextTokens)}, true)
	verdict.Bounds = append(verdict.Bounds, usable)
	if usable.Broken {
		harmed = append(harmed, fmt.Sprintf("%s: the candidate serves %d tokens where the control serves %d", usableContext, record.Candidate.ContextTokens, record.Control.ContextTokens))
	}
	switch {
	case len(mismatched) > 0:
		verdict.Outcome, verdict.Reasons = PairedServingInconclusive, slices.Concat(mismatched, harmed, short, contention)
	case len(harmed) > 0:
		verdict.Outcome, verdict.Reasons = PairedServingFail, slices.Concat(harmed, short, contention)
	case len(short)+len(contention) > 0:
		verdict.Outcome, verdict.Reasons = PairedServingInconclusive, slices.Concat(short, contention)
		verdict.contentionOnly = len(short) == 0
	default:
		verdict.Outcome = PairedServingPass
	}
	return verdict
}

// PairedServingReplay is what a record said of its candidate and what it says now (ReplayPairedServing): the record, the
// protocol it measured, and two judgements of it, the historical one under the rule its protocol was judged by and the
// current one under the rule the protocol freezes now. Neither relabels the record or moves any alias.
type PairedServingReplay struct {
	Summaries  []PairedServingSummary `json:"summaries"`
	Record     artifact.ID            `json:"record"`
	Protocol   artifact.ID            `json:"protocol"`
	Historical PairedServingJudged    `json:"historical"`
	Current    PairedServingJudged    `json:"current"`
}

// PairedServingJudged is one judgement of a replayed record: the protocol whose rule judges it - the one the record
// measured, historically, and the frozen protocol, now - the rule's version, and the verdict it gives.
type PairedServingJudged struct {
	Protocol artifact.ID          `json:"protocol"`
	Rule     string               `json:"rule"`
	Verdict  PairedServingVerdict `json:"verdict"`
}

// ReplayPairedServing judges the record id in reader again, read-only, as evidence of the tree and machine it measured,
// under protocol, a frozen protocol with its decision rule (ParsePairedServingProtocol): historically, under the rule
// its protocol was judged by when it was measured, and now, under protocol's rule. A record of protocol itself was
// judged by its rule both times. A record of protocol as frozen before rules were (its rule absent, its ID that form's)
// was last judged by 1e3b98766's decode-digest rule, which holds a throughput bound by the same decode, so its
// historical verdict is that rule's; its current verdict is protocol's rule over the same terms. A record of any other
// protocol, or one the store does not hold, is refused.
func ReplayPairedServing(ctx context.Context, reader artifact.Reader, protocol PairedServingProtocol, id artifact.ID) (PairedServingReplay, error) {
	if err := measuredRule(protocol.Rule); err != nil {
		return PairedServingReplay{}, err
	}
	current, err := protocol.ID()
	if err != nil {
		return PairedServingReplay{}, err
	}
	frozen := protocol
	frozen.Rule = PairedServingRule{}
	unruled, err := frozen.ID()
	if err != nil {
		return PairedServingReplay{}, err
	}
	record, found, err := pairedServingCodec().Read(ctx, reader, id)
	if err != nil {
		return PairedServingReplay{}, err
	}
	if !found {
		return PairedServingReplay{}, fmt.Errorf("benchmark: the store holds no paired serving record %s", id)
	}
	historical := protocol
	switch record.Protocol {
	case current:
	case unruled:
		historical.Rule = pairedServingRules()[pairedServingRuleDecodeDigest]
	default:
		return PairedServingReplay{}, fmt.Errorf("benchmark: paired serving record %s measured protocol %s, neither %s nor its form frozen before rules (%s)", id, record.Protocol, current, unruled)
	}
	judge := func(judging artifact.ID, rules PairedServingProtocol) (PairedServingJudged, error) {
		verdict, err := calibratedVerdict(ctx, reader, rules, record, judgePairedServing(rules, record.Protocol, record, record.Surface, record.Environment.Host))
		return PairedServingJudged{Protocol: judging, Rule: rules.Rule.Version, Verdict: verdict}, err
	}
	then, err := judge(record.Protocol, historical)
	if err != nil {
		return PairedServingReplay{}, err
	}
	now, err := judge(current, protocol)
	return PairedServingReplay{Record: record.ID, Protocol: record.Protocol, Historical: then, Current: now, Summaries: record.Summaries()}, err
}

// lossLimitBound judges bound, a bound of limit's metric at the prompt at index of a calibrated loss-limit protocol
// whose harms are those of rounds, by that prompt's limit (judgePairedServing, tensorstats.BoundLoss): held where the
// one-sided upper bound on the mean paired loss lies below it, broken where the lower lies above it. Rounds with no
// estimate are neither.
func lossLimitBound(bound PairedServingBound, limit lossLimit, protocol PairedServingProtocol, index int, rounds []int) PairedServingBound {
	bound.Limit = limit.fractions[index] * limit.means[index]
	bound.Broken, bound.Held = false, false
	estimate, ok := pairedServingEstimate(bound.Harms, protocol.Warmups, rounds)
	if !ok {
		return bound
	}
	judged := tensorstats.BoundLoss(estimate, bound.Limit, protocol.Confidence)
	bound.Loss, bound.Deviation, bound.Lower, bound.Upper = estimate.Loss, estimate.Deviation, judged.Lower, judged.Upper
	bound.Held, bound.Broken = judged.Held, judged.Broken
	return bound
}

// pairedServingPasses reads the passes of prompts in a load's order: whether they ran one after another from its first
// reading, each prompt's warmups then its rounds, the control first in even passes (ordered); whether each decode
// launched a captured graph each of the forced steps and replayed its captures after the first steps, as a served
// greedy decode does (reused); and the paths each arm executed, each once.
func pairedServingPasses(forced int, prompts []PairedServingPrompt) (ordered, reused bool, controlPaths, candidatePaths []string) {
	sequence := 1
	ordered, reused = true, true
	for _, prompt := range prompts {
		for pass, turn := range slices.Concat(prompt.Warmups, prompt.Rounds) {
			controlPaths, candidatePaths = executedPaths(controlPaths, turn.Control), executedPaths(candidatePaths, turn.Candidate)
			first, second := turn.Control, turn.Candidate
			if pass%2 == 1 {
				first, second = second, first
			}
			ordered = ordered && first.Sequence == sequence && second.Sequence == sequence+1
			sequence += 2
			for _, reading := range []PairedServingReading{turn.Control, turn.Candidate} {
				reused = reused && (reading.Failure != "" || reading.GraphLaunches >= uint64(forced) &&
					(forced <= 1 || reading.GraphLaunches > reading.GraphInstantiations))
			}
		}
	}
	return ordered, reused, controlPaths, candidatePaths
}

// sameDecode reports whether both arms executed the same decode in every round: one decode arithmetic, read
// (PairedServingReading.DecodeExecuted), and as many captured graphs launched and instantiated.
func sameDecode(rounds []PairedServingTurn) bool {
	for _, turn := range rounds {
		control, candidate := turn.Control, turn.Candidate
		if control.DecodeExecuted == "" || control.DecodeExecuted != candidate.DecodeExecuted ||
			control.GraphLaunches != candidate.GraphLaunches || control.GraphInstantiations != candidate.GraphInstantiations {
			return false
		}
	}
	return len(rounds) > 0
}

// executedPaths adds the path a reading executed to paths, once; a failure executed none it names.
func executedPaths(paths []string, reading PairedServingReading) []string {
	if reading.Executed == "" || slices.Contains(paths, reading.Executed) {
		return paths
	}
	return append(paths, reading.Executed)
}

// pairedServingBound judges one protected metric from each arm's readings in round order, at least one round
// (PairedServingBound): broken where every round's harm is past the control's noise, held where none is.
func pairedServingBound(tokens int, name metric.Name, controls, candidates []float64, higher bool) PairedServingBound {
	bound := PairedServingBound{Tokens: tokens, Metric: name, Control: tensorstats.Median(controls),
		Candidate: tensorstats.Median(candidates), Noise: tensorstats.ConsecutiveSpread(controls),
		Harms: make([]float64, len(controls)), Broken: true, Held: true}
	for round := range controls {
		bound.Harms[round] = candidates[round] - controls[round]
		if higher {
			bound.Harms[round] = -bound.Harms[round]
		}
		past := bound.Harms[round] > bound.Noise
		bound.Broken, bound.Held = bound.Broken && past, bound.Held && !past
	}
	return bound
}
