package benchmarkrecord

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/devicelibraries"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
)

// lossLimitCard is the card the loss-limit tests' records ran on.
const lossLimitCard = "GPU-the-measured-card"

// lossLimitCase is the measured-rounds/2 protocol of three prompts both loss-limit tests judge, written as its JSON
// holds it, and the records they judge under it.
type lossLimitCase struct {
	t                  *testing.T
	model, recipe      artifact.ID
	surface, commit    string
	machine            runrecord.Machine
	tokens             []int
	control, candidate PairedServingArm
}

func newLossLimitCase(t *testing.T) lossLimitCase {
	c := lossLimitCase{t: t, commit: "aa109b1a88c2df5a0e60ac942e30d7ba5d882a92", tokens: []int{312, 4096, 8504},
		model:   testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, []byte("a native BF16 checkpoint")))(t),
		recipe:  testcheck.Must(artifact.IdentifyBytes(artifact.KindRecipe, []byte("the served recipe")))(t),
		machine: testcheck.Must(runrecord.ThisMachine())(t)}
	c.surface = c.digest("the candidate's inference surface")
	c.control = PairedServingArm{Path: "control", Commit: c.commit, Projections: "native", ContextTokens: 262144}
	c.candidate = PairedServingArm{Path: "candidate", Commit: c.commit, Projections: "native-products-fresh-cells-cache", ContextTokens: 262144}
	return c
}

func (c lossLimitCase) digest(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:])
}

// design is the protocol before its calibration is recorded: a throughput limit of 0.02 and a first-output limit of
// 0.01 of the control's mean at each prompt, at 0.95 confidence and 0.8 power, before a calibration of 16 rounds.
func (c lossLimitCase) design() map[string]any {
	prompts := make([]any, len(c.tokens))
	for index, count := range c.tokens {
		prompts[index] = map[string]any{"tokens": count, "digest": c.digest(fmt.Sprint("prompt ", count))}
	}
	sources := map[string]any{}
	for _, name := range []string{"model", "control", "candidate", "prompts", "forced", "chunk_tokens", "warmups", "rule", "losses", "first_output_losses", "confidence", "power", "calibration"} {
		sources[name] = "the test's " + name
	}
	return map[string]any{
		"model": c.model, "control": map[string]any{"name": "control", "commit": c.commit, "projections": "native"},
		"candidate": map[string]any{"name": "candidate"}, "prompts": prompts,
		"forced": map[string]any{"tokens": 7, "digest": c.digest("forced")}, "chunk_tokens": 8192, "warmups": 1,
		"rule": map[string]any{"version": "measured-rounds/2", "metrics": []string{"first-output", "throughput", "peak-device-memory", "usable-context"},
			"margin": "throughput-loss-limit", "stop": "calibrated-rounds"},
		"losses": []float64{0.02, 0.02, 0.02}, "first_output_losses": []float64{0.01, 0.01, 0.01}, "confidence": 0.95, "power": 0.8,
		"calibration": map[string]any{"rounds": 16}, "sources": sources,
	}
}

// calibrated is fields with its calibration recorded as record, a mean throughput of 40 with the spread throughput at
// every prompt, a mean first output of 80 ms with the spread firstOutput, and rounds rounds.
func (c lossLimitCase) calibrated(fields map[string]any, record artifact.ID, throughput, firstOutput float64, rounds int) map[string]any {
	fields["calibration"] = map[string]any{"rounds": 16, "record": record, "means": []float64{40, 40, 40}, "deviations": []float64{throughput, throughput, throughput},
		"first_output_means": []float64{80, 80, 80}, "first_output_deviations": []float64{firstOutput, firstOutput, firstOutput}}
	fields["rounds"] = rounds
	fields["sources"].(map[string]any)["rounds"] = "the calibration's"
	return fields
}

func (c lossLimitCase) parse(t *testing.T, fields map[string]any) (PairedServingProtocol, error) {
	t.Helper()
	return ParsePairedServingProtocol(testcheck.Must(json.Marshal(fields))(t))
}

func (c lossLimitCase) identity(t *testing.T, fields map[string]any) artifact.ID {
	t.Helper()
	var protocol PairedServingProtocol
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(fields))(t), &protocol))
	return testcheck.Must(protocol.ID())(t)
}

// record is a record of protocol on device, its second arm second, one warmup and rounds rounds a prompt in the
// protocol's order, the control first in even passes; throughput and firstOutput answer the control's and the second
// arm's reading in each round of each prompt, 40 tokens a second and 80 ms where either is nil, every other reading
// alike.
func (c lossLimitCase) record(protocol artifact.ID, device string, second PairedServingArm, rounds int, throughput, firstOutput func(prompt, round int) (float64, float64)) PairedServingRecord {
	t := c.t
	environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{
		Host: c.machine.Host, OS: c.machine.OS, Arch: c.machine.Arch, Device: device, Backend: "cuda", Driver: "process",
		Libraries: devicelibraries.Libraries{Driver: "a driver", CUDA: 13040, Numeric: []devicelibraries.NumericEnvironment{devicelibraries.Numeric(130800, 8, 9, 142)}},
	}))(t)
	record := PairedServingRecord{Version: artifact.InitialDocumentVersion, Protocol: protocol, Model: c.model, Environment: environment,
		Load: PairedServingLoad{Device: device, Recipe: c.recipe, Residency: "device-native"}, Surface: c.surface, Forced: c.digest("forced"), Chunk: 8192,
		Control: c.control, Candidate: second}
	sequence := 0
	for index, count := range c.tokens {
		prompt := PairedServingPrompt{Tokens: count, Digest: c.digest(fmt.Sprint("prompt ", count))}
		for pass := range 1 + rounds {
			first, other, firstOutputs, otherOutputs := 40.0, 40.0, 80.0, 80.0
			if pass > 0 && throughput != nil {
				first, other = throughput(index, pass-1)
			}
			if pass > 0 && firstOutput != nil {
				firstOutputs, otherOutputs = firstOutput(index, pass-1)
			}
			read := func(throughput, firstOutput float64, executed string) PairedServingReading {
				return PairedServingReading{FirstOutputMilliseconds: firstOutput, ThroughputTokensPerSecond: throughput, PeakDeviceBytes: 1 << 34,
					Executed: c.digest(executed), GraphLaunches: 7, GraphInstantiations: 2}
			}
			turn := PairedServingTurn{Control: read(first, firstOutputs, c.control.Projections), Candidate: read(other, otherOutputs, second.Projections)}
			order := []*PairedServingReading{&turn.Control, &turn.Candidate}
			if pass%2 == 1 {
				order[0], order[1] = order[1], order[0]
			}
			for _, reading := range order {
				sequence++
				reading.Sequence = sequence
			}
			if pass == 0 {
				prompt.Warmups = append(prompt.Warmups, turn)
			} else {
				prompt.Rounds = append(prompt.Rounds, turn)
			}
		}
		record.Prompts = append(record.Prompts, prompt)
	}
	return record
}

// contend is record with each round run marks among the prompt's rounds beside a test, written into the readings' JSON
// as the producer writes it (competing).
func (c lossLimitCase) contend(record PairedServingRecord, marks func(prompt, round int) bool) PairedServingRecord {
	t := c.t
	record.Prompts = slices.Clone(record.Prompts)
	for index := range record.Prompts {
		record.Prompts[index].Rounds = slices.Clone(record.Prompts[index].Rounds)
		for round := range record.Prompts[index].Rounds {
			if !marks(index, round) {
				continue
			}
			turn := &record.Prompts[index].Rounds[round]
			for _, reading := range []*PairedServingReading{&turn.Control, &turn.Candidate} {
				var fields map[string]any
				testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(*reading))(t), &fields))
				fields["competing"] = []string{"evaluate.test"}
				testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(fields))(t), reading))
			}
		}
	}
	return record
}

// TestPairedThroughputUsesAFixedLossLimitAtEveryPrompt judges records of three prompts under a measured-rounds/2
// protocol, written as its JSON holds it: a loss limit of 0.02 of the control's mean throughput at each prompt, frozen
// with a one-sided confidence of 0.95 and a power of 0.8 before a control-only calibration of 16 rounds, which read a
// mean of 40 tokens a second and a paired spread of 1 within each order at every prompt. Those size the protocol at 12
// rounds: Student's quantiles at 0.95 and 0.8 sum to 2.6915 at the 10 degrees 12 rounds leave (1.8125 + 0.8791) and
// 2.7484 at the 8 that 10 leave (1.8595 + 0.8889), so 12 rounds reach 2.6915/√12 = 0.777 of a spread, within the limit
// of 0.8 tokens a second, and 10 reach 0.869, past it. A protocol frozen with 10 or 14 rounds is refused, as is one
// without a source for its limits, with a confidence or power of one half or one, with limits at fewer prompts than it
// has, with an unbalanced calibration, or with rounds and no recorded calibration; and its limits, confidence, power
// and calibration rounds are each its identity.
//
// Equal arms, whose paired losses alternate about none within 0.4, hold throughput at every prompt and pass. A loss of
// 2 tokens a second in every round, past the limit beyond the rounds' spread, fails. Ten times that spread about none,
// or about a gain of 0.3, is too little evidence to tell either way: inconclusive, the incumbent kept. A record stopped
// early at 10 rounds, or measured on to 14, though its rounds hold, is inconclusive. An arm that runs second reading 3
// tokens a second faster than when it runs first, nearly four times the limit, moves each order's mean oppositely and
// leaves equal arms passing, and a loss of 2 under it failing; arms run in the other order than the protocol's are
// inconclusive. A round run beside a test is kept apart from every bound: the order effect still cancels over the
// eleven clean rounds, each read in its own order, and throughput holds, but the record is inconclusive, its clean
// rounds fewer than the protocol's twelve. A loss of 2 at 8504 tokens behind gains of 3 at 312 and 4096, whose average is a gain, fails at 8504
// alone, and a first output lost at one prompt fails though throughput holds at every prompt. What ran on the device
// decides nothing: the same decode in both arms leaves a loss failing, and other decodes and more graph instantiations
// leave equal arms passing. A protocol whose calibration is not yet recorded compares nothing.
//
// Through a store, as benchmark -check-paired reads it, the calibration must be the one recorded: the candidate passes
// beside the control-only calibration that measured the protocol as frozen before it, and is inconclusive where the
// limit was raised after that calibration (a protocol it did not measure), where the protocol's spread is not the
// calibration's, where the store holds no calibration record, or where the calibration ran on another card.
func TestPairedThroughputUsesAFixedLossLimitAtEveryPrompt(t *testing.T) {
	c := newLossLimitCase(t)
	digest, model, surface, machine, tokens := c.digest, c.model, c.surface, c.machine, c.tokens
	const card = lossLimitCard
	design, parse, identity := c.design, c.parse, c.identity
	// calibrated is fields with its calibration recorded as record, a mean throughput of 40 and the throughput spread
	// deviation at every prompt, the constant first output's spread none, and rounds rounds.
	calibrated := func(fields map[string]any, record artifact.ID, deviation float64, rounds int) map[string]any {
		return c.calibrated(fields, record, deviation, 0, rounds)
	}
	control, candidate := c.control, c.candidate
	// measured is a record of protocol on device (lossLimitCase.record) whose first output is 80 ms in every pass and
	// whose throughput in each round at answers.
	measured := func(protocol artifact.ID, device string, second PairedServingArm, rounds int, at func(prompt, round int) (float64, float64)) PairedServingRecord {
		return c.record(protocol, device, second, rounds, at, nil)
	}
	// noise is a round's paired loss about none: within each order, the even rounds and the odd, 0.4, -0.4, 0.1, -0.1,
	// 0.3 and -0.3, and -0.2, 0.2, -0.1, 0.1, -0.3 and 0.3, whose means are none and whose spread is 0.28.
	noise := []float64{0.4, -0.2, -0.4, 0.2, 0.1, -0.1, -0.1, 0.1, 0.3, -0.3, -0.3, 0.3}
	// losing is the candidate losing loss of the control's 40 tokens a second in each round of each prompt.
	losing := func(loss func(prompt, round int) float64) func(int, int) (float64, float64) {
		return func(prompt, round int) (float64, float64) { return 40, 40 - loss(prompt, round) }
	}
	equal := losing(func(_, round int) float64 { return noise[round%len(noise)] })
	// secondFaster is losing with the arm that runs second reading effect faster: the candidate in rounds the control
	// leads, the odd rounds after the one warmup, and the control in the others.
	secondFaster := func(effect float64, loss func(prompt, round int) float64) func(int, int) (float64, float64) {
		return func(prompt, round int) (float64, float64) {
			first, other := losing(loss)(prompt, round)
			if (1+round)%2 == 0 {
				return first, other + effect
			}
			return first + effect, other
		}
	}
	// spread is the calibration's paired difference between the pass that led and the one that followed in each round,
	// within each order 1.5, -1.5, 1, -1, 0.5, -0.5, 0 and 0: their mean is none and their squares sum to 7, so the
	// spread pooled over the 14 degrees 16 rounds leave is exactly 1, and the 32 readings, 40 and half of it either
	// way, average exactly 40.
	spread := []float64{1.5, -1.5, 1, -1, 0.5, -0.5, 0, 0}
	controlOnly := func(_, round int) (float64, float64) {
		difference := spread[round/2]
		return 40 + difference/2, 40 - difference/2
	}

	evidence := testcheck.Must(artifact.IdentifyBytes(artifact.KindEvidence, []byte("a control-only calibration")))(t)
	frozen, err := parse(t, calibrated(design(), evidence, 1, 12))
	if err != nil {
		t.Fatalf("the calibrated measured-rounds/2 protocol = %v, want it read at 12 rounds", err)
	}
	id := testcheck.Must(frozen.ID())(t)
	for _, rounds := range []int{10, 14} {
		if _, err := parse(t, calibrated(design(), evidence, 1, rounds)); err == nil || !strings.Contains(err.Error(), "not the 12 its calibration sizes") {
			t.Errorf("the protocol frozen at %d rounds = %v, want a refusal naming the 12 its calibration sizes", rounds, err)
		}
	}
	for name, change := range map[string]func(fields map[string]any){
		"no source for its limits":  func(fields map[string]any) { delete(fields["sources"].(map[string]any), "losses") },
		"a confidence of one half":  func(fields map[string]any) { fields["confidence"] = 0.5 },
		"a power of one":            func(fields map[string]any) { fields["power"] = 1 },
		"limits at two prompts":     func(fields map[string]any) { fields["losses"] = []float64{0.02, 0.02} },
		"an unbalanced calibration": func(fields map[string]any) { fields["calibration"] = map[string]any{"rounds": 15} },
		"rounds and no calibration": func(fields map[string]any) {
			fields["rounds"] = 12
			fields["sources"].(map[string]any)["rounds"] = "a guess"
		},
		"a whole throughput's limit": func(fields map[string]any) { fields["losses"] = []float64{0.02, 1, 0.02} },
	} {
		fields := design()
		change(fields)
		if _, err := parse(t, fields); err == nil {
			t.Errorf("the protocol with %s was read, want a refusal", name)
		}
	}
	uncalibrated, err := parse(t, design())
	if err != nil {
		t.Fatalf("the protocol before its calibration = %v, want it read", err)
	}
	for name, change := range map[string]func(fields map[string]any){
		"limit":              func(fields map[string]any) { fields["losses"] = []float64{0.02, 0.03, 0.02} },
		"confidence":         func(fields map[string]any) { fields["confidence"] = 0.975 },
		"power":              func(fields map[string]any) { fields["power"] = 0.9 },
		"calibration rounds": func(fields map[string]any) { fields["calibration"] = map[string]any{"rounds": 20} },
	} {
		fields := design()
		change(fields)
		if identity(t, fields) == testcheck.Must(uncalibrated.ID())(t) {
			t.Errorf("the protocol with another %s is the protocol's own identity", name)
		}
	}

	// bound is the throughput bound at tokens in verdict, as its JSON reads.
	bound := func(t *testing.T, verdict PairedServingVerdict, tokens int) map[string]any {
		t.Helper()
		at := slices.IndexFunc(verdict.Bounds, func(bound PairedServingBound) bool {
			return bound.Metric == metric.Throughput && bound.Tokens == tokens
		})
		if at < 0 {
			t.Fatalf("the verdict judged no throughput at %d tokens: %+v", tokens, verdict.Bounds)
		}
		var fields map[string]any
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(verdict.Bounds[at]))(t), &fields))
		return fields
	}
	number := func(fields map[string]any, name string) float64 {
		value, _ := fields[name].(float64)
		return value
	}
	changed := func(record PairedServingRecord, change func(prompt, round int, turn *PairedServingTurn)) PairedServingRecord {
		record.Prompts = slices.Clone(record.Prompts)
		for index := range record.Prompts {
			record.Prompts[index].Rounds = slices.Clone(record.Prompts[index].Rounds)
			for round := range record.Prompts[index].Rounds {
				change(index, round, &record.Prompts[index].Rounds[round])
			}
		}
		return record
	}
	swapped := changed(measured(id, card, candidate, 12, equal), func(_, _ int, turn *PairedServingTurn) {
		turn.Control.Sequence, turn.Candidate.Sequence = turn.Candidate.Sequence, turn.Control.Sequence
	})
	hidden := losing(func(prompt, round int) float64 { return []float64{-3, -3, 2}[prompt] + noise[round] })
	// contended is the record with round 4 of each prompt run beside a test.
	contended := c.contend(measured(id, card, candidate, 12, secondFaster(3, func(_, round int) float64 { return noise[round] })), func(_, round int) bool { return round == 4 })
	for name, test := range map[string]struct {
		record PairedServingRecord
		want   PairedServingOutcome
		reason string
		held   []bool
	}{
		"equal arms":            {measured(id, card, candidate, 12, equal), PairedServingPass, "", []bool{true, true, true}},
		"a loss of 2":           {measured(id, card, candidate, 12, losing(func(_, round int) float64 { return 2 + noise[round] })), PairedServingFail, "throughput at 312 tokens: the candidate loses", []bool{false, false, false}},
		"ten times the spread":  {measured(id, card, candidate, 12, losing(func(_, round int) float64 { return 10 * noise[round] })), PairedServingInconclusive, "the incumbent stays", []bool{false, false, false}},
		"a noisy gain":          {measured(id, card, candidate, 12, losing(func(_, round int) float64 { return -0.3 + 10*noise[round] })), PairedServingInconclusive, "the incumbent stays", []bool{false, false, false}},
		"stopped early":         {measured(id, card, candidate, 10, equal), PairedServingInconclusive, "10 rounds, not the protocol's 1 and 12", nil},
		"measured on":           {measured(id, card, candidate, 14, equal), PairedServingInconclusive, "14 rounds, not the protocol's 1 and 12", nil},
		"the second run faster": {measured(id, card, candidate, 12, secondFaster(3, func(_, round int) float64 { return noise[round] })), PairedServingPass, "", []bool{true, true, true}},
		"a loss of 2 run second": {measured(id, card, candidate, 12, secondFaster(3, func(_, round int) float64 { return 2 + noise[round] })),
			PairedServingFail, "throughput at 8504 tokens: the candidate loses", []bool{false, false, false}},
		"the other order":         {swapped, PairedServingInconclusive, "in the protocol's order", nil},
		"a loss behind two gains": {measured(id, card, candidate, 12, hidden), PairedServingFail, "throughput at 8504 tokens: the candidate loses", []bool{true, true, false}},
		"a first output lost": {changed(measured(id, card, candidate, 12, equal), func(prompt, _ int, turn *PairedServingTurn) {
			if prompt == 1 {
				turn.Candidate.FirstOutputMilliseconds += 10
			}
		}), PairedServingFail, "first-output at 4096 tokens", []bool{true, true, true}},
		"the same decode losing 2": {changed(measured(id, card, candidate, 12, losing(func(_, round int) float64 { return 2 + noise[round] })), func(_, _ int, turn *PairedServingTurn) {
			turn.Control.DecodeExecuted, turn.Candidate.DecodeExecuted = digest("decode"), digest("decode")
		}), PairedServingFail, "throughput at 4096 tokens: the candidate loses", []bool{false, false, false}},
		"a contended round": {contended, PairedServingInconclusive, "the 11 clean rounds left are fewer than the protocol's 12", []bool{true, true, true}},
		"other decodes and graphs": {changed(measured(id, card, candidate, 12, equal), func(_, _ int, turn *PairedServingTurn) {
			turn.Control.DecodeExecuted, turn.Candidate.DecodeExecuted = digest("decode"), digest("another decode")
			turn.Candidate.GraphInstantiations++
		}), PairedServingPass, "", []bool{true, true, true}},
	} {
		t.Run(name, func(t *testing.T) {
			verdict := judgePairedServing(frozen, id, test.record, surface, machine.Host)
			reasons := strings.Join(verdict.Reasons, "; ")
			if verdict.Outcome != test.want || test.reason != "" && !strings.Contains(reasons, test.reason) || test.want == PairedServingPass && reasons != "" {
				t.Fatalf("verdict = %s (%q), want %s naming %q", verdict.Outcome, verdict.Reasons, test.want, test.reason)
			}
			for index, held := range test.held {
				fields := bound(t, verdict, tokens[index])
				upper, lower, limit := number(fields, "upper"), number(fields, "lower"), number(fields, "limit")
				broken := fields["broken"] == true
				if fields["held"] != held || held != (upper < limit) || broken != (lower > limit) || limit != 0.02*40 {
					t.Errorf("throughput at %d tokens = %v, want held %t by its upper bound against a limit of 0.8", tokens[index], fields, held)
				}
			}
		})
	}
	if fields := bound(t, judgePairedServing(frozen, id, measured(id, card, candidate, 12, hidden), surface, machine.Host), 8504); number(fields, "loss") <= 0 {
		t.Errorf("the 8504-token throughput behind two gains = %v, want its own loss, not their average gain", fields)
	}
	unsized := testcheck.Must(uncalibrated.ID())(t)
	if verdict := judgePairedServing(uncalibrated, unsized, measured(unsized, card, candidate, 12, equal), surface, machine.Host); verdict.Outcome != PairedServingInconclusive ||
		!strings.Contains(strings.Join(verdict.Reasons, "; "), "calibration is not recorded") {
		t.Errorf("the record of a protocol whose calibration is not recorded = %s (%q), want inconclusive", verdict.Outcome, verdict.Reasons)
	}

	t.Run("through the store", func(t *testing.T) {
		_, store := overgodbtest.DataRoot(t)
		testcheck.Must(artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "checkpoint", Artifacts: []artifact.Descriptor{{ID: model}}}))(t)
		publish := func(t *testing.T, protocol PairedServingProtocol, record PairedServingRecord) PairedServingRecord {
			t.Helper()
			record.Protocol = testcheck.Must(protocol.ID())(t)
			return testcheck.Must(PublishPairedServing(t.Context(), store, protocol, testcheck.Must(json.Marshal(record))(t), surface))(t)
		}
		calibration := publish(t, uncalibrated, measured(artifact.ID{}, card, control, 16, controlOnly))
		elsewhere := publish(t, uncalibrated, measured(artifact.ID{}, "GPU-another-card", control, 16, controlOnly))
		raised := design()
		raised["losses"] = []float64{0.02, 0.03, 0.02}
		for name, test := range map[string]struct {
			protocol map[string]any
			rounds   int
			want     PairedServingOutcome
			reason   string
		}{
			"its calibration":        {calibrated(design(), calibration.ID, 1, 12), 12, PairedServingPass, ""},
			"a limit raised after":   {calibrated(raised, calibration.ID, 1, 12), 12, PairedServingInconclusive, "is not the protocol's control-only calibration"},
			"a spread typed by hand": {calibrated(design(), calibration.ID, 0.95, 12), 12, PairedServingInconclusive, ", not the protocol's {Rounds:16"},
			"no calibration":         {calibrated(design(), evidence, 1, 12), 12, PairedServingInconclusive, "holds no calibration record"},
			"another card":           {calibrated(design(), elsewhere.ID, 1, 12), 12, PairedServingInconclusive, "not one card"},
		} {
			t.Run(name, func(t *testing.T) {
				protocol, err := parse(t, test.protocol)
				if err != nil {
					t.Fatalf("the protocol = %v, want it read", err)
				}
				publish(t, protocol, measured(artifact.ID{}, card, candidate, test.rounds, equal))
				verdict := testcheck.Must(CheckPairedServing(t.Context(), store, protocol, surface, machine.Host))(t)
				if reasons := strings.Join(verdict.Reasons, "; "); verdict.Outcome != test.want || !strings.Contains(reasons, test.reason) || test.want == PairedServingPass && reasons != "" {
					t.Fatalf("verdict = %s (%q), want %s naming %q", verdict.Outcome, verdict.Reasons, test.want, test.reason)
				}
			})
		}
	})
}

// TestFirstOutputUsesAFixedLossLimitAtEveryPrompt judges first output under measured-rounds/2 as the owner's
// gemma-first-output-rule (d9db5c033) has it: by the one-sided upper bound on the mean paired first-output loss below a
// limit frozen at 0.01 of the control's mean first output at each prompt, at the protocol's confidence, as throughput
// is judged; peak memory and usable context keep the exact every-round rule.
//
// A calibration whose first output moved by 1 ms within each order, beside a throughput spread of 0.5 tokens a second,
// sizes the protocol at 12 rounds, the larger need: Student's quantiles at 0.95 and 0.8 sum to 2.6915 at the 10 degrees
// 12 rounds leave and 2.7484 at the 8 that 10 leave, so 12 rounds reach 0.777 ms of the 0.8 ms limit and 10 reach
// 0.869, while throughput's limit of 0.8 tokens a second needs 6. A first-output spread of 1.2 ms needs 16 rounds
// (2.6294/√16 of it is 0.789, and 2.6549/√14 of it 0.851), and a protocol that measures 12 under it is refused. A
// protocol whose calibration is not yet recorded is refused without first-output limits, and the limits, with their
// source, are its identity.
//
// Equal arms, whose paired first outputs alternate about none within 0.4 ms, pass. A candidate 3 ms faster in every
// round but one, where it is 1.5 ms slower, more than the control's own consecutive movement of 1 ms, passes: its upper
// bound lies far below the limit, where the every-round rule, which a protocol calibrated before first output was judged
// by a limit keeps, finds the rounds mixed and leaves the same readings inconclusive. A candidate 5 ms slower in every
// round fails at every prompt. Round 4 run beside a test is kept apart: the eleven clean rounds hold first output, and
// the record is inconclusive.
func TestFirstOutputUsesAFixedLossLimitAtEveryPrompt(t *testing.T) {
	c := newLossLimitCase(t)
	evidence := testcheck.Must(artifact.IdentifyBytes(artifact.KindEvidence, []byte("a control-only calibration")))(t)
	fields := c.calibrated(c.design(), evidence, 0.5, 1, 12)
	frozen, err := c.parse(t, fields)
	if err != nil {
		t.Fatalf("the protocol calibrated at a first-output spread of 1 ms = %v, want it read at 12 rounds", err)
	}
	// limit is the first-output limit the protocol freezes at a prompt, its fraction of the calibration's mean.
	limit := fields["first_output_losses"].([]float64)[0] * fields["calibration"].(map[string]any)["first_output_means"].([]float64)[0]
	id := testcheck.Must(frozen.ID())(t)
	if _, err := c.parse(t, c.calibrated(c.design(), evidence, 0.5, 1.2, 12)); err == nil || !strings.Contains(err.Error(), "not the 16 its calibration sizes") {
		t.Errorf("the protocol at 12 rounds under a first-output spread of 1.2 ms = %v, want a refusal naming the 16 first output needs", err)
	}
	if _, err := c.parse(t, c.calibrated(c.design(), evidence, 0.5, 1.2, 16)); err != nil {
		t.Errorf("the protocol at 16 rounds under a first-output spread of 1.2 ms = %v, want it read", err)
	}
	unlimited := c.design()
	delete(unlimited, "first_output_losses")
	delete(unlimited["sources"].(map[string]any), "first_output_losses")
	if _, err := c.parse(t, unlimited); err == nil || !strings.Contains(err.Error(), "first-output loss limit") {
		t.Errorf("a protocol before its calibration without first-output limits = %v, want a refusal naming them", err)
	}
	unsourced := c.design()
	delete(unsourced["sources"].(map[string]any), "first_output_losses")
	if _, err := c.parse(t, unsourced); err == nil {
		t.Error("a protocol whose first-output limits have no source was read")
	}
	moved := c.design()
	moved["first_output_losses"] = []float64{0.01, 0.02, 0.01}
	if c.identity(t, moved) == c.identity(t, c.design()) {
		t.Error("the protocol with another first-output limit is the protocol's own identity")
	}
	// before is the same protocol calibrated before first output was judged by a limit: no first-output limits or
	// calibrated first output, its 12 rounds sized by a throughput spread of 1.
	before := c.calibrated(unlimited, evidence, 1, 0, 12)
	delete(before["calibration"].(map[string]any), "first_output_means")
	delete(before["calibration"].(map[string]any), "first_output_deviations")
	earlier, err := c.parse(t, before)
	if err != nil {
		t.Fatalf("the protocol calibrated before first output was judged by a limit = %v, want it read", err)
	}
	earlierID := testcheck.Must(earlier.ID())(t)

	// noise is a round's paired first-output difference about none, in ms, as the throughput test's.
	noise := []float64{0.4, -0.2, -0.4, 0.2, 0.1, -0.1, -0.1, 0.1, 0.3, -0.3, -0.3, 0.3}
	// control is the control's own first output in each round, 80 ms and 81 ms by turns: it moves 1 ms between
	// consecutive rounds.
	control := func(round int) float64 { return 80 + float64(round%2) }
	// slower is the candidate reading loss ms slower than the control in each round of each prompt.
	slower := func(loss func(round int) float64) func(int, int) (float64, float64) {
		return func(_, round int) (float64, float64) { return control(round), control(round) + loss(round) }
	}
	faster := slower(func(round int) float64 {
		if round == 5 {
			return 1.5
		}
		return -3 + noise[round]
	})
	// bound is the first-output bound at tokens in verdict.
	bound := func(t *testing.T, verdict PairedServingVerdict, tokens int) PairedServingBound {
		t.Helper()
		at := slices.IndexFunc(verdict.Bounds, func(bound PairedServingBound) bool {
			return bound.Metric == metric.FirstOutput && bound.Tokens == tokens
		})
		if at < 0 {
			t.Fatalf("the verdict judged no first output at %d tokens: %+v", tokens, verdict.Bounds)
		}
		return verdict.Bounds[at]
	}
	for name, test := range map[string]struct {
		protocol PairedServingProtocol
		id       artifact.ID
		record   PairedServingRecord
		want     PairedServingOutcome
		reason   string
		held     bool
		broken   bool
	}{
		"equal arms":             {frozen, id, c.record(id, lossLimitCard, c.candidate, 12, nil, slower(func(round int) float64 { return noise[round] })), PairedServingPass, "", true, false},
		"3 ms faster but once":   {frozen, id, c.record(id, lossLimitCard, c.candidate, 12, nil, faster), PairedServingPass, "", true, false},
		"under the earlier rule": {earlier, earlierID, c.record(earlierID, lossLimitCard, c.candidate, 12, nil, faster), PairedServingInconclusive, "first-output at 312 tokens: the candidate read worse than the control by more than the control's own 1 in some rounds and not in others", false, false},
		"5 ms slower":            {frozen, id, c.record(id, lossLimitCard, c.candidate, 12, nil, slower(func(round int) float64 { return 5 + noise[round] })), PairedServingFail, "first-output at 8504 tokens: the candidate loses", false, true},
		"a contended round": {frozen, id, c.contend(c.record(id, lossLimitCard, c.candidate, 12, nil, slower(func(round int) float64 { return noise[round] })), func(_, round int) bool { return round == 4 }),
			PairedServingInconclusive, "the 11 clean rounds left are fewer than the protocol's 12", true, false},
	} {
		t.Run(name, func(t *testing.T) {
			verdict := judgePairedServing(test.protocol, test.id, test.record, c.surface, c.machine.Host)
			reasons := strings.Join(verdict.Reasons, "; ")
			if verdict.Outcome != test.want || test.reason != "" && !strings.Contains(reasons, test.reason) || test.want == PairedServingPass && reasons != "" {
				t.Fatalf("verdict = %s (%q), want %s naming %q", verdict.Outcome, verdict.Reasons, test.want, test.reason)
			}
			for _, tokens := range c.tokens {
				got := bound(t, verdict, tokens)
				var fields map[string]any
				testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(got))(t), &fields))
				upper, bounded := fields["upper"].(float64)
				if got.Held != test.held || got.Broken != test.broken {
					t.Errorf("first output at %d tokens = %v, want held %t and broken %t", tokens, fields, test.held, test.broken)
				}
				if test.id == id && (fields["limit"] != limit || !bounded || got.Held != (upper < limit)) {
					t.Errorf("first output at %d tokens = %v, want its upper bound against the limit of %g ms", tokens, fields, limit)
				}
			}
		})
	}
}

// TestAContendedPairedRecordGivesWayAtItsInputs holds the store's one record per paired inputs to a record that reads.
// A record a round of which ran beside other work keeps that round apart and reads short (judgePairedServing), so it
// holds its inputs for no verdict, and a later record of the same inputs takes its place; a record that ran clean keeps
// them, so a measurement taken again of unchanged code on an unchanged load cannot replace a reading. At 937a35ed0 a
// Gemma comparison four of whose rounds ran beside another session's tests held its inputs, and its clean
// re-measurement was refused.
func TestAContendedPairedRecordGivesWayAtItsInputs(t *testing.T) {
	t.Parallel()
	c := newLossLimitCase(t)
	_, store := overgodbtest.DataRoot(t)
	testcheck.Must(artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "checkpoint", Artifacts: []artifact.Descriptor{{ID: c.model}}}))(t)
	publish := func(protocol PairedServingProtocol, record PairedServingRecord) (PairedServingRecord, error) {
		record.Protocol = testcheck.Must(protocol.ID())(t)
		return PublishPairedServing(t.Context(), store, protocol, testcheck.Must(json.Marshal(record))(t), c.surface)
	}
	// The calibration is the control against itself, spread exactly 1 (TestPairedThroughputUsesAFixedLossLimitAtEveryPrompt).
	spread := []float64{1.5, -1.5, 1, -1, 0.5, -0.5, 0, 0}
	controlOnly := func(_, round int) (float64, float64) { return 40 + spread[round/2]/2, 40 - spread[round/2]/2 }
	uncalibrated := testcheck.Must(c.parse(t, c.design()))(t)
	calibration := testcheck.Must(publish(uncalibrated, c.record(artifact.ID{}, lossLimitCard, c.control, 16, controlOnly, nil)))(t)
	protocol := testcheck.Must(c.parse(t, c.calibrated(c.design(), calibration.ID, 1, 0, 12)))(t)
	noise := []float64{0.4, -0.2, -0.4, 0.2, 0.1, -0.1, -0.1, 0.1, 0.3, -0.3, -0.3, 0.3}
	equal := func(_, round int) (float64, float64) { return 40, 40 - noise[round%len(noise)] }
	verdict := func() PairedServingVerdict {
		return testcheck.Must(CheckPairedServing(t.Context(), store, protocol, c.surface, c.machine.Host))(t)
	}

	testcheck.Must(publish(protocol, c.contend(c.record(artifact.ID{}, lossLimitCard, c.candidate, 12, equal, nil), func(_, round int) bool { return round == 4 })))(t)
	if got := verdict(); got.Outcome != PairedServingInconclusive {
		t.Fatalf("a record whose round 4 ran beside a test = %s (%q), want inconclusive", got.Outcome, got.Reasons)
	}
	clean, err := publish(protocol, c.record(artifact.ID{}, lossLimitCard, c.candidate, 12, equal, nil))
	if err != nil {
		t.Fatalf("a clean record at the inputs of a contended one = %v, want it to take their place", err)
	}
	if got := verdict(); got.Outcome != PairedServingPass {
		t.Fatalf("the clean record that replaced a contended one = %s (%q), want it read and passing", got.Outcome, got.Reasons)
	}
	reversed := func(_, round int) (float64, float64) { return 40, 40 + noise[round%len(noise)] }
	if _, err := publish(protocol, c.record(artifact.ID{}, lossLimitCard, c.candidate, 12, reversed, nil)); err == nil ||
		!strings.Contains(err.Error(), "other readings of unchanged code on an unchanged load are refused") {
		t.Fatalf("other readings at the inputs of the clean record %s = %v, want them refused", clean.ID, err)
	}

	// A busy round cannot erase a separate loss, failure or omission.
	for _, check := range []struct {
		name   string
		change func(*PairedServingRecord)
		want   PairedServingOutcome
	}{
		{"failed candidate", func(r *PairedServingRecord) {
			pass := &r.Prompts[0].Rounds[0].Candidate
			*pass = PairedServingReading{Sequence: pass.Sequence, Failure: "failed candidate"}
		}, PairedServingFail},
		{"failed control", func(r *PairedServingRecord) {
			pass := &r.Prompts[0].Warmups[0].Control
			*pass = PairedServingReading{Sequence: pass.Sequence, Failure: "failed control"}
		}, PairedServingInconclusive},
		{"missing round", func(r *PairedServingRecord) { r.Prompts[2].Rounds = r.Prompts[2].Rounds[:11] }, PairedServingInconclusive},
		{"no graph reuse", func(r *PairedServingRecord) { r.Prompts[0].Rounds[0].Control.GraphLaunches = 2 }, PairedServingInconclusive},
		{"throughput", func(r *PairedServingRecord) {
			for i := range r.Prompts[0].Rounds {
				r.Prompts[0].Rounds[i].Candidate.ThroughputTokensPerSecond -= 10
			}
		}, PairedServingFail},
		{"first output", func(r *PairedServingRecord) {
			for i := range r.Prompts[0].Rounds {
				r.Prompts[0].Rounds[i].Candidate.FirstOutputMilliseconds *= 2
			}
		}, PairedServingFail},
		{"peak", func(r *PairedServingRecord) {
			for i := range r.Prompts[0].Rounds {
				r.Prompts[0].Rounds[i].Candidate.PeakDeviceBytes++
			}
		}, PairedServingFail},
		{"context", func(r *PairedServingRecord) { r.Candidate.ContextTokens-- }, PairedServingFail},
	} {
		t.Run(check.name, func(t *testing.T) {
			next := c.record(artifact.ID{}, lossLimitCard, c.candidate, 12, equal, nil)
			next.Load.Residency = check.name
			prior := c.contend(next, func(_, round int) bool { return round == 4 })
			prior.Prompts[0].Warmups = slices.Clone(prior.Prompts[0].Warmups)
			check.change(&prior)
			next.Candidate = prior.Candidate
			kept := testcheck.Must(publish(protocol, prior))(t)
			if _, err := publish(protocol, next); err == nil || !strings.Contains(err.Error(), "unchanged load") {
				t.Errorf("a contended record with %s was replaceable: %v", check.name, err)
			}
			if got := verdict(); got.Record != kept.ID || got.Outcome != check.want {
				t.Errorf("after retry read %s %s (%v), want %s %s", got.Record, got.Outcome, got.Reasons, kept.ID, check.want)
			}
		})
	}
	for _, fail := range []bool{false, true} {
		next := c.record(artifact.ID{}, lossLimitCard, c.control, 16, controlOnly, nil)
		next.Load.Residency = fmt.Sprintf("calibration-failed-%t", fail)
		prior := c.contend(next, func(_, round int) bool { return round == 4 })
		if fail {
			pass := &prior.Prompts[0].Rounds[0].Control
			*pass = PairedServingReading{Sequence: pass.Sequence, Failure: "calibration failed"}
		}
		testcheck.Must(publish(uncalibrated, prior))(t)
		if _, err := publish(uncalibrated, next); (err != nil) != fail {
			t.Errorf("retry of a calibration with pass failure %t: %v", fail, err)
		}
	}
}
