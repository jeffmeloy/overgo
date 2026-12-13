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
	digest := func(text string) string {
		sum := sha256.Sum256([]byte(text))
		return hex.EncodeToString(sum[:])
	}
	model := testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, []byte("a native BF16 checkpoint")))(t)
	recipe := testcheck.Must(artifact.IdentifyBytes(artifact.KindRecipe, []byte("the served recipe")))(t)
	surface, commit := digest("the candidate's inference surface"), "aa109b1a88c2df5a0e60ac942e30d7ba5d882a92"
	machine := testcheck.Must(runrecord.ThisMachine())(t)
	const card = "GPU-the-measured-card"
	tokens := []int{312, 4096, 8504}
	// design is the protocol as its JSON holds it before its calibration is recorded.
	design := func() map[string]any {
		prompts := make([]any, len(tokens))
		for index, count := range tokens {
			prompts[index] = map[string]any{"tokens": count, "digest": digest(fmt.Sprint("prompt ", count))}
		}
		sources := map[string]any{}
		for _, name := range []string{"model", "control", "candidate", "prompts", "forced", "chunk_tokens", "warmups", "rule", "losses", "confidence", "power", "calibration"} {
			sources[name] = "the test's " + name
		}
		return map[string]any{
			"model": model, "control": map[string]any{"name": "control", "commit": commit, "projections": "native"},
			"candidate": map[string]any{"name": "candidate"}, "prompts": prompts,
			"forced": map[string]any{"tokens": 7, "digest": digest("forced")}, "chunk_tokens": 8192, "warmups": 1,
			"rule": map[string]any{"version": "measured-rounds/2", "metrics": []string{"first-output", "throughput", "peak-device-memory", "usable-context"},
				"margin": "throughput-loss-limit", "stop": "calibrated-rounds"},
			"losses": []float64{0.02, 0.02, 0.02}, "confidence": 0.95, "power": 0.8, "calibration": map[string]any{"rounds": 16},
			"sources": sources,
		}
	}
	// calibrated is fields with its calibration recorded as record, a mean of 40 and the spread deviation at every
	// prompt, and rounds rounds.
	calibrated := func(fields map[string]any, record artifact.ID, deviation float64, rounds int) map[string]any {
		fields["calibration"] = map[string]any{"rounds": 16, "record": record, "means": []float64{40, 40, 40}, "deviations": []float64{deviation, deviation, deviation}}
		fields["rounds"] = rounds
		fields["sources"].(map[string]any)["rounds"] = "the calibration's"
		return fields
	}
	parse := func(t *testing.T, fields map[string]any) (PairedServingProtocol, error) {
		t.Helper()
		return ParsePairedServingProtocol(testcheck.Must(json.Marshal(fields))(t))
	}
	identity := func(t *testing.T, fields map[string]any) artifact.ID {
		t.Helper()
		var protocol PairedServingProtocol
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(fields))(t), &protocol))
		return testcheck.Must(protocol.ID())(t)
	}
	control := PairedServingArm{Path: "control", Commit: commit, Projections: "native", ContextTokens: 262144}
	candidate := PairedServingArm{Path: "candidate", Commit: commit, Projections: "native-products-fresh-cells-cache", ContextTokens: 262144}
	// measured is a record of protocol on device, its second arm second, one warmup and rounds rounds a prompt in the
	// protocol's order, the control first in even passes; at answers the control's and the second arm's throughput in
	// each round of each prompt, every other reading alike.
	measured := func(protocol artifact.ID, device string, second PairedServingArm, rounds int, at func(prompt, round int) (float64, float64)) PairedServingRecord {
		environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{
			Host: machine.Host, OS: machine.OS, Arch: machine.Arch, Device: device, Backend: "cuda", Driver: "process",
			Libraries: devicelibraries.Libraries{Driver: "a driver", CUDA: 13040, Numeric: []devicelibraries.NumericEnvironment{devicelibraries.Numeric(130800, 8, 9, 142)}},
		}))(t)
		record := PairedServingRecord{Version: artifact.InitialDocumentVersion, Protocol: protocol, Model: model, Environment: environment,
			Load: PairedServingLoad{Device: device, Recipe: recipe, Residency: "device-native"}, Surface: surface, Forced: digest("forced"), Chunk: 8192,
			Control: control, Candidate: second}
		sequence := 0
		for index, count := range tokens {
			prompt := PairedServingPrompt{Tokens: count, Digest: digest(fmt.Sprint("prompt ", count))}
			for pass := range 1 + rounds {
				first, other := 40.0, 40.0
				if pass > 0 {
					first, other = at(index, pass-1)
				}
				read := func(throughput float64, executed string) PairedServingReading {
					return PairedServingReading{FirstOutputMilliseconds: 80, ThroughputTokensPerSecond: throughput, PeakDeviceBytes: 1 << 34,
						Executed: digest(executed), GraphLaunches: 7, GraphInstantiations: 2}
				}
				turn := PairedServingTurn{Control: read(first, control.Projections), Candidate: read(other, second.Projections)}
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
	// contended is the record with round 4 of each prompt run beside a test, written into each of its readings' JSON as
	// the producer writes it (competing).
	contended := changed(measured(id, card, candidate, 12, secondFaster(3, func(_, round int) float64 { return noise[round] })), func(_, round int, turn *PairedServingTurn) {
		if round != 4 {
			return
		}
		for _, reading := range []*PairedServingReading{&turn.Control, &turn.Candidate} {
			var fields map[string]any
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(*reading))(t), &fields))
			fields["competing"] = []string{"evaluate.test"}
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(fields))(t), reading))
		}
	})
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
			"a spread typed by hand": {calibrated(design(), calibration.ID, 0.95, 12), 12, PairedServingInconclusive, "spreads [1 1 1], not the protocol's"},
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
