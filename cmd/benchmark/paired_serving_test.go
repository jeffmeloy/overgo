package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/devicelibraries"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/strataspec"
	"overgo/internal/strictjson"
	"overgo/internal/tensorstats"
	"overgo/internal/testcheck"
)

// TestPairedServingRequiresEveryProtectedBound replays the packed TF32 probe's paired serving costs
// (testdata/packed_tf32_paired.json) through benchmark -record-paired's commit and -check-paired's read of the store,
// under the design the probe ran: one warmup pass and two measured rounds a prompt. It fails on the warm 312-token first output, which it lost in
// both rounds by more than the control moved between them, although it gained 180 and 410 ms at 4096 and 8504 tokens.
// Within every bound the same evidence passes: the 312-token first output within the control's noise, and the
// 8504-token throughput, whose rounds the probe read 0.281 worse against a noise of 0.184 and then 0.08 better, mixed
// evidence, tied with the control's. That mixed throughput stays mixed, inconclusive, whether the readings name the same
// decode arithmetic in every round (decode_executed, as the producer writes it), different decodes or none: the rounds
// judge it, and the digest says only which arithmetic ran. With a prompt missing, fewer rounds than its protocol freezes,
// other code than the checked tree, or no record, it is inconclusive; a failed pass, one more byte of peak in every
// round or a shorter usable context fails it; and a tree other than the one it measured cannot commit it.
func TestPairedServingRequiresEveryProtectedBound(t *testing.T) {
	var probe struct {
		Provenance string `json:"provenance"`
		Chunk      int    `json:"chunk_tokens"`
		Context    int    `json:"context_tokens"`
		Prompts    []struct {
			Tokens int                                 `json:"tokens"`
			Source string                              `json:"source"`
			Passes []benchmarkrecord.PairedServingTurn `json:"passes"`
		} `json:"prompts"`
	}
	testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(os.ReadFile(filepath.Join("testdata", "packed_tf32_paired.json")))(t), &probe))
	digest := func(text string) string {
		sum := sha256.Sum256([]byte(text))
		return hex.EncodeToString(sum[:])
	}
	model := testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, []byte("gemma-4-12B-it native BF16")))(t)
	environment, load := pairedEnvironment(t)
	surface := digest("the packed TF32 candidate's inference surface")
	protocol := benchmarkrecord.PairedServingProtocol{
		Model:     model,
		Control:   benchmarkrecord.PairedServingPath{Name: "aa109b1a8 serving path", Commit: "aa109b1a88c2df5a0e60ac942e30d7ba5d882a92", Projections: "native"},
		Candidate: benchmarkrecord.PairedServingPath{Name: "packed TF32"},
		Forced:    benchmarkrecord.PairedServingTokens{Tokens: 7, Digest: digest("forced")},
		Chunk:     probe.Chunk, Warmups: 1, Rounds: 2,
		Sources: map[string]string{"model": probe.Provenance, "control": "the probe's incumbent arm", "candidate": "the probe's direct-down arm",
			"prompts": "the probe's three prompts", "forced": "the probe's forced continuation", "chunk_tokens": "cost.details line 2",
			"warmups": "each prompt's first pass, the first of its size on the load", "rounds": "each prompt's other two passes"},
	}
	record := benchmarkrecord.PairedServingRecord{
		Version: artifact.InitialDocumentVersion, Model: model, Environment: environment, Load: load, Surface: surface,
		Forced: protocol.Forced.Digest, Chunk: probe.Chunk,
		Control:   benchmarkrecord.PairedServingArm{Path: protocol.Control.Name, Commit: protocol.Control.Commit, Projections: "native", ContextTokens: probe.Context},
		Candidate: benchmarkrecord.PairedServingArm{Path: protocol.Candidate.Name, Commit: "3b98e34a17eede4d78b6ce8a785de345c13982b3", Projections: "packed TF32", ContextTokens: probe.Context},
	}
	for _, prompt := range probe.Prompts {
		passes := slices.Clone(prompt.Passes)
		for index := range passes {
			passes[index].Control.Executed, passes[index].Candidate.Executed = digest("incumbent"), digest("direct-down")
		}
		protocol.Prompts = append(protocol.Prompts, benchmarkrecord.PairedServingTokens{Tokens: prompt.Tokens, Digest: digest(prompt.Source)})
		record.Prompts = append(record.Prompts, benchmarkrecord.PairedServingPrompt{Tokens: prompt.Tokens, Digest: digest(prompt.Source),
			Warmups: passes[:protocol.Warmups], Rounds: passes[protocol.Warmups:]})
	}
	ranInOrder(&record, protocol.Forced.Tokens)
	protocol = ruled(t, protocol)
	check := func(t *testing.T, protocol benchmarkrecord.PairedServingProtocol, record *benchmarkrecord.PairedServingRecord, checked string) benchmarkrecord.PairedServingVerdict {
		t.Helper()
		return judgedPaired(t, protocol, record, surface, checked)
	}

	verdict := check(t, protocol, &record, surface)
	var broken []string
	for _, bound := range verdict.Bounds {
		if bound.Broken {
			broken = append(broken, fmt.Sprintf("%s@%d", bound.Metric, bound.Tokens))
		}
		if bound.Metric == metric.FirstOutput && bound.Tokens > probe.Prompts[0].Tokens && slices.ContainsFunc(bound.Harms, func(harm float64) bool { return harm >= 0 }) {
			t.Errorf("the packed candidate's first output at %d tokens = %+v, want a gain in every round", bound.Tokens, bound)
		}
	}
	if verdict.Outcome != benchmarkrecord.PairedServingFail || !slices.Equal(broken, []string{"first-output@312"}) || len(verdict.Bounds) != 3*len(probe.Prompts)+1 {
		t.Fatalf("the packed TF32 replay = %s with broken bounds %v of %d (%q), want a fail on the 312-token first output alone despite its long-prompt gains", verdict.Outcome, broken, len(verdict.Bounds), verdict.Reasons)
	}

	within := changedPaired(record, func(record *benchmarkrecord.PairedServingRecord) {
		for index, round := range record.Prompts[0].Rounds {
			round.Candidate.FirstOutputMilliseconds = round.Control.FirstOutputMilliseconds + verdictNoise(t, verdict, metric.FirstOutput, 312)/2
			record.Prompts[0].Rounds[index] = round
		}
		for index, round := range record.Prompts[2].Rounds {
			round.Candidate.ThroughputTokensPerSecond = round.Control.ThroughputTokensPerSecond
			record.Prompts[2].Rounds[index] = round
		}
	})
	if got := check(t, protocol, within, surface); got.Outcome != benchmarkrecord.PairedServingPass || len(got.Reasons) != 0 {
		t.Errorf("a candidate within the control's own noise at 312 tokens and ahead at length = %s (%q), want a pass", got.Outcome, got.Reasons)
	}

	store, protocolPath, recordPath := measuredPairedStore(t, protocol, &record)
	if _, err := recordPaired(t.Context(), protocolPath, recordPath, store, digest("another tree")); err == nil || !strings.Contains(err.Error(), "inference surface") {
		t.Errorf("committing the record from a tree other than the one it measured = %v, want a refusal", err)
	}

	// mixed keeps the 8504-token throughput's mixed rounds with every other bound within the control's noise.
	mixed := changedPaired(record, func(record *benchmarkrecord.PairedServingRecord) {
		for index, round := range record.Prompts[0].Rounds {
			round.Candidate.FirstOutputMilliseconds = round.Control.FirstOutputMilliseconds + verdictNoise(t, verdict, metric.FirstOutput, 312)/2
			record.Prompts[0].Rounds[index] = round
		}
	})
	frozen := protocol
	frozen.Rounds = 5
	for name, test := range map[string]struct {
		protocol benchmarkrecord.PairedServingProtocol
		record   *benchmarkrecord.PairedServingRecord
		checked  string
		want     benchmarkrecord.PairedServingOutcome
		reason   string
	}{
		"missing size": {protocol, changedPaired(*within, func(record *benchmarkrecord.PairedServingRecord) {
			record.Prompts = record.Prompts[:2]
		}), surface, benchmarkrecord.PairedServingInconclusive, "8504-token prompt"},
		"too few rounds": {frozen, &record, surface, benchmarkrecord.PairedServingInconclusive, "2 rounds, not the protocol's 1 and 5"},
		"other code":     {protocol, &record, digest("the checked tree"), benchmarkrecord.PairedServingInconclusive, "no record measured the protocol on this tree"},
		"no record":      {protocol, nil, surface, benchmarkrecord.PairedServingInconclusive, "no record"},
		"failed pass": {protocol, changedPaired(*within, func(record *benchmarkrecord.PairedServingRecord) {
			failed := &record.Prompts[1].Rounds[1].Candidate
			*failed = benchmarkrecord.PairedServingReading{Sequence: failed.Sequence, Failure: "out of device memory"}
		}), surface, benchmarkrecord.PairedServingFail, "failed pass 2 of the 4096-token prompt"},
		"one more byte": {protocol, changedPaired(*within, func(record *benchmarkrecord.PairedServingRecord) {
			for index := range record.Prompts[1].Rounds {
				record.Prompts[1].Rounds[index].Candidate.PeakDeviceBytes++
			}
		}), surface, benchmarkrecord.PairedServingFail, "peak-device-memory at 4096 tokens"},
		"shorter context": {protocol, changedPaired(*within, func(record *benchmarkrecord.PairedServingRecord) {
			record.Candidate.ContextTokens = probe.Context - probe.Chunk
		}), surface, benchmarkrecord.PairedServingFail, "usable-context"},
		"same decode":       {protocol, withDecode(t, *mixed, digest("decode"), digest("decode")), surface, benchmarkrecord.PairedServingInconclusive, "throughput at 8504 tokens"},
		"other decode":      {protocol, withDecode(t, *mixed, digest("decode"), digest("another decode")), surface, benchmarkrecord.PairedServingInconclusive, "throughput at 8504 tokens"},
		"unrecorded decode": {protocol, mixed, surface, benchmarkrecord.PairedServingInconclusive, "throughput at 8504 tokens"},
	} {
		t.Run(name, func(t *testing.T) {
			got := check(t, test.protocol, test.record, test.checked)
			if got.Outcome != test.want || !strings.Contains(strings.Join(got.Reasons, "; "), test.reason) {
				t.Fatalf("verdict = %s (%q), want %s naming %q", got.Outcome, got.Reasons, test.want, test.reason)
			}
		})
	}
}

// measuredRoundsRule is the measured-rounds/1 rule as a protocol's JSON holds it, as
// docs/verification/gemma-native-precision.json froze it at 57b645566: every protected bound judged by its fixed rounds
// within the control's consecutive spread. Each call answers a rule of its own, which a variant may change.
func measuredRoundsRule() map[string]any {
	return map[string]any{"version": "measured-rounds/1", "metrics": []string{"first-output", "throughput", "peak-device-memory", "usable-context"},
		"margin": "control-consecutive-spread", "stop": "fixed-rounds"}
}

// ruled is protocol freezing measured-rounds/1 (measuredRoundsRule), the rule these records are judged by, with a source
// for it, written into the protocol's JSON as a protocol file holds it.
func ruled(t *testing.T, protocol benchmarkrecord.PairedServingProtocol) benchmarkrecord.PairedServingProtocol {
	t.Helper()
	var fields map[string]any
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(protocol))(t), &fields))
	sources := maps.Clone(protocol.Sources)
	sources["rule"] = "measured-rounds/1, as docs/verification/gemma-native-precision.json froze it at 57b645566"
	fields["rule"], fields["sources"] = measuredRoundsRule(), sources
	var changed benchmarkrecord.PairedServingProtocol
	testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(json.Marshal(fields))(t), &changed))
	return changed
}

// gemmaProtocolPath is the frozen paired serving protocol of gemma-4-12B-it's native checkpoint.
func gemmaProtocolPath(t *testing.T) string {
	t.Helper()
	return filepath.Join(testcheck.RepoRoot(t), "docs", "verification", "gemma-native-precision.json")
}

// withDecode is record with every reading naming the decode arithmetic it executed, the control's control and the
// candidate's candidate, written into each reading's JSON where the producer writes it (decode_executed).
func withDecode(t *testing.T, record benchmarkrecord.PairedServingRecord, control, candidate string) *benchmarkrecord.PairedServingRecord {
	t.Helper()
	named := func(reading benchmarkrecord.PairedServingReading, decode string) benchmarkrecord.PairedServingReading {
		var fields map[string]any
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(reading))(t), &fields))
		fields["decode_executed"] = decode
		var changed benchmarkrecord.PairedServingReading
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(fields))(t), &changed))
		return changed
	}
	changed := record
	changed.Prompts = slices.Clone(record.Prompts)
	for index := range changed.Prompts {
		prompt := &changed.Prompts[index]
		prompt.Warmups, prompt.Rounds = slices.Clone(prompt.Warmups), slices.Clone(prompt.Rounds)
		for _, turns := range [][]benchmarkrecord.PairedServingTurn{prompt.Warmups, prompt.Rounds} {
			for turn := range turns {
				turns[turn].Control, turns[turn].Candidate = named(turns[turn].Control, control), named(turns[turn].Candidate, candidate)
			}
		}
	}
	return &changed
}

// verdictNoise is how far the control's own rounds moved on metric at tokens in verdict.
func verdictNoise(t *testing.T, verdict benchmarkrecord.PairedServingVerdict, name metric.Name, tokens int) float64 {
	t.Helper()
	at := slices.IndexFunc(verdict.Bounds, func(bound benchmarkrecord.PairedServingBound) bool {
		return bound.Metric == name && bound.Tokens == tokens
	})
	if at < 0 || verdict.Bounds[at].Noise <= 0 {
		t.Fatalf("no noise judged %s at %d tokens in %+v", name, tokens, verdict.Bounds)
	}
	return verdict.Bounds[at].Noise
}

// measuredPairedStore is a store of its own holding the protocol's checkpoint, and the protocol and the record, if any,
// measured under it, written where benchmark -record-paired and -check-paired read them.
func measuredPairedStore(t *testing.T, protocol benchmarkrecord.PairedServingProtocol, record *benchmarkrecord.PairedServingRecord) (*overgodb.Store, string, string) {
	t.Helper()
	root := t.TempDir()
	store := overgodbtest.Create(t, filepath.Join(root, "store"))
	testcheck.Must(artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "checkpoint", Artifacts: []artifact.Descriptor{{ID: protocol.Model}}}))(t)
	protocolPath, recordPath := filepath.Join(root, "protocol.json"), filepath.Join(root, "record.json")
	testcheck.NoError(t, os.WriteFile(protocolPath, testcheck.Must(json.Marshal(protocol))(t), 0o644))
	if record != nil {
		measured := *record
		measured.Protocol = testcheck.Must(protocol.ID())(t)
		testcheck.NoError(t, os.WriteFile(recordPath, testcheck.Must(json.Marshal(measured))(t), 0o644))
	}
	return store, protocolPath, recordPath
}

// judgedPaired commits the record, if any, as benchmark -record-paired does from the tree whose inference surface is
// measured, and judges the store as benchmark -check-paired does for the tree whose surface is checked.
func judgedPaired(t *testing.T, protocol benchmarkrecord.PairedServingProtocol, record *benchmarkrecord.PairedServingRecord, measured, checked string) benchmarkrecord.PairedServingVerdict {
	t.Helper()
	store, protocolPath, recordPath := measuredPairedStore(t, protocol, record)
	if record != nil {
		testcheck.Must(recordPaired(t.Context(), protocolPath, recordPath, store, measured))(t)
	}
	return testcheck.Must(checkPaired(t.Context(), protocolPath, store, checked, testcheck.Must(runrecord.ThisMachine())(t).Host))(t)
}

// changedPaired is base with each prompt's rounds copied and change made to the copy, so a case's change stays its own.
func changedPaired(base benchmarkrecord.PairedServingRecord, change func(*benchmarkrecord.PairedServingRecord)) *benchmarkrecord.PairedServingRecord {
	copied := base
	copied.Prompts = slices.Clone(base.Prompts)
	for index := range copied.Prompts {
		copied.Prompts[index].Warmups = slices.Clone(copied.Prompts[index].Warmups)
		copied.Prompts[index].Rounds = slices.Clone(copied.Prompts[index].Rounds)
	}
	change(&copied)
	return &copied
}

// TestMixedPairedServingEvidenceCannotPass replays records of a candidate against a control that reads the same in
// every pass, so the control moves by nothing between its rounds, through benchmark -record-paired's commit and
// -check-paired's judgement, the protocol's one warmup and five rounds at three prompts. A candidate 10 ms slower to its
// first output in four rounds and tied in the fifth, holding 1 GiB more at its peak in four, or decoding 3 tokens a
// second slower in four, has kept no bound, wherever its tie falls among the rounds: the evidence is inconclusive,
// never a pass, and the reasons name the metric and its length. Slower in all five rounds it fails, as it does serving
// a shorter context; tied in every round, or ahead in four and tied in one, it passes. Each verdict is the same whatever
// decode arithmetic the readings name, the same for both arms in every round, different or none: the rounds judge, and
// the digest says only which arithmetic ran. A record lacking a prompt is inconclusive, and its verdict reports every
// protected metric at every length the protocol names.
func TestMixedPairedServingEvidenceCannotPass(t *testing.T) {
	digest := func(text string) string {
		sum := sha256.Sum256([]byte(text))
		return hex.EncodeToString(sum[:])
	}
	model := testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, []byte("a native BF16 checkpoint")))(t)
	environment, load := pairedEnvironment(t)
	surface := digest("the candidate's inference surface")
	control := benchmarkrecord.PairedServingPath{Name: "control path", Commit: "aa109b1a88c2df5a0e60ac942e30d7ba5d882a92", Projections: "native"}
	protocol := benchmarkrecord.PairedServingProtocol{
		Model: model, Control: control, Candidate: benchmarkrecord.PairedServingPath{Name: "candidate path"},
		Forced: benchmarkrecord.PairedServingTokens{Tokens: 7, Digest: digest("forced")}, Chunk: 8192, Warmups: 1, Rounds: 5,
		Sources: map[string]string{"model": "a checkpoint", "control": "a path", "candidate": "another path", "prompts": "three prompts",
			"forced": "seven tokens", "chunk_tokens": "the load's chunk", "warmups": "one", "rounds": "five"},
	}
	steady := benchmarkrecord.PairedServingReading{FirstOutputMilliseconds: 80, ThroughputTokensPerSecond: 33, PeakDeviceBytes: 24 << 30}
	record := benchmarkrecord.PairedServingRecord{
		Version: artifact.InitialDocumentVersion, Model: model, Environment: environment, Load: load, Surface: surface,
		Forced: protocol.Forced.Digest, Chunk: protocol.Chunk,
		Control:   benchmarkrecord.PairedServingArm{Path: control.Name, Commit: control.Commit, Projections: "native", ContextTokens: 262144},
		Candidate: benchmarkrecord.PairedServingArm{Path: protocol.Candidate.Name, Commit: "3b98e34a17eede4d78b6ce8a785de345c13982b3", Projections: "exact", ContextTokens: 262144},
	}
	turn := benchmarkrecord.PairedServingTurn{Control: steady, Candidate: steady}
	turn.Control.Executed, turn.Candidate.Executed = digest("control kernels"), digest("candidate kernels")
	for _, tokens := range []int{312, 4096, 8504} {
		prompt := benchmarkrecord.PairedServingTokens{Tokens: tokens, Digest: digest(fmt.Sprint("prompt of ", tokens))}
		protocol.Prompts = append(protocol.Prompts, prompt)
		record.Prompts = append(record.Prompts, benchmarkrecord.PairedServingPrompt{Tokens: tokens, Digest: prompt.Digest,
			Warmups: []benchmarkrecord.PairedServingTurn{turn}, Rounds: slices.Repeat([]benchmarkrecord.PairedServingTurn{turn}, protocol.Rounds)})
	}
	ranInOrder(&record, protocol.Forced.Tokens)
	protocol = ruled(t, protocol)
	// rounds is the record with the candidate's reading in each round of the prompt at index changed by harm, where
	// harm holds one round's change each.
	rounds := func(index int, harm func(round int, reading *benchmarkrecord.PairedServingReading)) *benchmarkrecord.PairedServingRecord {
		return changedPaired(record, func(record *benchmarkrecord.PairedServingRecord) {
			for round := range record.Prompts[index].Rounds {
				harm(round, &record.Prompts[index].Rounds[round].Candidate)
			}
		})
	}
	judged := func(t *testing.T, record *benchmarkrecord.PairedServingRecord, want benchmarkrecord.PairedServingOutcome, reason string) {
		t.Helper()
		for variant, decoded := range map[string]*benchmarkrecord.PairedServingRecord{
			"no decode":         record,
			"the same decode":   withDecode(t, *record, digest("decode"), digest("decode")),
			"different decodes": withDecode(t, *record, digest("decode"), digest("another decode")),
		} {
			got := judgedPaired(t, protocol, decoded, surface, surface)
			if got.Outcome != want || !strings.Contains(strings.Join(got.Reasons, "; "), reason) {
				t.Fatalf("with %s, verdict = %s (%q), want %s naming %q", variant, got.Outcome, got.Reasons, want, reason)
			}
		}
	}
	judged(t, &record, benchmarkrecord.PairedServingPass, "")
	for tie := range protocol.Rounds {
		t.Run(fmt.Sprint("tie in round ", tie+1), func(t *testing.T) {
			judged(t, rounds(0, func(round int, reading *benchmarkrecord.PairedServingReading) {
				if round != tie {
					reading.FirstOutputMilliseconds += 10
				}
			}), benchmarkrecord.PairedServingInconclusive, "first-output at 312 tokens")
			judged(t, rounds(1, func(round int, reading *benchmarkrecord.PairedServingReading) {
				if round != tie {
					reading.PeakDeviceBytes += 1 << 30
				}
			}), benchmarkrecord.PairedServingInconclusive, "peak-device-memory at 4096 tokens")
			judged(t, rounds(2, func(round int, reading *benchmarkrecord.PairedServingReading) {
				if round != tie {
					reading.ThroughputTokensPerSecond -= 3
				}
			}), benchmarkrecord.PairedServingInconclusive, "throughput at 8504 tokens")
			judged(t, rounds(0, func(round int, reading *benchmarkrecord.PairedServingReading) {
				if round != tie {
					reading.FirstOutputMilliseconds -= 10
				}
			}), benchmarkrecord.PairedServingPass, "")
		})
	}
	judged(t, rounds(0, func(_ int, reading *benchmarkrecord.PairedServingReading) { reading.FirstOutputMilliseconds += 10 }),
		benchmarkrecord.PairedServingFail, "first-output at 312 tokens")
	judged(t, changedPaired(record, func(record *benchmarkrecord.PairedServingRecord) { record.Candidate.ContextTokens /= 2 }),
		benchmarkrecord.PairedServingFail, "usable-context")
	missing := judgedPaired(t, protocol, changedPaired(record, func(record *benchmarkrecord.PairedServingRecord) {
		record.Prompts = record.Prompts[:2]
	}), surface, surface)
	var reported []string
	for _, bound := range missing.Bounds {
		reported = append(reported, fmt.Sprintf("%s@%d", bound.Metric, bound.Tokens))
	}
	var want []string
	for _, prompt := range protocol.Prompts {
		for _, name := range []metric.Name{metric.FirstOutput, metric.Throughput, metric.PeakMemory} {
			want = append(want, fmt.Sprintf("%s@%d", name, prompt.Tokens))
		}
	}
	want = append(want, "usable-context@0")
	if missing.Outcome != benchmarkrecord.PairedServingInconclusive || !slices.Equal(reported, want) {
		t.Fatalf("a record lacking the 8504-token prompt = %s reporting %v, want inconclusive reporting %v", missing.Outcome, reported, want)
	}
}

// pairedEnvironment is an environment a paired load ran in on this machine, a card's with its device libraries, and the
// load on that card.
func pairedEnvironment(t *testing.T) (runrecord.Environment, benchmarkrecord.PairedServingLoad) {
	t.Helper()
	machine := testcheck.Must(runrecord.ThisMachine())(t)
	const card = "GPU-the-measured-card"
	environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{
		Host: machine.Host, OS: machine.OS, Arch: machine.Arch, Device: card, Backend: "cuda", Driver: "process",
		Libraries: devicelibraries.Libraries{Driver: "a driver", CUDA: 13040, Numeric: []devicelibraries.NumericEnvironment{devicelibraries.Numeric(130800, 8, 9, 142)}},
	}))(t)
	recipe := testcheck.Must(artifact.IdentifyBytes(artifact.KindRecipe, []byte("the served recipe")))(t)
	return environment, benchmarkrecord.PairedServingLoad{Device: card, Recipe: recipe, Residency: "device-native"}
}

// ranInOrder numbers record's readings by their place on one load in the protocol's order, each prompt's warmups then
// its rounds and the control first in even passes, and gives each measured pass a decode of forced tokens that
// captured its graph once and replayed it after.
func ranInOrder(record *benchmarkrecord.PairedServingRecord, forced int) {
	sequence := 0
	for index := range record.Prompts {
		prompt := &record.Prompts[index]
		for pass := range len(prompt.Warmups) + len(prompt.Rounds) {
			turn := &prompt.Rounds[max(0, pass-len(prompt.Warmups))]
			if pass < len(prompt.Warmups) {
				turn = &prompt.Warmups[pass]
			}
			readings := []*benchmarkrecord.PairedServingReading{&turn.Control, &turn.Candidate}
			if pass%2 == 1 {
				readings[0], readings[1] = readings[1], readings[0]
			}
			for _, reading := range readings {
				sequence++
				reading.Sequence = sequence
				if reading.Failure == "" {
					reading.GraphLaunches, reading.GraphInstantiations = uint64(forced), 1
				}
			}
		}
	}
}

// Keep the token streams in the host replay. A fast but wrong or truncated
// answer cannot earn a rate, even if its length happens to look plausible.
type forgeTurn struct {
	Name         string
	Width, Limit int
	Sampled      bool
	Output       []uint32
	Decode       int64
}

func (b forgeTurn) rate(a forgeTurn) (float64, bool) {
	if a.Width != 0 || b.Width <= 0 || a.Decode <= 0 || b.Decode <= 0 || b.Name != a.Name || b.Sampled != a.Sampled || b.Limit != a.Limit || len(b.Output) < 2 || !slices.Equal(b.Output, a.Output) || len(b.Output) > b.Limit {
		return 0, false
	}
	for i, id := range b.Output {
		if id == 200001 || id == 200008 {
			if i != len(b.Output)-1 {
				return 0, false
			}
			break
		}
		if i == len(b.Output)-1 && i+1 != b.Limit {
			return 0, false
		}
	}
	return float64(len(b.Output)-1) * 1e9 / float64(b.Decode), true
}

type forgeLookup struct {
	passes, kept, offered int
}

func replayForgeLookup(prompt []int32, output []uint32, rows int) forgeLookup {
	// Use the same 3 to 64 token matches as strataRoundDrafts, without
	// the learned choice between lookup and a second model. One row
	// always belongs to the target, including a mismatch or final bonus.
	d := strataspec.NewSuffixDrafter(3, 64, len(prompt)+len(output))
	d.Append(prompt...)
	d.Append(int32(output[0]))
	offer := make([]int32, rows-1)
	var result forgeLookup
	for at := 1; at < len(output); {
		n := d.Propose(min(len(offer), len(output)-at-1), offer)
		kept := 0
		for kept < n && uint32(offer[kept]) == output[at+kept] {
			kept++
		}
		result.passes++
		result.kept += kept
		result.offered += n
		for _, id := range output[at : at+kept+1] {
			d.Append(int32(id))
		}
		at += kept + 1
	}
	return result
}

type forgeBounds struct {
	Floor   map[string]float64 `json:"min_tokens_per_second"`
	Ceiling map[string]float64 `json:"max_ms"`
}
type forgeTargets struct {
	Runs int
	Spec struct {
		Prompts []struct {
			Name  string
			IDs   []int32 `json:"token_ids"`
			Limit int     `json:"max_tokens"`
			Floor float64 `json:"min_tokens_per_second"`
		}
	} `json:"spec_bench"`
	Decode, Prefill, HTTP forgeBounds
}

func readForgeTargets(t *testing.T) forgeTargets {
	t.Helper()
	data := testcheck.Must(os.ReadFile("../../internal/parity/testdata/glimmer_forge.json"))(t)
	if artifact.SHA256Hex(data) != "0900c4ed0821764564bb216445ee9c0b510eaf59359599c8fc88b760b8b8b540" {
		t.Fatal("changed published targets")
	}
	var target forgeTargets
	testcheck.NoError(t, json.Unmarshal(data, &target))
	if target.Runs != 5 || len(target.Spec.Prompts) != 2 {
		t.Fatal("missing Forge comparisons")
	}
	return target
}

// Validate all three arms before reporting rates and the trial verdict.
func TestGlimmerCandidateMeetsForgeTargets(t *testing.T) {
	t.Parallel()
	target := readForgeTargets(t)
	raw := testcheck.Must(os.ReadFile("testdata/glimmer_adaptive.json"))(t)
	if artifact.SHA256Hex(raw) != "e1724b31ae1ef09386621bf21b47320b29554fa90c9dfd95377cc910511ba53a" {
		t.Fatal("changed adaptive comparison")
	}
	var runs []forgeTurn
	testcheck.NoError(t, json.Unmarshal(raw, &runs))
	if len(runs) != 6*target.Runs*len(target.Spec.Prompts) {
		t.Fatal("incomplete adaptive trial")
	}
	for i, p := range target.Spec.Prompts {
		for _, sample := range []bool{false, true} {
			var rates, fixedRates []float64
			faster, improved := 0, 0
			for round := range target.Runs {
				triple := runs[:3]
				runs = runs[3:]
				if (i+round)%2 != 0 {
					slices.Reverse(triple)
				}
				plain, fixed, trial := triple[0], triple[1], triple[2]
				if plain.Name != p.Name || plain.Limit != p.Limit || plain.Sampled != sample || fixed.Width != 5 || trial.Width != 7 {
					t.Fatal("wrong arm", p.Name, round)
				}
				reference, ok := fixed.rate(plain)
				speed, exact := trial.rate(plain)
				if !ok || !exact {
					t.Fatalf("%s sampled=%t round=%d incomplete or wrong", p.Name, sample, round+1)
				}
				fixedRates = append(fixedRates, reference)
				rates = append(rates, speed)
				if trial.Decode < plain.Decode {
					faster++
				}
				if trial.Decode < fixed.Decode {
					improved++
				}
			}
			median, control := tensorstats.Median(rates), tensorstats.Median(fixedRates)
			met := faster == target.Runs && median > control && median >= p.Floor
			t.Logf("%s sampled=%t fixed %.2f adaptive %.2f tokens/s floor %.1f faster than plain %d/%d and fixed %d/%d qualified=%t", p.Name, sample, control, median, p.Floor, faster, target.Runs, improved, target.Runs, met)
		}
	}
}

func TestPublishedSpeedTargets(t *testing.T) {
	t.Parallel()
	t.Run("muse-glimmer", func(t *testing.T) {
		// The first pick completes the prompt's trigram. Accept 4 and 5,
		// reject 6, take 8 from the target and finish with a single pick.
		prefix := []int32{1, 2, 3, 4, 5, 6, 1, 2}
		output := []uint32{3, 4, 5, 8, 9}
		if got := replayForgeLookup(prefix, output, 4); got != (forgeLookup{2, 2, 3}) {
			t.Fatalf("rejected suffix and tail: %+v", got)
		}
		if got := replayForgeLookup(nil, output, 4); got != (forgeLookup{4, 0, 0}) {
			t.Fatalf("lookahead leaked into a fresh request: %+v", got)
		}
		if got := replayForgeLookup(prefix, output[:3], 4); got != (forgeLookup{1, 1, 1}) {
			t.Fatalf("missing final target token: %+v", got)
		}
		target := readForgeTargets(t)
		raw := testcheck.Must(os.ReadFile("testdata/glimmer_blocks.json"))(t)
		if artifact.SHA256Hex(raw) != "bf5a8264b03e86ee65b4a085486008d9935163ed5358e244d57b2b6384f21a94" {
			t.Fatal("changed comparison records")
		}
		var turns []forgeTurn
		testcheck.NoError(t, json.Unmarshal(raw, &turns))
		if len(turns) != 4*target.Runs*len(target.Spec.Prompts) {
			t.Fatal("incomplete Forge comparison")
		}
		var capacities []int
		for key := range target.Decode.Ceiling {
			capacities = append(capacities, testcheck.Must(strconv.Atoi(key))(t))
		}
		slices.Sort(capacities)
		for i, p := range target.Spec.Prompts {
			for _, sample := range []bool{false, true} {
				var rates []float64
				var stream []uint32
				faster, wrong := 0, 0
				for round := range target.Runs {
					a, b := turns[0], turns[1]
					turns = turns[2:]
					if (round+i)%2 != 0 {
						a, b = b, a
					}
					if a.Name != p.Name || a.Limit != p.Limit || a.Sampled != sample || b.Width != 5 {
						t.Fatal("wrong pair", p.Name, round)
					}
					rate, ok := b.rate(a)
					if !ok {
						wrong++
						continue
					}
					if stream != nil && !slices.Equal(stream, a.Output) {
						t.Fatal("the repeated draws no longer share a single stream", p.Name, sample)
					}
					stream = a.Output
					rates = append(rates, rate)
					if b.Decode < a.Decode {
						faster++
					}
				}
				if wrong > 0 {
					t.Logf("%s sampled=%t unqualified, %d/%d incomplete or wrong", p.Name, sample, wrong, target.Runs)
					continue
				}
				// Replay each distinct sequence once. The time budget includes
				// lookup, target verification, rejected rows and rollback.
				for _, rows := range capacities {
					with := replayForgeLookup(p.IDs, stream, rows)
					without := replayForgeLookup(nil, stream, rows)
					picks := len(stream) - 1
					if len(p.IDs) == 0 || with.passes+with.kept != picks || without.passes+without.kept != picks {
						t.Fatal("incomplete suffix replay", p.Name, rows)
					}
					// Expected counts from an independent backward scan of
					// the three most recent prior matches for each trigram.
					if p.Name == "code-edit" && rows == 64 && (with != (forgeLookup{15, 176, 366}) || without != (forgeLookup{183, 8, 149})) ||
						p.Name == "zero-entropy" && (with.offered != 0 || without.offered != 0) {
						t.Fatal("lookup differs from the reference scan", p.Name, rows, with, without)
					}
					budget := float64(time.Second/time.Millisecond) * float64(picks) / (p.Floor * float64(with.passes))
					t.Logf("%s sampled=%t lookup cap=%d rows, kept %d/%d vs output-only %d/%d, passes %d vs %d, target budget %.3f ms/pass", p.Name, sample, rows, with.kept, with.offered, without.kept, without.offered, with.passes, without.passes, budget)
				}
				median := tensorstats.Median(rates)
				t.Logf("%s sampled=%t median %.2f tokens/s floor %.1f met=%t faster %d/%d", p.Name, sample, median, p.Floor, median >= p.Floor, faster, target.Runs)
			}
		}
		// Prior Q6_K five-run medians from the pre-tiling cell comparison in
		// 7d694b2d6. These describe that implementation only.
		prior := map[string]float64{"1": 28.131, "4": 50.567, "8": 66.446, "16": 166.118, "32": 320.986, "64": 631.310, "128": 1256.053, "512": 4961.647, "1024": 9932.428}
		for _, s := range []forgeBounds{target.Decode, target.Prefill} {
			for m, limit := range s.Ceiling {
				ms, ok := prior[m]
				if !ok {
					t.Fatal("missing historical shape", m)
				}
				delete(prior, m)
				t.Logf("prior cells M=%s %.3f ms ceiling %.2f met=%t", m, ms, limit, ms <= limit)
			}
		}
		if len(prior) != 0 || len(target.HTTP.Floor)+len(target.HTTP.Ceiling) != 12 {
			t.Fatal("missing Forge targets")
		}
		for name, floor := range target.HTTP.Floor {
			t.Logf("%s >= %.1f tokens/s unknown, missing HTTP request", name, floor)
		}
		for name, ceiling := range target.HTTP.Ceiling {
			t.Logf("%s <= %.2f ms unknown, missing HTTP request", name, ceiling)
		}
		a := forgeTurn{Name: "control", Limit: 3, Output: []uint32{3, 4, 5}, Decode: 2e9}
		b := a
		b.Width, b.Decode = 1, 1e9
		if rate, ok := b.rate(a); !ok || rate != 2 {
			t.Fatal("the first token belongs to prefill")
		}
		for _, bad := range [][]uint32{nil, {3, 4}, {3, 4, 6}, {3, 200008, 5}} {
			b.Output = bad
			if _, ok := b.rate(a); ok {
				t.Fatal("credited missing or wrong output", bad)
			}
		}
	})
}
