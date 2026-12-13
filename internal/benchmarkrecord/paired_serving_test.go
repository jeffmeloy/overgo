package benchmarkrecord

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
)

// TestPairedServingSameDecodeHoldsThroughput judges a record of one prompt whose candidate keeps every bound but its
// throughput, whose rounds are mixed: worse than the control by more than the control moves alone in some rounds and
// not in others. Readings that name the same decode arithmetic in every round (decode_executed, as the producer writes
// it) hold the throughput bound by that equality, and the record passes, as it does where the candidate read worse in
// every round: the same decode is the same work. Readings naming different decodes, the same decode in all rounds but
// one, or no decode, leave the bound to its rounds: mixed, inconclusive; worse in every round, broken.
func TestPairedServingSameDecodeHoldsThroughput(t *testing.T) {
	digest := func(text string) string {
		sum := sha256.Sum256([]byte(text))
		return hex.EncodeToString(sum[:])
	}
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, []byte("a paired serving protocol")))(t)
	model := testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, []byte("a native BF16 checkpoint")))(t)
	surface, commit := digest("the candidate's inference surface"), "aa109b1a88c2df5a0e60ac942e30d7ba5d882a92"
	protocol := PairedServingProtocol{
		Model:     model,
		Control:   PairedServingPath{Name: "control", Commit: commit, Projections: "native"},
		Candidate: PairedServingPath{Name: "candidate"},
		Prompts:   []PairedServingTokens{{Tokens: 312, Digest: digest("prompt")}},
		Forced:    PairedServingTokens{Tokens: 7, Digest: digest("forced")},
		Chunk:     8192, Warmups: 1, Rounds: 5,
	}
	// passes is the prompt's passes in the protocol's order, the control first in even passes, the candidate's
	// throughput the control's less harm(pass), every other reading alike.
	passes := func(harm func(pass int) float64) PairedServingPrompt {
		prompt := PairedServingPrompt{Tokens: 312, Digest: digest("prompt")}
		for pass := range protocol.Warmups + protocol.Rounds {
			reading := func(sequence int, executed string, throughput float64) PairedServingReading {
				return PairedServingReading{Sequence: sequence, FirstOutputMilliseconds: 80, ThroughputTokensPerSecond: throughput,
					PeakDeviceBytes: 1 << 34, Executed: executed, GraphLaunches: 7, GraphInstantiations: 2}
			}
			control, candidate := 2*pass+1, 2*pass+2
			if pass%2 == 1 {
				control, candidate = candidate, control
			}
			turn := PairedServingTurn{Control: reading(control, digest("native"), 33.75), Candidate: reading(candidate, digest("fresh"), 33.75-harm(pass))}
			if pass < protocol.Warmups {
				prompt.Warmups = append(prompt.Warmups, turn)
			} else {
				prompt.Rounds = append(prompt.Rounds, turn)
			}
		}
		return prompt
	}
	record := func(prompt PairedServingPrompt) PairedServingRecord {
		return PairedServingRecord{
			Version: artifact.InitialDocumentVersion, Protocol: id, Model: model, Environment: runrecord.Environment{Host: "this machine"},
			Surface: surface, Forced: protocol.Forced.Digest, Chunk: protocol.Chunk,
			Control:   PairedServingArm{Path: "control", Commit: commit, Projections: "native", ContextTokens: 262144},
			Candidate: PairedServingArm{Path: "candidate", Commit: commit, Projections: "native-products-fresh-cells-cache", ContextTokens: 262144},
			Prompts:   []PairedServingPrompt{prompt},
		}
	}
	// named is the record with each round's readings naming the decodes decode answers, through each reading's JSON.
	named := func(base PairedServingRecord, decode func(round int) (control, candidate string)) PairedServingRecord {
		set := func(reading PairedServingReading, digest string) PairedServingReading {
			var fields map[string]any
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(reading))(t), &fields))
			fields["decode_executed"] = digest
			var changed PairedServingReading
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(fields))(t), &changed))
			return changed
		}
		changed := base
		changed.Prompts = slices.Clone(base.Prompts)
		changed.Prompts[0].Rounds = slices.Clone(base.Prompts[0].Rounds)
		for round, turn := range changed.Prompts[0].Rounds {
			control, candidate := decode(round)
			changed.Prompts[0].Rounds[round] = PairedServingTurn{Control: set(turn.Control, control), Candidate: set(turn.Candidate, candidate)}
		}
		return changed
	}
	same := func(int) (string, string) { return digest("decode"), digest("decode") }
	mixed := record(passes(func(pass int) float64 { return float64(pass%2) * 0.4 }))
	worse := record(passes(func(int) float64 { return 0.4 }))
	for name, test := range map[string]struct {
		record PairedServingRecord
		want   PairedServingOutcome
		held   bool
	}{
		"same decode":            {named(mixed, same), PairedServingPass, true},
		"same decode, all worse": {named(worse, same), PairedServingPass, true},
		"other decodes":          {named(mixed, func(int) (string, string) { return digest("decode"), digest("another decode") }), PairedServingInconclusive, false},
		"one round other": {named(mixed, func(round int) (string, string) {
			if round == protocol.Rounds-1 {
				return digest("decode"), digest("another decode")
			}
			return same(round)
		}), PairedServingInconclusive, false},
		"no decode":            {mixed, PairedServingInconclusive, false},
		"no decode, all worse": {worse, PairedServingFail, false},
	} {
		t.Run(name, func(t *testing.T) {
			verdict := judgePairedServing(protocol, id, test.record, surface, "this machine")
			at := slices.IndexFunc(verdict.Bounds, func(bound PairedServingBound) bool { return bound.Metric == metric.Throughput })
			if verdict.Outcome != test.want || at < 0 || verdict.Bounds[at].Held != test.held ||
				test.want != PairedServingPass && !strings.Contains(strings.Join(verdict.Reasons, "; "), "throughput at 312 tokens") {
				t.Fatalf("verdict = %s (%q) with throughput %+v, want %s and the bound held %t", verdict.Outcome, verdict.Reasons, verdict.Bounds, test.want, test.held)
			}
		})
	}
}
