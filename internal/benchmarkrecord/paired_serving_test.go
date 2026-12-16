package benchmarkrecord

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
)

// TestSameDecodeCannotOverrideMeasuredThroughput judges records of one prompt whose candidate keeps every bound but,
// perhaps, its throughput, and varies one thing beside the rounds: whether the readings name the same decode arithmetic
// in every round (decode_executed, as the producer writes it), different decodes, or none. The rounds alone decide the
// throughput bound, whatever the digests say: a candidate slower in every round fails, by 0.4 tokens a second or from
// 33.75 to 0.75; slower in some rounds and not in others it is inconclusive; tied or ahead in every round it passes. The
// bound reports the same decode only where every round's readings name one (same_decode), to say which arithmetic ran.
func TestSameDecodeCannotOverrideMeasuredThroughput(t *testing.T) {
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
	digests := map[string]func(round int) (string, string){
		"the same decode":   func(int) (string, string) { return digest("decode"), digest("decode") },
		"different decodes": func(int) (string, string) { return digest("decode"), digest("another decode") },
	}
	for name, test := range map[string]struct {
		harm   func(pass int) float64
		want   PairedServingOutcome
		broken bool
		held   bool
	}{
		"slower in every round": {func(int) float64 { return 0.4 }, PairedServingFail, true, false},
		"0.75 of 33.75 tokens":  {func(int) float64 { return 33 }, PairedServingFail, true, false},
		"slower in some rounds": {func(pass int) float64 { return float64(pass%2) * 0.4 }, PairedServingInconclusive, false, false},
		"tied in every round":   {func(int) float64 { return 0 }, PairedServingPass, false, true},
		"faster in every round": {func(int) float64 { return -0.4 }, PairedServingPass, false, true},
	} {
		base := record(passes(test.harm))
		variants := map[string]PairedServingRecord{"no decode": base}
		for variant, decode := range digests {
			variants[variant] = named(base, decode)
		}
		for variant, judged := range variants {
			t.Run(name+", "+variant, func(t *testing.T) {
				verdict := judgePairedServing(protocol, id, judged, surface, "this machine")
				at := slices.IndexFunc(verdict.Bounds, func(bound PairedServingBound) bool { return bound.Metric == metric.Throughput })
				if at < 0 {
					t.Fatalf("the verdict judged no throughput: %+v", verdict.Bounds)
				}
				bound := verdict.Bounds[at]
				named := test.want != PairedServingPass && strings.Contains(strings.Join(verdict.Reasons, "; "), "throughput at 312 tokens")
				if verdict.Outcome != test.want || bound.Broken != test.broken || bound.Held != test.held ||
					bound.SameDecode != (variant == "the same decode") || test.want != PairedServingPass && !named {
					t.Fatalf("verdict = %s (%q) with throughput %+v, want %s, broken %t, held %t", verdict.Outcome, verdict.Reasons, bound,
						test.want, test.broken, test.held)
				}
			})
		}
	}
}

// TestPairedProtocolBindsItsDecisionRule reads the Gemma paired protocol (docs/verification/gemma-native-precision.json),
// which freezes its decision rule, and variants of it. The protocol parses, and its rule is its identity: without the
// rule, and as measured before loss limits were, its five rounds and nothing a loss limit adds, it is the protocol
// 1e3b98766 landed its record on (profile:sha256:fa1bd048), another protocol, and with any part of its rule changed - its
// version to one no judge defines or to the refused decode-digest rule, its metrics, its margin or its stop - it is yet
// another. A reader refuses each of those for measurement, and a rule without its source.
func TestPairedProtocolBindsItsDecisionRule(t *testing.T) {
	data := testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "docs", "verification", "gemma-native-precision.json")))(t)
	variant := func(change func(fields map[string]any)) []byte {
		var fields map[string]any
		testcheck.NoError(t, json.Unmarshal(data, &fields))
		change(fields)
		return testcheck.Must(json.Marshal(fields))(t)
	}
	// identity is what the protocol data names freezes, read whatever it holds.
	identity := func(data []byte) artifact.ID {
		var protocol PairedServingProtocol
		testcheck.NoError(t, json.Unmarshal(data, &protocol))
		return testcheck.Must(protocol.ID())(t)
	}
	frozen, err := ParsePairedServingProtocol(data)
	if err != nil {
		t.Fatalf("the frozen Gemma protocol = %v, want it read", err)
	}
	id := testcheck.Must(frozen.ID())(t)
	unruled := variant(func(fields map[string]any) {
		delete(fields, "rule")
		delete(fields["sources"].(map[string]any), "rule")
	})
	if _, err := ParsePairedServingProtocol(unruled); err == nil || !strings.Contains(err.Error(), "freezes no decision rule") {
		t.Fatalf("the protocol without its rule = %v, want a refusal naming its missing rule", err)
	}
	landed := identity(variant(func(fields map[string]any) {
		for _, name := range []string{"rule", "losses", "first_output_losses", "confidence", "power", "calibration"} {
			delete(fields, name)
		}
		fields["rounds"] = 5
	}))
	if landed.String() != "profile:sha256:fa1bd048a8a8eb304aff1d239fc637d87d5c9269791f198b0c23d350ac2c8dea" || identity(unruled) == id {
		t.Fatalf("the protocol as measured before rules is %s, and without its rule %s against %s with it, want the landed protocol and another", landed, identity(unruled), id)
	}
	rule := func(change func(rule map[string]any)) []byte {
		return variant(func(fields map[string]any) { change(fields["rule"].(map[string]any)) })
	}
	changed := "changes the " + frozen.Rule.Version + " rule"
	for name, test := range map[string]struct {
		data   []byte
		reason string
	}{
		"an undefined version": {rule(func(rule map[string]any) { rule["version"] = "measured-rounds/3" }), "no judge defines"},
		"the digest rule":      {rule(func(rule map[string]any) { rule["version"] = "decode-digest/1" }), "only replays the records it judged"},
		"fewer metrics": {rule(func(rule map[string]any) {
			rule["metrics"] = []string{"first-output", "peak-device-memory", "usable-context"}
		}), changed},
		"a wider margin": {rule(func(rule map[string]any) { rule["margin"] = "eight-times-control-spread" }), changed},
		"an open stop":   {rule(func(rule map[string]any) { rule["stop"] = "until-held" }), changed},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := ParsePairedServingProtocol(test.data); err == nil || !strings.Contains(err.Error(), test.reason) {
				t.Fatalf("the protocol with %s = %v, want a refusal naming %q", name, err, test.reason)
			}
			if changed := identity(test.data); changed == id {
				t.Fatalf("the protocol with %s is %s, the frozen protocol's own", name, changed)
			}
		})
	}
	unsourced := variant(func(fields map[string]any) { delete(fields["sources"].(map[string]any), "rule") })
	if _, err := ParsePairedServingProtocol(unsourced); err == nil || !strings.Contains(err.Error(), "rule") {
		t.Fatalf("the protocol whose rule has no source = %v, want a refusal", err)
	}
}

// TestPairedSummaryKeepsMissingCountersDistinctFromZero replays the older
// wire format and checks the two arms and the sign of changes independently.
func TestPairedSummaryKeepsMissingCountersDistinctFromZero(t *testing.T) {
	prompt := PairedServingPrompt{Tokens: 7}
	for i, pair := range [][2]float64{{1, 2}, {8, 1}, {9, 11}} {
		a := PairedServingReading{ThroughputTokensPerSecond: pair[0], FirstOutputMilliseconds: 1, PeakDeviceBytes: 3}
		b := a
		b.ThroughputTokensPerSecond = pair[1]
		prompt.Rounds = append(prompt.Rounds, PairedServingTurn{Control: a, Candidate: b})
		if i == 0 {
			old := PairedServingRecord{Prompts: []PairedServingPrompt{prompt}}.Summaries()[0]
			if old.Picks != 0 || old.Control != nil || old.Candidate != nil || old.FirstDifference != nil || old.Measured != 1 {
				t.Fatalf("invented observations on an older record: %+v", old)
			}
		}
		a.Selected, b.Selected = []int32{1, 2}, []int32{0, 2}
		a.KernelLaunches, a.GraphUpdates, a.ComputeStreamSynchronizations = new(uint64(i)), new(uint64(0)), new(uint64(2))
		b.KernelLaunches, b.GraphUpdates, b.ComputeStreamSynchronizations = new(uint64(3)), new(uint64(1)), new(uint64(4))
		prompt.Rounds[i] = PairedServingTurn{Control: a, Candidate: b}
	}
	got := PairedServingRecord{Prompts: []PairedServingPrompt{prompt}}.Summaries()[0]
	if got.FirstDifference == nil || *got.FirstDifference != 0 || got.Differences != 3 || got.Picks != 6 ||
		got.Control == nil || *got.Control != (decodeTotals{Kernels: 3, Waits: 6}) ||
		got.Candidate == nil || *got.Candidate != (decodeTotals{Kernels: 9, Updates: 3, Waits: 12}) {
		t.Fatalf("summary lost measured counters or step zero: %+v", got)
	}
	if m := got.Metrics[metric.Throughput]; m.Control != 8 || m.Candidate != 2 || m.Delta != 1 || m.Better != 2 || m.Worse != 1 {
		t.Fatalf("wanted median of paired changes: %+v", m)
	}
}
