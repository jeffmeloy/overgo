package main

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// landedGemmaRecord is the paired serving record 1e3b98766 landed gemma-4-12B-it's native-fresh serving on: the record
// benchmark -record-paired committed from testdata/gemma_native_fresh_paired.json, measured at 299cb0fc3.
const landedGemmaRecord = "evidence:sha256:2af20d5bc8a3814ee1d16bdce64a3caaa6706bf63b32c7c469246e7513731fc2"

// landedGemmaProtocol is the protocol that record measured: docs/verification/gemma-native-precision.json as it was
// frozen before rules were, with no rule.
const landedGemmaProtocol = "profile:sha256:fa1bd048a8a8eb304aff1d239fc637d87d5c9269791f198b0c23d350ac2c8dea"

// ruledGemmaProtocol is the protocol 57b645566 froze in docs/verification/gemma-native-precision.json: the landed
// protocol under measured-rounds/1, its five rounds and no loss limit, whose current verdict of that record stays
// reproducible whatever rule the file freezes later (measuredRoundsForm).
const ruledGemmaProtocol = "profile:sha256:a7a46c7ab6d4775c90c5fabfaae233dcee7685db15dad8e4a3689f8f10aa1bef"

// commandOutput runs the benchmark command with args, as its main does, and answers what it printed and its error.
func commandOutput(t *testing.T, args ...string) (string, error) {
	t.Helper()
	read, write, err := os.Pipe()
	testcheck.NoError(t, err)
	printed := make(chan []byte)
	go func() {
		data, _ := io.ReadAll(read)
		printed <- data
	}()
	stdout := os.Stdout
	os.Stdout = write
	runErr := run(args)
	os.Stdout = stdout
	testcheck.NoError(t, write.Close())
	return string(<-printed), runErr
}

// measuredRoundsForm makes fields, the Gemma protocol's, the protocol 57b645566 froze (ruledGemmaProtocol), whatever
// the file freezes now: measured-rounds/1 (measuredRoundsRule), five rounds, and nothing a loss limit adds.
func measuredRoundsForm(fields map[string]any) {
	sources := fields["sources"].(map[string]any)
	for _, name := range []string{"losses", "first_output_losses", "confidence", "power", "calibration"} {
		delete(fields, name)
		delete(sources, name)
	}
	fields["rule"], fields["rounds"] = measuredRoundsRule(), 5
	sources["rule"], sources["rounds"] = "measured-rounds/1, as 57b645566 froze it", "five rounds, as 57b645566 froze them"
}

// protocolVariant writes the Gemma protocol as 57b645566 froze it (measuredRoundsForm) with change made to its fields,
// as a file, and answers its path.
func protocolVariant(t *testing.T, change func(fields map[string]any)) string {
	t.Helper()
	var fields map[string]any
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(gemmaProtocolPath(t)))(t), &fields))
	measuredRoundsForm(fields)
	change(fields)
	path := filepath.Join(t.TempDir(), "protocol.json")
	testcheck.NoError(t, os.WriteFile(path, testcheck.Must(json.Marshal(fields))(t), 0o644))
	return path
}

// TestPairedReplaySeparatesHistoricalAndCurrentVerdicts commits a replica of the record 1e3b98766 landed Gemma's
// serving on (testdata/gemma_native_fresh_paired.json, which commits as 2af20d5bc8a3) under the protocol it measured,
// docs/verification/gemma-native-precision.json as frozen before rules were, to a store of its own, and replays it
// through benchmark -replay-paired against the protocol as 57b645566 froze its rule, measured-rounds/1
// (ruledGemmaProtocol), which a later rule in the file leaves as it was. The historical verdict is the decode-digest
// rule's pass, which held its throughput by the arms' same decode; the current one, under the frozen measured-rounds
// rule, is inconclusive: its throughput is mixed at 312, 4096 and 8504 tokens, though both arms decoded alike, while its
// first output and peak hold at every length and its usable context holds. The frozen rule is the protocol's identity:
// its current ID is not the landed one. A protocol without a rule, one freezing the refused
// decode-digest rule or a changed rule, a record the store lacks or of another protocol, a malformed record ID or no
// record argument, are refused by the command.
func TestPairedReplaySeparatesHistoricalAndCurrentVerdicts(t *testing.T) {
	data := testcheck.Must(os.ReadFile(filepath.Join("testdata", "gemma_native_fresh_paired.json")))(t)
	var record benchmarkrecord.PairedServingRecord
	testcheck.NoError(t, strictjson.DecodeBytes(data, &record))
	unruledPath := protocolVariant(t, func(fields map[string]any) {
		delete(fields, "rule")
		delete(fields["sources"].(map[string]any), "rule")
	})
	var unruled benchmarkrecord.PairedServingProtocol
	testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(os.ReadFile(unruledPath))(t), &unruled))
	roots, store := overgodbtest.DataRoot(t)
	testcheck.Must(artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "checkpoint", Artifacts: []artifact.Descriptor{{ID: unruled.Model}}}))(t)
	committed := testcheck.Must(benchmarkrecord.PublishPairedServing(t.Context(), store, unruled, data, record.Surface))(t)
	if committed.ID.String() != landedGemmaRecord || committed.Protocol.String() != landedGemmaProtocol {
		t.Fatalf("the replica committed as %s of %s, not the landed %s of %s", committed.ID, committed.Protocol, landedGemmaRecord, landedGemmaProtocol)
	}
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	ruledPath := protocolVariant(t, func(map[string]any) {})
	if ruled := testcheck.Must(readPairedProtocol(ruledPath))(t); testcheck.Must(ruled.ID())(t).String() != ruledGemmaProtocol {
		t.Fatalf("the Gemma protocol as 57b645566 froze it is %s, not %s", testcheck.Must(ruled.ID())(t), ruledGemmaProtocol)
	}

	printed, err := commandOutput(t, "-replay-paired", ruledPath, landedGemmaRecord)
	if err != nil {
		t.Fatalf("benchmark -replay-paired of the landed record = %v", err)
	}
	type judged struct {
		Protocol string `json:"protocol"`
		Rule     string `json:"rule"`
		Verdict  struct {
			Outcome string `json:"outcome"`
			Bounds  []struct {
				Tokens     int    `json:"tokens"`
				Metric     string `json:"metric"`
				Broken     bool   `json:"broken"`
				Held       bool   `json:"held"`
				SameDecode bool   `json:"same_decode"`
			} `json:"bounds"`
			Reasons []string `json:"reasons"`
		} `json:"verdict"`
	}
	var replay struct {
		Record     string `json:"record"`
		Protocol   string `json:"protocol"`
		Historical judged `json:"historical"`
		Current    judged `json:"current"`
	}
	testcheck.NoError(t, json.Unmarshal([]byte(printed), &replay))
	if replay.Record != landedGemmaRecord || replay.Protocol != landedGemmaProtocol || replay.Historical.Protocol != landedGemmaProtocol ||
		replay.Historical.Rule != "decode-digest/1" || replay.Historical.Verdict.Outcome != "pass" {
		t.Fatalf("the replay judged %s of %s historically as %+v, want the landed record's decode-digest pass", replay.Record, replay.Protocol, replay.Historical)
	}
	current := replay.Current
	if current.Rule != "measured-rounds/1" || current.Protocol != ruledGemmaProtocol || current.Verdict.Outcome != "inconclusive" {
		t.Fatalf("the replay judges it now under %s of %s as %s (%q), want the frozen measured-rounds rule, inconclusive", current.Rule, current.Protocol, current.Verdict.Outcome, current.Verdict.Reasons)
	}
	held := map[string]bool{}
	for _, bound := range current.Verdict.Bounds {
		mixed := !bound.Held && !bound.Broken
		switch {
		case bound.Metric == "throughput" && (!mixed || !bound.SameDecode):
			t.Errorf("the current throughput at %d tokens = %+v, want mixed rounds of arms that decoded alike", bound.Tokens, bound)
		case bound.Metric == "throughput" && !strings.Contains(strings.Join(current.Verdict.Reasons, "; "), "throughput at "+strconv.Itoa(bound.Tokens)+" tokens"):
			t.Errorf("the current verdict's reasons %q do not name the throughput at %d tokens", current.Verdict.Reasons, bound.Tokens)
		case bound.Metric != "throughput" && !bound.Held:
			t.Errorf("the current %s at %d tokens = %+v, want held", bound.Metric, bound.Tokens, bound)
		}
		held[bound.Metric+"@"+strconv.Itoa(bound.Tokens)] = bound.Held
	}
	for _, want := range []string{"first-output@312", "first-output@4096", "first-output@8504", "peak-device-memory@312",
		"peak-device-memory@4096", "peak-device-memory@8504", "usable-context@0", "throughput@312", "throughput@4096", "throughput@8504"} {
		if _, judged := held[want]; !judged {
			t.Errorf("the current verdict judged no %s among %v", want, held)
		}
	}

	retired := protocolVariant(t, func(fields map[string]any) { fields["rule"].(map[string]any)["version"] = "decode-digest/1" })
	widened := protocolVariant(t, func(fields map[string]any) { fields["rule"].(map[string]any)["margin"] = "eight-times-control-spread" })
	other := protocolVariant(t, func(fields map[string]any) {
		fields["control"].(map[string]any)["commit"] = "4a5cebea1" + strings.Repeat("0", 31)
	})
	for name, test := range map[string]struct {
		args   []string
		reason string
	}{
		"no rule":          {[]string{"-replay-paired", unruledPath, landedGemmaRecord}, "freezes no decision rule"},
		"the digest rule":  {[]string{"-replay-paired", retired, landedGemmaRecord}, "only replays the records it judged"},
		"a changed rule":   {[]string{"-replay-paired", widened, landedGemmaRecord}, "changes the measured-rounds/1 rule"},
		"another protocol": {[]string{"-replay-paired", other, landedGemmaRecord}, "measured protocol " + landedGemmaProtocol},
		"no such record":   {[]string{"-replay-paired", ruledPath, "evidence:sha256:" + strings.Repeat("0", 64)}, "holds no paired serving record"},
		"no record ID":     {[]string{"-replay-paired", ruledPath, "2af20d5bc8a3"}, "paired serving record"},
		"no argument":      {[]string{"-replay-paired", ruledPath}, "usage"},
		"no protocol":      {[]string{"-replay-paired", filepath.Join(t.TempDir(), "absent.json"), landedGemmaRecord}, "absent.json"},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := commandOutput(t, test.args...); err == nil || !strings.Contains(err.Error(), test.reason) {
				t.Fatalf("benchmark %q = %v, want a refusal naming %q", test.args, err, test.reason)
			}
		})
	}
}
