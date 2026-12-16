package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/cuda/executor"
	"overgo/internal/devicelibraries"
	"overgo/internal/inference"
	"overgo/internal/landing"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// fakePairedLoad passes each arm as a load on the arm's path would (pairedLoad): the arithmetic digest of the path it
// is on, and of its decode, the path's own unless sameDecode makes it one for both paths, the same times and peak on
// either path unless change makes a pass otherwise, a decode that captures its graph once and replays it after, and
// the usable context each path's layout holds. It logs each pass it ran by path and prompt length, and with ignore set
// its switch takes no effect. It is its own machine (pairedMachine), so no test takes the host's measurement turn: it
// counts the turns taken of it and the passes measured outside one, and the work beside a reading is beside's answer for
// the reading's place among its readings, from one, none without it.
type fakePairedLoad struct {
	path       inference.ProjectionPath
	ignore     bool
	sameDecode bool
	contexts   map[inference.ProjectionPath]uint32
	change     func(pass int, path inference.ProjectionPath, measured *inference.MeasuredPass) error
	log        []string
	turns      int
	held       bool
	outside    int
	reads      int
	beside     func(read int) []string
	// opened and closed count the load's opens and closes (opening), openedOutside and closedOutside those outside a
	// turn of its machine.
	opened, closed, openedOutside, closedOutside int
}

// Measuring holds the fake machine's measurement turn for run, as landing.Measuring holds the host's.
func (l *fakePairedLoad) Measuring(_ context.Context, _ io.Writer, run func() error) (landing.Reading, error) {
	l.turns++
	l.held = true
	err := run()
	l.held = false
	return landing.Reading{}, err
}

// opening opens the fake load under inputs (pairedOpening), counting its opens and closes and those outside a turn of
// its machine.
func (l *fakePairedLoad) opening(inputs pairedInputs) pairedOpening {
	return func(context.Context) (pairedLoad, pairedInputs, func() error, error) {
		l.opened++
		if !l.held {
			l.openedOutside++
		}
		return l, inputs, func() error {
			l.closed++
			if !l.held {
				l.closedOutside++
			}
			return nil
		}, nil
	}
}

// captureFake captures inputs on load, its own machine, as benchmark -measure-paired captures them on a runner it opens
// in its machine's turn.
func captureFake(ctx context.Context, load *fakePairedLoad, inputs pairedInputs) (benchmarkrecord.PairedServingRecord, error) {
	return capturePaired(ctx, load, load.opening(inputs), io.Discard)
}

// WorkBeside is the work the fake machine runs beside the measurement now, beside's for this reading.
func (l *fakePairedLoad) WorkBeside() []string {
	l.reads++
	if l.beside == nil {
		return nil
	}
	return l.beside(l.reads)
}

// fakeDecodeDigest is the decode arithmetic's digest a fake load reports for path, or for every path with same.
func fakeDecodeDigest(path inference.ProjectionPath, same bool) string {
	name := "decode on " + path.String()
	if same {
		name = "decode"
	}
	sum := sha256.Sum256([]byte(name))
	return hex.EncodeToString(sum[:])
}

func (l *fakePairedLoad) ServeProjections(_ context.Context, path inference.ProjectionPath) error {
	if !l.ignore {
		l.path = path
	}
	return nil
}

func (l *fakePairedLoad) MeasurePass(_ context.Context, prompt, forced []tokenizer.TokenID) (inference.MeasuredPass, error) {
	if !l.held {
		l.outside++
	}
	pass := len(l.log)
	l.log = append(l.log, fmt.Sprintf("%s@%d", l.path, len(prompt)))
	sum := sha256.Sum256([]byte(l.path.String()))
	measured := inference.MeasuredPass{
		Selected:    make([]tokenizer.TokenID, len(forced)+1),
		FirstOutput: 80 * time.Millisecond, Decode: time.Duration(len(forced)) * 30 * time.Millisecond, PeakDeviceBytes: 24 << 30,
		Executed:       executor.ExecutedPrecision{Digest: hex.EncodeToString(sum[:])},
		DecodeExecuted: executor.ExecutedPrecision{Digest: fakeDecodeDigest(l.path, l.sameDecode)},
		GraphLaunches:  uint64(len(forced)), GraphInstantiations: 1,
	}
	if l.change != nil {
		if err := l.change(pass, l.path, &measured); err != nil {
			return inference.MeasuredPass{}, err
		}
	}
	return measured, nil
}

func (l *fakePairedLoad) UsableContext(uint64) (uint32, error) { return l.contexts[l.path], nil }

func (l *fakePairedLoad) PromptChunkTokens() int { return 8192 }

// pairedCaptureCase is a protocol of three prompts cycled from one, three forced tokens, one warmup and five rounds,
// and the inputs a capture of it on this machine binds: a tree that serves exact projections against the native
// control.
func pairedCaptureCase(t *testing.T, surface string) (benchmarkrecord.PairedServingProtocol, pairedInputs) {
	t.Helper()
	base := []tokenizer.TokenID{2, 7, 1, 8, 2, 8}
	var prompts [][]tokenizer.TokenID
	for _, tokens := range []int{5, 9, 13} {
		prompt := make([]tokenizer.TokenID, tokens)
		for position := range prompt {
			prompt[position] = base[position%len(base)]
		}
		prompts = append(prompts, prompt)
	}
	forced := []tokenizer.TokenID{3, 1, 4}
	environment, load := pairedEnvironment(t)
	protocol := benchmarkrecord.PairedServingProtocol{
		Model:     testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, []byte("a native BF16 checkpoint")))(t),
		Control:   benchmarkrecord.PairedServingPath{Name: "control path", Commit: "aa109b1a88c2df5a0e60ac942e30d7ba5d882a92", Projections: "native"},
		Candidate: benchmarkrecord.PairedServingPath{Name: "candidate path"},
		Forced:    pairedTokensDigest(forced), Chunk: 8192, Warmups: 1, Rounds: 5,
		Sources: map[string]string{"model": "a checkpoint", "control": "the native path", "candidate": "the served path",
			"prompts": "three cycled prompts", "forced": "three tokens", "chunk_tokens": "the load's chunk", "warmups": "one", "rounds": "five"},
	}
	for _, prompt := range prompts {
		protocol.Prompts = append(protocol.Prompts, pairedTokensDigest(prompt))
	}
	protocol = ruled(t, protocol)
	return protocol, pairedInputs{
		Protocol: protocol, Prompts: prompts, Forced: forced, Model: protocol.Model, Environment: environment, Load: load,
		Surface: surface, Commit: "3b98e34a17eede4d78b6ce8a785de345c13982b3", Served: inference.ExactProjections, Budget: 1 << 34,
	}
}

// newFakePairedLoad is a fake load whose two paths' layouts hold the same context.
func newFakePairedLoad() *fakePairedLoad {
	return &fakePairedLoad{contexts: map[inference.ProjectionPath]uint32{inference.NativeProjections: 262144, inference.ExactProjections: 262144}}
}

// TestPairedCaptureKeepsEachGreedyPick makes the two paths agree at the
// first output and in their graph arithmetic but part on the last forced
// step. Inspect the written record so a missing field fails on the evidence.
func TestPairedCaptureKeepsEachGreedyPick(t *testing.T) {
	surface := strings.Repeat("ab", sha256.Size)
	protocol, inputs := pairedCaptureCase(t, surface)
	load := newFakePairedLoad()
	load.sameDecode = true
	load.change = func(_ int, path inference.ProjectionPath, pass *inference.MeasuredPass) error {
		pass.Selected = []tokenizer.TokenID{0, 7, 9, 11}
		if path == inference.ExactProjections {
			pass.Selected[3] = 13
		}
		return nil
	}
	var progress strings.Builder
	record := testcheck.Must(capturePaired(t.Context(), load, load.opening(inputs), &progress))(t)
	store, config, path := measuredPairedStore(t, protocol, &record)
	written := testcheck.Must(recordPaired(t.Context(), config, path, store, surface))(t)
	type reading struct{ Selected []int32 }
	type turn struct{ Control, Candidate reading }
	var wire struct {
		Prompts []struct{ Warmups, Rounds []turn }
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(written))(t), &wire))
	for _, prompt := range wire.Prompts {
		for _, pass := range slices.Concat(prompt.Warmups, prompt.Rounds) {
			if !slices.Equal(pass.Control.Selected, []int32{0, 7, 9, 11}) || !slices.Equal(pass.Candidate.Selected, []int32{0, 7, 9, 13}) {
				t.Fatalf("greedy selections lost after publication: %+v", pass)
			}
		}
	}
	if !strings.Contains(progress.String(), "1 of 4 picks differ, first at step 3") {
		t.Fatal("the forced continuation changed without a diagnostic")
	}
	if got := judgedPaired(t, protocol, &record, surface, surface); got.Outcome != benchmarkrecord.PairedServingPass {
		t.Fatalf("diagnostic changed timing judgment: %+v", got)
	}
	// A partial trace in the file is not a historical reading. Corrupt
	// the warmup before the store sees it, leaving the measured rounds.
	data := testcheck.Must(os.ReadFile(path))(t)
	for _, picks := range []string{"null", "[]", "[0,7,9]", "[0,7,9,-1]", "[null,7,9,11]"} {
		changed := strings.Replace(string(data), `"selected":[0,7,9,11]`, `"selected":`+picks, 1)
		testcheck.NoError(t, os.WriteFile(path, []byte(changed), 0600))
		if _, err := recordPaired(t.Context(), config, path, store, surface); err == nil || !strings.Contains(err.Error(), "greedy picks") {
			t.Fatalf("published invalid picks %s: %v", picks, err)
		}
	}
	for _, bad := range [][]tokenizer.TokenID{nil, {1, 2, 3}, {1, 2, 3, 4, 5}, {1, 2, -1, 4}} {
		load.change = func(_ int, _ inference.ProjectionPath, pass *inference.MeasuredPass) error {
			pass.Selected = bad
			return nil
		}
		failed := testcheck.Must(captureFake(t.Context(), load, inputs))(t)
		if failed.Prompts[0].Rounds[0].Control.Failure == "" {
			t.Fatalf("accepted invalid picks %v", bad)
		}
	}
}

// TestPairedCaptureBindsTheExecutedArms runs the producer benchmark -measure-paired runs (capturePaired) on a fake load
// and commits and judges what it writes as benchmark -record-paired and -check-paired do. The load passes the arms in
// the protocol's order, each prompt's warmup and five rounds with the control first in even passes, each pass on its
// arm's path, and the record numbers every reading by its place on the load, names each arm's projections and the
// usable context its layout holds, and each reading's decode arithmetic, and passes. Throughput rounds that a candidate
// decoding slower every other turn makes mixed are inconclusive, whether both arms decoded with the same arithmetic or
// not: the rounds judge, and the digest says only which arithmetic ran. A switch that does not take leaves both arms
// one executed path,
// inconclusive; a candidate pass the load refuses for computing otherwise than its path, whose decode replayed no
// captured graph, or whose decode left a step uncaptured, as a served greedy decode's never does, is kept as that arm's
// failure at its place and fails it, as a shorter context does. Relabelled
// evidence - arms swapped, or two readings of a pass swapped - and a record of another machine are inconclusive;
// a record whose environment names no device libraries, whose load is not on its environment's card, or of the earlier
// record schema, is refused at its commit. Prompts the protocol does not freeze, or a tree serving the control's
// projections, are refused before a pass.
func TestPairedCaptureBindsTheExecutedArms(t *testing.T) {
	surface := strings.Repeat("ab", sha256.Size)
	protocol, inputs := pairedCaptureCase(t, surface)
	load := newFakePairedLoad()
	record := testcheck.Must(captureFake(t.Context(), load, inputs))(t)
	var order []string
	for index, prompt := range inputs.Prompts {
		for pass := range protocol.Warmups + protocol.Rounds {
			arms := []string{"native", "exact"}
			if pass%2 == 1 {
				slices.Reverse(arms)
			}
			for _, arm := range arms {
				order = append(order, fmt.Sprintf("%s@%d", arm, len(prompt)))
			}
		}
		if got := record.Prompts[index]; got.Tokens != len(prompt) || len(got.Warmups) != protocol.Warmups || len(got.Rounds) != protocol.Rounds {
			t.Fatalf("prompt %d recorded %d tokens, %d warmups and %d rounds", index, got.Tokens, len(got.Warmups), len(got.Rounds))
		}
	}
	if !slices.Equal(load.log, order) {
		t.Fatalf("the load passed %v, want the protocol's order %v", load.log, order)
	}
	last := record.Prompts[2].Rounds[protocol.Rounds-1]
	if record.Control.Projections != "native" || record.Candidate.Projections != "exact" || record.Candidate.ContextTokens != 262144 ||
		last.Control.Sequence != len(order) || last.Candidate.Sequence != len(order)-1 {
		t.Fatalf("the record names arms %+v and %+v and its last pass places %d and %d of %d", record.Control, record.Candidate, last.Control.Sequence, last.Candidate.Sequence, len(order))
	}
	judged := func(t *testing.T, record benchmarkrecord.PairedServingRecord, want benchmarkrecord.PairedServingOutcome, reason string) {
		t.Helper()
		got := judgedPaired(t, protocol, &record, surface, surface)
		if got.Outcome != want || !strings.Contains(strings.Join(got.Reasons, "; "), reason) {
			t.Fatalf("verdict = %s (%q), want %s naming %q", got.Outcome, got.Reasons, want, reason)
		}
	}
	judged(t, record, benchmarkrecord.PairedServingPass, "")
	for _, prompt := range record.Prompts {
		for _, turn := range prompt.Rounds {
			if turn.Control.DecodeExecuted != fakeDecodeDigest(inference.NativeProjections, false) ||
				turn.Candidate.DecodeExecuted != fakeDecodeDigest(inference.ExactProjections, false) {
				t.Fatalf("the record names decodes %q and %q, not each arm's own", turn.Control.DecodeExecuted, turn.Candidate.DecodeExecuted)
			}
		}
	}

	captured := func(t *testing.T, load *fakePairedLoad) benchmarkrecord.PairedServingRecord {
		t.Helper()
		return testcheck.Must(captureFake(t.Context(), load, inputs))(t)
	}
	t.Run("the same decode", func(t *testing.T) {
		// The candidate decodes slower every other turn: mixed throughput rounds against a control that does not move.
		slower := func(pass int, path inference.ProjectionPath, measured *inference.MeasuredPass) error {
			if path == inference.ExactProjections && pass/2%2 == 0 {
				measured.Decode += 30 * time.Millisecond
			}
			return nil
		}
		mixed := newFakePairedLoad()
		mixed.change = slower
		judged(t, captured(t, mixed), benchmarkrecord.PairedServingInconclusive, "throughput")
		same := newFakePairedLoad()
		same.change, same.sameDecode = slower, true
		judged(t, captured(t, same), benchmarkrecord.PairedServingInconclusive, "throughput")
	})
	t.Run("a switch that does not take", func(t *testing.T) {
		stuck := newFakePairedLoad()
		stuck.ignore, stuck.path = true, inference.NativeProjections
		judged(t, captured(t, stuck), benchmarkrecord.PairedServingInconclusive, "must be one each and differ")
	})
	t.Run("a fallback", func(t *testing.T) {
		fallen := newFakePairedLoad()
		fallen.change = func(pass int, path inference.ProjectionPath, _ *inference.MeasuredPass) error {
			if pass == 6 && path == inference.ExactProjections {
				return errors.New("inference: the exact path multiplied a product natively")
			}
			return nil
		}
		record := captured(t, fallen)
		if failure := record.Prompts[0].Rounds[2].Candidate; failure.Failure == "" || failure.Sequence != 7 {
			t.Fatalf("the refused pass was recorded as %+v, want the candidate's failure at place 7", failure)
		}
		judged(t, record, benchmarkrecord.PairedServingFail, "the candidate failed pass 3 of the 5-token prompt")
	})
	t.Run("no graph reuse", func(t *testing.T) {
		recaptured := newFakePairedLoad()
		recaptured.change = func(_ int, path inference.ProjectionPath, measured *inference.MeasuredPass) error {
			if path == inference.ExactProjections {
				measured.GraphInstantiations = measured.GraphLaunches
			}
			return nil
		}
		judged(t, captured(t, recaptured), benchmarkrecord.PairedServingFail, "the steps after its captures replay them")
	})
	t.Run("uncaptured decode steps", func(t *testing.T) {
		// A forced token that is not the arm's own pick had decoded without greedy feedback, its step run once and
		// uncaptured, as the 4096-token decodes of 7cad2def9's record did: two launches over seven steps.
		uncaptured := newFakePairedLoad()
		uncaptured.change = func(_ int, path inference.ProjectionPath, measured *inference.MeasuredPass) error {
			if path == inference.ExactProjections {
				measured.GraphLaunches = measured.GraphLaunches - 1
			}
			return nil
		}
		judged(t, captured(t, uncaptured), benchmarkrecord.PairedServingFail, "where each step launches one")
	})
	t.Run("a shorter context", func(t *testing.T) {
		shorter := newFakePairedLoad()
		shorter.contexts[inference.ExactProjections] = 32768
		judged(t, captured(t, shorter), benchmarkrecord.PairedServingFail, "usable-context")
	})
	t.Run("relabelled arms", func(t *testing.T) {
		swapped := *changedPaired(record, func(record *benchmarkrecord.PairedServingRecord) {
			record.Control, record.Candidate = record.Candidate, record.Control
			for index := range record.Prompts {
				for _, turns := range [][]benchmarkrecord.PairedServingTurn{record.Prompts[index].Warmups, record.Prompts[index].Rounds} {
					for turn := range turns {
						turns[turn].Control, turns[turn].Candidate = turns[turn].Candidate, turns[turn].Control
					}
				}
			}
		})
		judged(t, swapped, benchmarkrecord.PairedServingInconclusive, "the control ran")
		reordered := *changedPaired(record, func(record *benchmarkrecord.PairedServingRecord) {
			turn := &record.Prompts[1].Rounds[0]
			turn.Control, turn.Candidate = turn.Candidate, turn.Control
		})
		judged(t, reordered, benchmarkrecord.PairedServingInconclusive, "protocol's order")
	})
	t.Run("another machine", func(t *testing.T) {
		elsewhere := record
		elsewhere.Environment.Host += "-elsewhere"
		elsewhere.Environment = testcheck.Must(runrecord.NewEnvironment(elsewhere.Environment))(t)
		judged(t, elsewhere, benchmarkrecord.PairedServingInconclusive, "not on this machine")
	})
	refused := func(t *testing.T, data []byte, reason string) {
		t.Helper()
		store, protocolPath, recordPath := measuredPairedStore(t, protocol, nil)
		testcheck.NoError(t, os.WriteFile(recordPath, data, 0o644))
		if _, err := recordPaired(t.Context(), protocolPath, recordPath, store, surface); err == nil || !strings.Contains(err.Error(), reason) {
			t.Fatalf("committing the record = %v, want a refusal naming %q", err, reason)
		}
	}
	measured := func(t *testing.T, record benchmarkrecord.PairedServingRecord) []byte {
		t.Helper()
		record.Protocol = testcheck.Must(protocol.ID())(t)
		return testcheck.Must(json.Marshal(record))(t)
	}
	t.Run("no device libraries", func(t *testing.T) {
		bare := record
		bare.Environment.Libraries = devicelibraries.Libraries{}
		refused(t, measured(t, bare), "device libraries")
	})
	t.Run("another card", func(t *testing.T) {
		moved := record
		moved.Load.Device = "GPU-another-card"
		refused(t, measured(t, moved), "card it ran on")
	})
	t.Run("legacy evidence", func(t *testing.T) {
		var legacy map[string]any
		testcheck.NoError(t, json.Unmarshal(measured(t, record), &legacy))
		delete(legacy, "load")
		legacy["environment"] = record.Environment.ID.String()
		refused(t, testcheck.Must(json.Marshal(legacy))(t), "paired serving record")
	})
	t.Run("unmatched prompts", func(t *testing.T) {
		other := inputs
		other.Prompts = slices.Clone(inputs.Prompts)
		other.Prompts[1] = slices.Concat(other.Prompts[1][1:], other.Prompts[1][:1])
		untouched := newFakePairedLoad()
		if _, err := captureFake(t.Context(), untouched, other); err == nil || len(untouched.log) != 0 {
			t.Fatalf("a capture of prompts the protocol does not freeze = %v after %d passes, want a refusal before any", err, len(untouched.log))
		}
		incumbent := inputs
		incumbent.Served = inference.NativeProjections
		if _, err := captureFake(t.Context(), untouched, incumbent); err == nil || len(untouched.log) != 0 {
			t.Fatalf("a capture of a tree serving the control's projections = %v, want a refusal before any pass", err)
		}
	})
}

// TestPairedEvidencePreservesEarlierCandidates commits two candidates' records of one protocol to one store, their
// controls unchanged: an earlier tree's, whose first output at its shortest prompt lost 10 ms in every round, and a
// later tree's, which held every bound. Each tree's verdict stays its own, the earlier failing and the later passing,
// and the earlier record stays in the store beside the later. The earlier record committed again is answered as the
// one committed, the store unchanged; other readings at its inputs are refused.
func TestPairedEvidencePreservesEarlierCandidates(t *testing.T) {
	earlierSurface, laterSurface := strings.Repeat("e0", sha256.Size), strings.Repeat("1a", sha256.Size)
	protocol, earlierInputs := pairedCaptureCase(t, earlierSurface)
	_, laterInputs := pairedCaptureCase(t, laterSurface)
	slower := newFakePairedLoad()
	slower.change = func(pass int, path inference.ProjectionPath, measured *inference.MeasuredPass) error {
		if path == inference.ExactProjections && pass < 2*(protocol.Warmups+protocol.Rounds) {
			measured.FirstOutput += 10 * time.Millisecond
		}
		return nil
	}
	earlier := testcheck.Must(captureFake(t.Context(), slower, earlierInputs))(t)
	later := testcheck.Must(captureFake(t.Context(), newFakePairedLoad(), laterInputs))(t)

	root := t.TempDir()
	store := overgodbtest.Create(t, filepath.Join(root, "store"))
	testcheck.Must(artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "checkpoint", Artifacts: []artifact.Descriptor{{ID: protocol.Model}}}))(t)
	protocolPath := filepath.Join(root, "protocol.json")
	testcheck.NoError(t, os.WriteFile(protocolPath, testcheck.Must(json.Marshal(protocol))(t), 0o644))
	commit := func(record benchmarkrecord.PairedServingRecord, surface string) (benchmarkrecord.PairedServingRecord, error) {
		path := filepath.Join(t.TempDir(), "record.json")
		testcheck.NoError(t, os.WriteFile(path, testcheck.Must(json.Marshal(record))(t), 0o644))
		return recordPaired(t.Context(), protocolPath, path, store, surface)
	}
	committed := testcheck.Must(commit(earlier, earlierSurface))(t)
	testcheck.Must(commit(later, laterSurface))(t)
	host := testcheck.Must(runrecord.ThisMachine())(t).Host
	for surface, want := range map[string]benchmarkrecord.PairedServingOutcome{earlierSurface: benchmarkrecord.PairedServingFail, laterSurface: benchmarkrecord.PairedServingPass} {
		if got := testcheck.Must(checkPaired(t.Context(), protocolPath, store, surface, host))(t); got.Outcome != want {
			t.Fatalf("the tree %s… = %s (%q), want %s", surface[:8], got.Outcome, got.Reasons, want)
		}
	}
	if _, found, err := store.Artifact(t.Context(), committed.ID); err != nil || !found {
		t.Fatalf("the earlier record %s after the later commit: found %t, %v", committed.ID, found, err)
	}
	head, _ := store.Head()
	if again, err := commit(earlier, earlierSurface); err != nil || again.ID != committed.ID {
		t.Fatalf("the earlier record committed again = %s, %v, want %s as committed", again.ID, err, committed.ID)
	}
	if after, _ := store.Head(); after != head {
		t.Fatalf("committing the same record again moved the store from %s to %s", head, after)
	}
	remeasured := *changedPaired(earlier, func(record *benchmarkrecord.PairedServingRecord) {
		record.Prompts[0].Rounds[0].Candidate.FirstOutputMilliseconds -= 10
	})
	if _, err := commit(remeasured, earlierSurface); err == nil || !strings.Contains(err.Error(), "other readings") {
		t.Fatalf("other readings at the earlier record's inputs = %v, want a refusal", err)
	}
}

// calibratingPairedCase is pairedCaptureCase's protocol as a measured-rounds/2 protocol whose calibration is not yet
// recorded, written as its file holds it - a loss limit of 0.02 of the control's throughput and of 0.01 of its first
// output at each prompt, frozen at 0.95 confidence and 0.8 power before a calibration of 8 rounds - and the inputs a
// capture of it binds, beside a store of its own holding the checkpoint.
func calibratingPairedCase(t *testing.T, surface string) (string, pairedInputs, *overgodb.Store) {
	t.Helper()
	protocol, inputs := pairedCaptureCase(t, surface)
	var fields map[string]any
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(protocol))(t), &fields))
	sources := fields["sources"].(map[string]any)
	delete(fields, "rounds")
	delete(sources, "rounds")
	fields["rule"] = map[string]any{"version": "measured-rounds/2", "metrics": []string{"first-output", "throughput", "peak-device-memory", "usable-context"},
		"margin": "throughput-loss-limit", "stop": "calibrated-rounds"}
	fields["losses"], fields["confidence"], fields["power"], fields["calibration"] = []float64{0.02, 0.02, 0.02}, 0.95, 0.8, map[string]any{"rounds": 8}
	fields["first_output_losses"] = []float64{0.01, 0.01, 0.01}
	sources["rule"], sources["losses"], sources["confidence"], sources["power"], sources["calibration"] = "measured-rounds/2", "a fiftieth", "the test's confidence", "the test's power", "eight rounds"
	sources["first_output_losses"] = "a hundredth"
	root := t.TempDir()
	store := overgodbtest.Create(t, filepath.Join(root, "store"))
	testcheck.Must(artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "checkpoint", Artifacts: []artifact.Descriptor{{ID: protocol.Model}}}))(t)
	protocolPath := filepath.Join(root, "protocol.json")
	testcheck.NoError(t, os.WriteFile(protocolPath, testcheck.Must(json.Marshal(fields))(t), 0o644))
	inputs.Protocol = testcheck.Must(readPairedProtocol(protocolPath))(t)
	return protocolPath, inputs, store
}

// TestPairedCalibrationIsRecordedIntoItsProtocol runs benchmark -measure-paired's producer (capturePaired) on a fake
// load under a measured-rounds/2 protocol whose calibration is not yet recorded, written as its file holds it: a loss
// limit of 0.02 of the control's throughput at each prompt, frozen at 0.95 confidence and 0.8 power before a
// calibration of 8 rounds. What it measures is that calibration, under the protocol as frozen before it, the file's: the
// control in both arms, every pass on the native path though the tree serves exact projections, one warmup and 8 rounds a prompt
// in the protocol's order, its decodes a millisecond or two slower from pass to pass. benchmark -record-paired commits
// it and writes it into the protocol file: the record, the control's mean throughput and the paired spread within each
// order at each prompt, and the rounds those size, balanced between the orders, each with its source, in a protocol
// that reads back. The candidate measured under that file, for its rounds, passes benchmark -check-paired's judgement.
// The calibration recorded again, into a file that now freezes it, is refused. The command itself, run in this
// checkout, refuses the protocol before reading any store while its limits, confidence, power and calibration rounds
// are not the owner's recorded answers: sources that cite no decided number, a landing whose answer
// (gemma-throughput-qualification at 86be5a6fb) states none of them, or a landing other than the one that recorded the
// answer.
func TestPairedCalibrationIsRecordedIntoItsProtocol(t *testing.T) {
	surface := strings.Repeat("cd", sha256.Size)
	protocolPath, inputs, store := calibratingPairedCase(t, surface)
	recordPath := filepath.Join(filepath.Dir(protocolPath), "calibration.json")
	design := testcheck.Must(inputs.Protocol.ID())(t)

	load := newFakePairedLoad()
	load.change = func(pass int, _ inference.ProjectionPath, measured *inference.MeasuredPass) error {
		measured.Decode += time.Duration(pass%3) * time.Millisecond
		return nil
	}
	calibration := testcheck.Must(captureFake(t.Context(), load, inputs))(t)
	native := func(entry string) bool { return strings.HasPrefix(entry, inference.NativeProjections.String()+"@") }
	if calibration.Candidate != calibration.Control || calibration.Control.Projections != inference.NativeProjections.String() || calibration.Protocol != design ||
		!slices.ContainsFunc(load.log, native) || slices.ContainsFunc(load.log, func(entry string) bool { return !native(entry) }) {
		t.Fatalf("the calibration ran %+v against %+v under %s, passes %q, want the control in both arms on the native path under the protocol before it", calibration.Control, calibration.Candidate, calibration.Protocol, load.log)
	}
	for _, prompt := range calibration.Prompts {
		if len(prompt.Warmups) != 1 || len(prompt.Rounds) != 8 {
			t.Fatalf("the calibration holds %d warmups and %d rounds of the %d-token prompt, want 1 and 8", len(prompt.Warmups), len(prompt.Rounds), prompt.Tokens)
		}
	}
	testcheck.NoError(t, os.WriteFile(recordPath, testcheck.Must(json.Marshal(calibration))(t), 0o644))
	committed := testcheck.Must(recordPaired(t.Context(), protocolPath, recordPath, store, surface))(t)
	var written struct {
		Rounds      int `json:"rounds"`
		Calibration struct {
			Rounds     int       `json:"rounds"`
			Record     string    `json:"record"`
			Means      []float64 `json:"means"`
			Deviations []float64 `json:"deviations"`
		} `json:"calibration"`
		Sources map[string]string `json:"sources"`
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(protocolPath))(t), &written))
	recorded := written.Calibration
	if recorded.Record != committed.ID.String() || recorded.Rounds != 8 || len(recorded.Means) != 3 || len(recorded.Deviations) != 3 ||
		slices.Contains(recorded.Deviations, 0) || written.Rounds < 4 || written.Rounds%2 != 0 ||
		!strings.Contains(written.Sources["calibration"], committed.ID.String()) || !strings.Contains(written.Sources["rounds"], committed.ID.String()) {
		t.Fatalf("the protocol file after the calibration's commit holds rounds %d, calibration %+v and sources %q, want the record %s, a mean and a spread at each prompt, and balanced rounds, each sourced", written.Rounds, recorded, written.Sources, committed.ID)
	}
	calibrated := testcheck.Must(readPairedProtocol(protocolPath))(t)
	if _, err := recordPaired(t.Context(), protocolPath, recordPath, store, surface); err == nil {
		t.Fatalf("the calibration recorded again into the protocol that freezes it was committed, want a refusal")
	}

	inputs.Protocol = calibrated
	candidate := testcheck.Must(captureFake(t.Context(), newFakePairedLoad(), inputs))(t)
	if candidate.Candidate.Projections != inference.ExactProjections.String() || len(candidate.Prompts[0].Rounds) != written.Rounds {
		t.Fatalf("the candidate ran on %s for %d rounds, want the served exact projections for the protocol's %d", candidate.Candidate.Projections, len(candidate.Prompts[0].Rounds), written.Rounds)
	}
	candidatePath := filepath.Join(filepath.Dir(protocolPath), "candidate.json")
	testcheck.NoError(t, os.WriteFile(candidatePath, testcheck.Must(json.Marshal(candidate))(t), 0o644))
	testcheck.Must(recordPaired(t.Context(), protocolPath, candidatePath, store, surface))(t)
	if verdict := testcheck.Must(checkPaired(t.Context(), protocolPath, store, surface, testcheck.Must(runrecord.ThisMachine())(t).Host))(t); verdict.Outcome != benchmarkrecord.PairedServingPass {
		t.Fatalf("the candidate under its calibrated protocol = %s (%q), want a pass", verdict.Outcome, verdict.Reasons)
	}
	// cited is the calibrated protocol file with each decided number's source source, as a file.
	cited := func(source string) string {
		var fields map[string]any
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(protocolPath))(t), &fields))
		for _, name := range []string{"losses", "first_output_losses", "confidence", "power", "calibration"} {
			fields["sources"].(map[string]any)[name] = source
		}
		path := filepath.Join(t.TempDir(), "protocol.json")
		testcheck.NoError(t, os.WriteFile(path, testcheck.Must(json.Marshal(fields))(t), 0o644))
		return path
	}
	for source, reason := range map[string]string{
		"the test's own": "cites no decided number",
		"decided gemma-throughput-qualification at 86be5a6fb": "freezes 0.95, which decision gemma-throughput-qualification's answer",
		"decided gemma-throughput-qualification at 2f51df109": "not at 86be5a6fb858, the landing that recorded its answer",
	} {
		if _, err := commandOutput(t, "-check-paired", cited(source)); err == nil || !strings.Contains(err.Error(), reason) {
			t.Errorf("benchmark -check-paired of the protocol whose decided numbers cite %q = %v, want a refusal naming %q", source, err, reason)
		}
	}
}

// turnRefused is a machine whose measurement turn never comes: its Measuring answers why and runs nothing.
type turnRefused struct{ *fakePairedLoad }

// Measuring answers that the turn never came, running nothing.
func (turnRefused) Measuring(context.Context, io.Writer, func() error) (landing.Reading, error) {
	return landing.Reading{}, errors.New("the turn never came")
}

// TestAPairedMeasurementTakesTheMachineBeforeTheCard holds a paired measurement, a calibration as a comparison, to the
// order the lanes take the machine and the card (restoration-trials/quiet-machine): its one measurement turn is taken
// before the load opens, which takes the card, and given up after the load closes, whether the capture passed, the
// capture refused the load, or the open failed; a turn that never comes opens no load. A Gemma calibration had opened
// its load first and held the card while it waited for the machine, which a CUDA lane's test held while it waited for
// the card.
func TestAPairedMeasurementTakesTheMachineBeforeTheCard(t *testing.T) {
	surface := strings.Repeat("d4", sha256.Size)
	_, inputs := pairedCaptureCase(t, surface)
	for _, capture := range []struct {
		name    string
		inputs  func() pairedInputs
		refused string
	}{
		{name: "a comparison", inputs: func() pairedInputs { return inputs }},
		{name: "a calibration", inputs: func() pairedInputs {
			_, calibrating, _ := calibratingPairedCase(t, strings.Repeat("e5", sha256.Size))
			return calibrating
		}},
		{name: "a refused load", refused: "control's", inputs: func() pairedInputs {
			incumbent := inputs
			incumbent.Served = inference.NativeProjections
			return incumbent
		}},
	} {
		t.Run(capture.name, func(t *testing.T) {
			load := newFakePairedLoad()
			_, err := captureFake(t.Context(), load, capture.inputs())
			if capture.refused == "" {
				testcheck.NoError(t, err)
			} else if err == nil || !strings.Contains(err.Error(), capture.refused) {
				t.Fatalf("the capture = %v, want it refused naming %q", err, capture.refused)
			}
			if load.turns != 1 || load.opened != 1 || load.closed != 1 || load.openedOutside != 0 || load.closedOutside != 0 || load.held {
				t.Fatalf("the capture took %d turns, opened its load %d times (%d outside the turn) and closed it %d times (%d outside), holding the turn after: %t; want one turn holding the one open and close",
					load.turns, load.opened, load.openedOutside, load.closed, load.closedOutside, load.held)
			}
		})
	}
	t.Run("a failed open", func(t *testing.T) {
		load := newFakePairedLoad()
		failed := func(context.Context) (pairedLoad, pairedInputs, func() error, error) {
			load.opened++
			return nil, pairedInputs{}, nil, errors.New("the card is gone")
		}
		if _, err := capturePaired(t.Context(), load, failed, io.Discard); err == nil || !strings.Contains(err.Error(), "the card is gone") || load.turns != 1 || load.held || len(load.log) != 0 {
			t.Fatalf("a capture whose open failed = %v after %d turns, holding the turn after: %t, %d passes; want the open's error, one turn given up and no pass", err, load.turns, load.held, len(load.log))
		}
	})
	t.Run("a turn that never comes", func(t *testing.T) {
		load := newFakePairedLoad()
		if _, err := capturePaired(t.Context(), turnRefused{load}, load.opening(inputs), io.Discard); err == nil || load.opened != 0 || len(load.log) != 0 {
			t.Fatalf("a capture whose turn never came = %v after %d opens and %d passes; want why, and no load opened", err, load.opened, len(load.log))
		}
	})
}

// TestAPairedMeasurementHoldsTheMachinesTurn runs benchmark -measure-paired's producer (capturePaired) on a fake load
// that is its own machine (pairedMachine), under the protocol of one warmup and five rounds at the 5-, 9- and 13-token
// prompts. The whole measurement holds the machine's measurement turn, once: every pass of every prompt runs inside it,
// so the lanes' tests and the landings wait for it to end, and the machine is read for work beside it as each pass
// starts and as it ends. A test that ran beside the first warmup alone is named on that pass and judges nothing: the
// record passes benchmark -check-paired. A test that ran beside the second round of the 9-token prompt is named on both
// of that round's passes and on no other; the round is kept apart from every bound, whose rounds are the four left,
// and the record is short of a pass, its clean rounds fewer than the protocol's five, whatever they read. A control-only
// calibration a test ran beside is refused at its commit, its clean rounds fewer than the eight it sizes the protocol
// from.
func TestAPairedMeasurementHoldsTheMachinesTurn(t *testing.T) {
	const beside = "evaluate.test"
	// readsBefore is how many times the machine is read before the pass at index of the prompt at index, each prompt
	// taking passes passes of two arms, each arm's pass read before it and after it: the pass's four readings follow.
	readsBefore := func(prompt, pass, passes int) int { return 4 * (prompt*passes + pass) }
	// within is work beside the readings from from through through, counted from one.
	within := func(from, through int) func(read int) []string {
		return func(read int) []string {
			if read >= from && read <= through {
				return []string{beside}
			}
			return nil
		}
	}
	// marked is a pass by its prompt, its place among the prompt's passes and its arm, the control 0.
	type marked struct{ prompt, pass, arm int }
	host := testcheck.Must(runrecord.ThisMachine())(t).Host
	// measured captures the protocol at surface on a load whose machine runs beside where work does, commits the
	// record as benchmark -record-paired does and judges it as -check-paired does, and answers the load, the record's
	// JSON readings by prompt, round and arm, and the verdict.
	measured := func(t *testing.T, surface string, work func(read int) []string) (*fakePairedLoad, [][][2]map[string]any, benchmarkrecord.PairedServingVerdict) {
		t.Helper()
		protocol, inputs := pairedCaptureCase(t, surface)
		load := newFakePairedLoad()
		load.beside = work
		record := testcheck.Must(captureFake(t.Context(), load, inputs))(t)
		var readings struct {
			Prompts []struct {
				Warmups []map[string]map[string]any `json:"warmups"`
				Rounds  []map[string]map[string]any `json:"rounds"`
			} `json:"prompts"`
		}
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(record))(t), &readings))
		var turns [][][2]map[string]any
		for _, prompt := range readings.Prompts {
			var passes [][2]map[string]any
			for _, turn := range slices.Concat(prompt.Warmups, prompt.Rounds) {
				passes = append(passes, [2]map[string]any{turn["control"], turn["candidate"]})
			}
			turns = append(turns, passes)
		}
		store, protocolPath, recordPath := measuredPairedStore(t, protocol, &record)
		testcheck.Must(recordPaired(t.Context(), protocolPath, recordPath, store, surface))(t)
		return load, turns, testcheck.Must(checkPaired(t.Context(), protocolPath, store, surface, host))(t)
	}
	// named is the work the readings name beside each pass, by prompt, pass and arm, the control first.
	named := func(turns [][][2]map[string]any) map[marked]any {
		found := map[marked]any{}
		for prompt, passes := range turns {
			for pass, readings := range passes {
				for arm, reading := range readings {
					if work, held := reading["competing"]; held {
						found[marked{prompt, pass, arm}] = work
					}
				}
			}
		}
		return found
	}

	// The first warmup's first arm, the control in an even pass.
	warmup := marked{0, 0, 0}
	load, turns, verdict := measured(t, strings.Repeat("a1", sha256.Size), within(1, 1))
	if load.turns != 1 || load.outside != 0 || load.reads != 2*len(load.log) || len(load.log) != 2*3*(1+5) {
		t.Fatalf("the measurement took %d turns of its machine, measured %d of its %d passes outside one and read the machine %d times, want one turn holding every pass, read before and after each",
			load.turns, load.outside, len(load.log), load.reads)
	}
	if found := named(turns); !reflect.DeepEqual(found, map[marked]any{warmup: []any{beside}}) || verdict.Outcome != benchmarkrecord.PairedServingPass {
		t.Fatalf("a test beside the first warmup is named on %v, and the record judges %s (%q), want that pass alone and a pass", found, verdict.Outcome, verdict.Reasons)
	}

	round := []marked{{1, 2, 0}, {1, 2, 1}}
	from := readsBefore(1, 2, 1+5)
	_, turns, verdict = measured(t, strings.Repeat("b2", sha256.Size), within(from+1, from+4))
	if found := named(turns); !reflect.DeepEqual(found, map[marked]any{round[0]: []any{beside}, round[1]: []any{beside}}) {
		t.Fatalf("a test beside the 9-token prompt's second round is named on %v, want both of that round's passes and no other", found)
	}
	reasons := strings.Join(verdict.Reasons, "; ")
	if verdict.Outcome != benchmarkrecord.PairedServingInconclusive || !strings.Contains(reasons, "rounds [1] of the 9-token prompt ran beside other work ("+beside+")") ||
		!strings.Contains(reasons, "the 4 clean rounds left are fewer than the protocol's 5") {
		t.Fatalf("the record with a contended round judges %s (%q), want it short, naming the round, the work and its clean rounds", verdict.Outcome, verdict.Reasons)
	}
	for _, bound := range verdict.Bounds {
		if bound.Tokens == 9 && len(bound.Harms) != 4 || bound.Tokens != 9 && bound.Tokens != 0 && len(bound.Harms) != 5 {
			t.Errorf("the bound %s at %d tokens reads %d rounds, want the contended round kept apart at 9 tokens alone", bound.Metric, bound.Tokens, len(bound.Harms))
		}
	}

	protocolPath, inputs, store := calibratingPairedCase(t, strings.Repeat("c3", sha256.Size))
	busy := newFakePairedLoad()
	from = readsBefore(2, 4, 1+8)
	busy.beside = within(from+1, from+4)
	calibration := testcheck.Must(captureFake(t.Context(), busy, inputs))(t)
	recordPath := filepath.Join(t.TempDir(), "calibration.json")
	testcheck.NoError(t, os.WriteFile(recordPath, testcheck.Must(json.Marshal(calibration))(t), 0o644))
	if _, err := recordPaired(t.Context(), protocolPath, recordPath, store, inputs.Surface); err == nil ||
		!strings.Contains(err.Error(), "rounds [3] of the 13-token prompt ran beside other work ("+beside+"), leaving 7 clean of the 8") {
		t.Fatalf("committing a calibration a test ran beside = %v, want a refusal naming the round, the work and its clean rounds", err)
	}
}

// TestPairedCaptureSummarizesMeasuredWork compares the capture with its
// offline replay. Warmups, contention and failure have distinct effects.
func TestPairedCaptureSummarizesMeasuredWork(t *testing.T) {
	surface := strings.Repeat("ab", sha256.Size)
	protocol, inputs := pairedCaptureCase(t, surface)
	load := newFakePairedLoad()
	load.sameDecode = true
	load.beside = func(read int) []string {
		if read == 5 {
			return []string{"compile"}
		}
		return nil
	}
	load.change = func(pass int, path inference.ProjectionPath, measured *inference.MeasuredPass) error {
		if pass == 4 || pass >= 24 {
			return errors.New("device unavailable")
		}
		if path == inference.ExactProjections && pass < 12 {
			measured.FirstOutput = 60 * time.Millisecond
			if pass < 6 {
				measured.Selected[0] = 9
			} else {
				measured.Selected[2] = 8
			}
		}
		return nil
	}
	var progress strings.Builder
	record := testcheck.Must(capturePaired(t.Context(), load, load.opening(inputs), &progress))(t)
	store, config, path := measuredPairedStore(t, protocol, &record)
	written := testcheck.Must(recordPaired(t.Context(), config, path, store, surface))(t)
	replay := testcheck.Must(replayPaired(t.Context(), config, written.ID.String(), store))(t)
	var wire struct {
		Summaries []struct {
			Tokens, Warmups, Rounds, Contended, Failed, Measured, Picks, Differences int
			First                                                                    *int `json:"first_difference"`
			Control                                                                  *struct {
				Kernels *uint64 `json:"kernel_launches"`
				Graphs  uint64  `json:"graph_launches"`
			}
			Metrics map[string]struct {
				Control, Candidate, Delta float64
				Better, Worse             int
			}
		}
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(replay))(t), &wire))
	if len(wire.Summaries) != len(protocol.Prompts) || strings.Count(progress.String(), "measure-paired: summary ") != len(protocol.Prompts) {
		t.Fatalf("missing paired summaries: %+v", wire.Summaries)
	}
	first, same, failed := wire.Summaries[0], wire.Summaries[1], wire.Summaries[2]
	if first.Tokens != 5 || first.Warmups != 1 || first.Rounds != 5 || first.Contended != 1 || first.Failed != 1 || first.Measured != 3 ||
		first.Picks != 12 || first.Differences != 3 || first.First == nil || *first.First != 2 || first.Control == nil || first.Control.Graphs != 9 || first.Control.Kernels == nil || *first.Control.Kernels != 0 {
		t.Fatalf("wrong clean rounds: %+v", first)
	}
	if m := first.Metrics["first-output"]; m.Control != 80 || m.Candidate != 60 || m.Delta != -20 || m.Better != 3 || m.Worse != 0 || len(first.Metrics) != 3 {
		t.Fatalf("wrong paired timing: %+v", first.Metrics)
	}
	if same.Measured != 5 || same.Picks != 20 || same.Differences != 0 || same.First != nil ||
		failed.Measured != 0 || failed.Failed != 5 || failed.Picks != 0 || failed.First != nil || failed.Control != nil || len(failed.Metrics) != 0 {
		t.Fatalf("agreement or missing evidence misreported: %+v", wire.Summaries)
	}
	data := string(testcheck.Must(os.ReadFile(path))(t))
	for _, field := range []string{`"kernel_launches":0,`, `"graph_updates":0,`, `"compute_stream_synchronizations":0`} {
		partial := strings.Replace(data, field, strings.Replace(field, "0", "null", 1), 1)
		testcheck.NoError(t, os.WriteFile(path, []byte(partial), 0600))
		if _, err := recordPaired(t.Context(), config, path, store, surface); err == nil || !strings.Contains(err.Error(), "incomplete decode counters") {
			t.Fatalf("partial counters for %s: %v", field, err)
		}
	}
}
