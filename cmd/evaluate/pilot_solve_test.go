package main

import (
	"bytes"
	"context"
	"flag"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/pilot"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestPilotSolveRequiresFrozenCaptures checks that a host replay cannot launch a new capture or publish a release.
func TestPilotSolveRequiresFrozenCaptures(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	// An incomplete pair cannot define a trial budget. Reject it before opening the release.
	dir := t.TempDir()
	testcheck.WriteTextFile(t, dir, "one.json", `{"captures":[{"attempts":1}]}`)
	if err := runEvaluationCommand("-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native",
		"-pilot-baseline", "baseline", "-pilot-donor", "donor", "-solve-pilots", filepath.Join(dir, "one.json")); err == nil || !strings.Contains(err.Error(), "capture pair") {
		t.Fatalf("incomplete capture pair reached release work: %v", err)
	}
	for _, extra := range [][]string{nil, {"-condition-pilots", "pool"}, {"-publish-release"}} {
		args := []string{"-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "baseline", "-solve-pilots", "receipt.json"}
		if len(extra) > 0 {
			args = append(args, "-pilot-donor", "donor")
			args = append(args, extra...)
		}
		if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "-solve-pilots") {
			t.Fatalf("invalid solve reached release or device work: %v", err)
		}
	}
}

// TestPilotConditioningRequiresAStoredPool checks the replay path before opening the models.
func TestPilotConditioningRequiresAStoredPool(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	args := []string{"-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "baseline", "-pilot-donor", "donor", "-condition-pilots", "unrecorded"}
	if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "pool input") {
		t.Fatalf("an unbound request reached the release: %v", err)
	}
	for _, other := range []string{"-compile-pilots", "-solve-pilots"} {
		if err := runEvaluationCommand(append(args, other, "extra")...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("allowed conditioning beside %s: %v", other, err)
		}
	}
}

// TestPilotJudgeChecksEveryProducer rejects incomplete draw receipts before loading any weights.
func TestPilotJudgeChecksEveryProducer(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	dir := t.TempDir()
	testcheck.WriteTextFile(t, dir, "draws.json", `{"draws":[{"arm":"native"}]}`)
	args := []string{"-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "baseline", "-pilot-donor", "donor", "-judge-pilot-calibration", filepath.Join(dir, "draws.json"), "-judge", "judge", "-projector", "projector"}
	if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "draw receipts") {
		t.Fatalf("incomplete producers reached the release: %v", err)
	}
	for _, other := range []string{"-judge-pilots", "-solve-pilots", "-condition-pilots", "-draw-pilot-calibration"} {
		if err := runEvaluationCommand(append(args, other, "extra")...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("allowed judging beside %s: %v", other, err)
		}
	}
}

type pilotImageReader struct {
	artifact.Reader
	image artifact.ID
	raw   []byte
}

func (r *pilotImageReader) OpenContent(_ context.Context, id artifact.ID) (artifact.Descriptor, io.Reader, bool, error) {
	return artifact.Descriptor{ID: r.image, MediaType: "image/png", Schema: "image", Size: uint64(len(r.raw))}, bytes.NewReader(r.raw), id == r.image, nil
}

// TestPilotMediaUsesTheBoundOutput checks the bytes consumed by the judge on every read.
func TestPilotMediaUsesTheBoundOutput(t *testing.T) {
	t.Parallel()
	reader := &pilotImageReader{raw: []byte("one immutable payload")}
	reader.image = testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, reader.raw))(t)
	want := evaluation.MediaInput{Content: reader.image, Producer: testutil.ArtifactID(t, artifact.KindRun, "producer"), Request: testutil.ArtifactID(t, artifact.KindFile, "request"), Decode: evaluation.MediaDecode{Format: "image"}}
	key := want.Producer.DigestHex()
	j := judgedRuntime{store: reader}
	j.mediaFiles = &mediaFiles{files: map[string]boundMedia{"run:" + key: {input: want}}}
	input := testcheck.Must(j.ResolveMedia(t.Context(), evaluation.MediaImage, key))(t)
	ref := testcheck.Must(input.Reference())(t)
	if input != want || !bytes.Equal(testcheck.Must(j.mediaFiles.read(ref))(t), reader.raw) {
		t.Fatal("lost producer or input")
	}
	reader.raw = []byte("a different picture")
	if _, err := j.mediaFiles.read(ref); err == nil {
		t.Fatal("accepted changed media")
	}
	if _, err := j.ResolveMedia(t.Context(), evaluation.MediaImage, "unknown"); err == nil {
		t.Fatal("accepted an unbound name")
	}
}

// TestPilotSearchRequiresRecordedJudgments keeps offline replay separate from a live judge.
func TestPilotSearchRequiresRecordedJudgments(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	dir := t.TempDir()
	testcheck.WriteTextFile(t, dir, "judgments.json", `{"arms":[{"arm":"native"}]}`)
	args := []string{"-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "baseline", "-pilot-donor", "donor", "-search-pilots", filepath.Join(dir, "judgments.json")}
	for _, extra := range [][]string{nil, {"-judge-pilots", "draws", "-judge", "model"}, {"-draw-pilot-calibration", "calibration"}, {"-judge-pilots", "draws", "-projector", "file"}} {
		if err := runEvaluationCommand(append(args, extra...)...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("incomplete or live search request reached release: %v", err)
		}
	}
	if err := runEvaluationCommand(append(args, "-judge-pilots", "draws")...); err == nil || !strings.Contains(err.Error(), "recorded judgments") {
		t.Fatalf("search accepted an incomplete judgment panel: %v", err)
	}
}

// TestPilotComparisonRequiresFrozenSearch rejects unfrozen choices without reading the release.
func TestPilotComparisonRequiresFrozenSearch(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	args := []string{"-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "baseline", "-pilot-donor", "donor", "-compare-pilots", "ridge"}
	if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "frozen search receipt") {
		t.Fatalf("comparison took a chosen name instead of a frozen pass: %v", err)
	}
	for _, key := range []string{"-draw-pilot-calibration", "-judge-pilots", "-search-pilots", "-solve-pilots"} {
		if err := runEvaluationCommand(append(args, key, "other")...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("comparison also accepted %s: %v", key, err)
		}
	}
}

// TestPilotComparisonSeparatesDrawingAndJudging prevents live judging on the decoder's device environment.
func TestPilotComparisonSeparatesDrawingAndJudging(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	flags := []string{"-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "baseline", "-pilot-donor", "donor"}
	for key, want := range map[string]string{"-replay-pilot-calibration": "evaluate: expected a calibration receipt", "-prepare-pilot-calibration": "evaluate: expected a frozen search or original calibration receipt", "-draw-pilot-calibration": "evaluate: expected a calibration receipt", "-judge-pilot-calibration": "usage: judging a calibration requires -judge and -projector"} {
		if err := runEvaluationCommand(append(flags, key, "ridge")...); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s accepted an unbound name or gave the wrong refusal: %v", key, err)
		}
	}
	if err := runEvaluationCommand(append(flags, "-replay-comparison", "ridge")...); err == nil || !strings.Contains(err.Error(), "comparison receipt") {
		t.Fatalf("replaying needs a comparison receipt: %v", err)
	}
	if err := runEvaluationCommand(append(flags, "-replay-comparison", "receipt", "-judge", "judge", "-projector", "projector")...); err == nil || !strings.Contains(err.Error(), "usage:") {
		t.Fatalf("allowed a live judge during replay: %v", err)
	}
	if err := runEvaluationCommand(append(flags, "-compile-pilots", "ridge")...); err == nil || !strings.Contains(err.Error(), "frozen probe receipt") {
		t.Fatalf("fit accepted an arm name as a probe: %v", err)
	}
	if err := runEvaluationCommand(append(flags, "-package-pilots", "ridge")...); err == nil || !strings.Contains(err.Error(), "frozen weight fit receipt") {
		t.Fatalf("package accepted an arm name as a frozen weight fit: %v", err)
	}
	for _, more := range [][]string{{"-replay-pilot-calibration", "receipt", "-judge", "judge", "-projector", "projector"}, {"-prepare-pilot-calibration", "search", "-draw-pilot-calibration", "calibration"}, {"-draw-pilot-calibration", "calibration", "-judge", "judge", "-projector", "projector"}, {"-package-pilots", "fit", "-compile-pilots", "probe"}, {"-compile-pilots", "probe", "-judge", "model", "-projector", "projection"}, {"-calibrate-pilots", "search", "-compare-pilots", "search"}, {"-calibrate-pilots", "search", "-judge", "model", "-projector", "projection"}} {
		if err := runEvaluationCommand(append(flags, more...)...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("ambiguous comparison accepted %v: %v", more, err)
		}
	}
}

// TestKeyCrossingRefusesAnUnverifiedPanelBeforeCapture checks the evaluation
// entry with a real stored result and no live model or device callbacks.
func TestKeyCrossingRefusesAnUnverifiedPanelBeforeCapture(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	ctx := t.Context()
	result := map[string]any{"draws": map[string]artifact.ID{"projection": testutil.ArtifactID(t, artifact.KindEvidence, "stale")}, "bridge": struct{}{}}
	contract := artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-template-result/v1"}
	body := testcheck.Must(artifact.JSONContent(contract, result))(t)
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "test/stale-panel", Contents: []artifact.Content{body}}))(t)
	env := testcheck.Must(runrecord.CurrentEnvironment("cpu", "go-host"))(t)
	tokenize := func(string) (string, []int, []int, error) {
		t.Fatal("started tokenizing without a verified panel")
		return "", nil, nil, nil
	}
	q := pilot.QualifiedRelease{}
	_, err := q.PrepareTemplateCalibration(ctx, store, roots, "build", env, body.Descriptor.ID, pilotReplayer(store), nil, artifact.ID{}, tokenize, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "key crossing requires frozen rows") {
		t.Fatal("admitted a replacement for the recorded native batch", err)
	}
	_, err = q.PrepareTemplateCalibration(ctx, store, roots, "build", env, body.Descriptor.ID, pilotReplayer(store), nil, artifact.ID{}, nil, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "missing repeated Qwen4 panel") {
		t.Fatal("stale panel not rejected by the crossover check", err)
	}
}

// TestPilotReplayKeepsHeldoutControls holds the command to what the finished pilots leave. Each replay and host check
// still asks for its own frozen receipt, the held-out TIFA selection still takes nothing beside it, and no flag starts
// a draw or a live judgment of a study whose results are recorded: only a calibration is drawn and judged.
func TestPilotReplayKeepsHeldoutControls(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	bound := []string{"-qualify-release", "missing.json", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "baseline"}
	weights := append(slices.Clone(bound), "-check-weight-inputs", "evidence:sha256:"+strings.Repeat("a", 64))
	donor := append(slices.Clone(bound), "-pilot-donor", "donor")
	for _, test := range []struct {
		args []string
		want string
	}{
		{append(slices.Clone(donor), "-replay-comparison", "name"), "frozen comparison receipt"},
		{append(slices.Clone(donor), "-replay-pilot-calibration", "name"), "expected a calibration receipt"},
		{append(slices.Clone(donor), "-calibrate-pilots", "name"), "frozen search receipt"},
		{append(slices.Clone(donor), "-pilot-values", "name"), "frozen pool input"},
		{append(slices.Clone(weights), "-replay-weights", "name"), "weight judgment receipt"},
		{append(slices.Clone(donor), "-judge-pilots", "draws.json"), "-search-pilots reads"},
		{[]string{"-render-tifa", "file", "-heldout-tifa", "prepare", "-replay-comparison", "name"}, "-heldout-tifa prepare"},
	} {
		if err := runEvaluationCommand(test.args...); err == nil || !strings.Contains(err.Error(), test.want) {
			t.Errorf("%v: %v, want a refusal naming %q", test.args[len(test.args)-2:], err, test.want)
		}
	}
	held, args := flag.CommandLine, os.Args
	defer func() { flag.CommandLine, os.Args = held, args }()
	flag.CommandLine, os.Args = flag.NewFlagSet("evaluate", flag.ContinueOnError), []string{"evaluate", "-heldout-tifa", "prepare"}
	if err := run(); err == nil {
		t.Fatal("a selection that names no questions was prepared")
	}
	for _, name := range []string{"draw-pilot-calibration", "judge-pilot-calibration", "replay-pilot-calibration", "replay-comparison", "replay-weights", "heldout-tifa", "weight-panel"} {
		if flag.CommandLine.Lookup(name) == nil {
			t.Errorf("-%s is gone", name)
		}
	}
	for _, name := range []string{"capture-pilots", "recover-pilot-draw", "draw-pilots", "probe-pilots", "judge-probes", "draw-comparison", "judge-comparison", "draw-weights", "judge-weights"} {
		if flag.CommandLine.Lookup(name) != nil {
			t.Errorf("-%s starts work of a finished study", name)
		}
	}
}
