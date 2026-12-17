package main

import (
	"context"
	"errors"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestReleaseRetrievalRejectsStaleVectorsAndReplaysSelectively compares a changed gallery with a cold store.
func TestReleaseRetrievalRejectsStaleVectorsAndReplaysSelectively(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	recipe := testcheck.Must(artifact.IdentifyBytes(artifact.KindRecipe, []byte("retriever")))(t)
	id := func(k artifact.Kind, name string) artifact.ID {
		return testcheck.Must(artifact.IdentifyBytes(k, []byte(name)))(t)
	}
	files := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "overgo/retrieval-files/v1"), map[string]string{"processor": "test"}))(t)
	runtime := evaluation.RetrievalRuntime{Recipe: recipe, Width: 2, Model: id(artifact.KindModel, "model"), Projection: id(artifact.KindRecipe, "tower"), Processor: id(artifact.KindProfile, "processor"), Tokenizer: id(artifact.KindFile, "tokenizer"), Files: files.Descriptor.ID, Policy: id(artifact.KindProfile, "policy"), Kernels: id(artifact.KindFile, "kernels"), Environment: id(artifact.KindEvidence, "environment"), CodeCommit: "0123456789abcdef0123456789abcdef01234567"}
	native := id(artifact.KindEvidence, "native")
	vectors := map[string][]float32{"apple": {1, 0}, "red": {1, 0}, "ocean": {0, 1}, "blue": {0, 1}, "green": {1, 0}}
	embed := func(_ context.Context, in evaluation.RetrievalInput) ([]float32, int, error) {
		if in.Image.Valid() {
			return vectors[in.Image.String()], 1, nil
		}
		if in.Text == "failure" {
			return nil, 0, errors.New("model failed")
		}
		return vectors[in.Text], 1, nil
	}
	newReader := func() *evaluation.ReleaseRetriever {
		store := overgodbtest.Open(t, t.TempDir())
		_, err := store.Commit(ctx, artifact.Batch{Key: "test/recipe", Artifacts: []artifact.Descriptor{{ID: recipe}, {ID: native}, {ID: runtime.Environment}, {ID: runtime.Projection}}})
		testcheck.NoError(t, err)
		return &evaluation.ReleaseRetriever{Store: store, Runtime: runtime, Embed: embed}
	}
	r := newReader()
	pairs := []evaluation.RetrievalPair{{Family: "a", Query: "apple", Text: "red"}, {Family: "b", Query: "ocean", Text: "blue"}}
	rank := func(r *evaluation.ReleaseRetriever) []evaluation.RetrievalResult {
		t.Helper()
		return testcheck.Must(r.Rank(ctx, pairs))(t)
	}
	first := rank(r)
	if r.Calls != 4 || first[0].Rank != 1 || first[1].Rank != 1 {
		t.Fatalf("initial %+v calls %d", first, r.Calls)
	}
	r.Embed = nil
	if !reflect.DeepEqual(rank(r), first) || r.Reused != 4 {
		t.Fatal("replay changed results")
	}
	pairs[1].Text = "green"
	if _, err := r.Rank(ctx, pairs); err == nil {
		t.Fatal("reused a vector under a changed input")
	}
	r.Embed = embed
	selective := rank(r)
	cold := newReader()
	if r.Calls != 5 || !reflect.DeepEqual(selective, rank(cold)) || cold.Calls != 4 || selective[0].Rank != 2 || selective[1].Rank != 2 {
		t.Fatalf("selective %+v calls %d, cold %d", selective, r.Calls, cold.Calls)
	}
	r.Embed = nil
	r.Runtime.Tokenizer = testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("other tokenizer")))(t)
	if _, err := r.Rank(ctx, pairs); err == nil {
		t.Fatal("reused stale tokenizer vectors")
	}
	r.Runtime = runtime
	r.Embed = embed
	for _, bad := range []string{"failure", "missing", "short", "zero", "scale"} {
		vectors["short"] = []float32{1}
		vectors["zero"] = []float32{0, 0}
		vectors["scale"] = []float32{2, 0}
		pairs[1].Text = bad
		if _, err := r.Rank(ctx, pairs); err == nil {
			t.Fatalf("accepted %s", bad)
		}
	}
	pairs[1].Text = "green"
	if !reflect.DeepEqual(rank(r), selective) {
		t.Fatal("failure damaged a prior gallery")
	}
	images := []evaluation.RetrievalPair{{Family: "pair", Query: "left", Image: id(artifact.KindOutput, "left")}, {Family: "pair", Query: "right", Image: id(artifact.KindOutput, "right")}}
	vectors["left"], vectors["right"] = vectors["red"], vectors["blue"]
	vectors[images[0].Image.String()], vectors[images[1].Image.String()] = vectors["left"], vectors["right"]
	report := evaluation.RetrievalReading{Runtime: runtime, Controls: id(artifact.KindProfile, "text"), Slice: id(artifact.KindProfile, "moss"), Native: native, Text: selective, Images: testcheck.Must(r.Rank(ctx, images))(t)}
	saved := testcheck.Must(report.Record(ctx, r.Store, files, evaluation.RetrievalCost{Elapsed: 1, Calls: 8}))(t)
	replayed := testcheck.Must(report.Record(ctx, r.Store, files, evaluation.RetrievalCost{Elapsed: 2, Reused: 8}))(t)
	if replayed != saved || testcheck.Must(runrecord.RequireExactRun(ctx, r.Store, saved))(t).MeasuredNS != 1 {
		t.Fatal("replay rewrote the original retrieval measurement")
	}
	// A stale stage can point to a valid output of another input.
	readStage := func(id artifact.ID) runrecord.StageReceipt {
		content, ok, err := artifact.ReadContent(ctx, r.Store, id)
		if err != nil || !ok {
			t.Fatalf("missing stage %v", err)
		}
		return testcheck.Must(runrecord.ParseStageReceipt(content.Data))(t)
	}
	stage := readStage(selective[0].Query)
	stage.Attempt++
	stage.Outputs = nil
	for _, state := range []runrecord.StageState{runrecord.StageAdmitted, runrecord.StageRunning, runrecord.StageCompleted} {
		stage.State = state
		if state == runrecord.StageCompleted {
			stage.Outputs = readStage(selective[1].Query).Outputs
		}
		stage = testcheck.Must(runrecord.PublishStageReceipt(ctx, r.Store, stage, nil, nil))(t)
	}
	if _, err := r.Rank(ctx, pairs); err == nil {
		t.Fatal("accepted a valid vector computed for another input")
	}
}

// TestMemoryControlsRequireAQualifiedRelease rejects mixing controls with
// publishing, recomputing embeddings or opening the raw candidate panel.
func TestMemoryControlsRequireAQualifiedRelease(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	for _, args := range [][]string{{}, {"-qualify-release", "request"}, {"-qualify-release", "request", "-publish-release"}, {"-qualify-release", "request", "-release-retrieval"}, {"-seal-panel", "panel", "-context-membership", "development"}, {"-qualify-release", "request", "-model-path", "target", "-publish-release"}} {
		err := runEvaluationCommand(append(args, "-context-measure", "memory")...)
		if err == nil || !strings.Contains(err.Error(), "-qualify-release <request.json> -context-measure memory") {
			t.Fatalf("allowed %v or reached release work: %v", args, err)
		}
	}
}

// TestMemoryResultsReadOnlyRecordedEvaluations prevents scoring from
// starting a model, writing a release or rebuilding a different layout.
func TestMemoryResultsReadOnlyRecordedEvaluations(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	for _, args := range [][]string{nil, {"-qualify-release", "request", "-publish-release"}, {"-qualify-release", "request", "-memory-layout", "layout"}, {"-qualify-release", "request", "-model-path", "target"}} {
		err := runEvaluationCommand(append(args, "-memory-results", "records")...)
		if err == nil || !strings.Contains(err.Error(), "-memory-results") {
			t.Fatalf("allowed %v or reached release work: %v", args, err)
		}
	}
}
