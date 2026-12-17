package curation

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// pinnedFeedback takes only the admitted
// IDs and groups from the reference. It tests projection, not eligibility.
// Every eligible turn in the reference has a labelled original response.
func pinnedFeedback(t *testing.T) (*nearRun, *phraseTable, map[string]string) {
	t.Helper()
	archive := testcheck.Must(zip.OpenReader(filepath.Join(testcheck.RepoRoot(t), "internal/trainingworkflow/testdata/reference_exports/m6.zip")))(t)
	defer archive.Close()
	pins := loadReferencePin(t).Inventory.Files
	families := map[string]string{}
	want := map[string]string{}
	for _, kind := range []string{"pairs", "unpaired", "rollouts", "sft"} {
		var rows []string
		for _, part := range []string{"train", "validation", "test"} {
			name := "export-" + kind + "/" + kind + "/" + part + ".jsonl"
			if kind == "sft" {
				name = "export-sft/openai_messages/" + part + ".jsonl"
			}
			body := testcheck.Must(fs.ReadFile(&archive.Reader, name))(t)
			if artifact.SHA256Hex(body) != pins["fixtures/golden/m6/"+name] {
				t.Fatal("changed reference", name)
			}
			for line := range bytes.Lines(body) {
				rows = append(rows, string(bytes.TrimSuffix(line, []byte("\n"))))
				if kind == "unpaired" {
					var record struct{ ID, Group string }
					testcheck.NoError(t, json.Unmarshal(line, &record))
					id, _, _ := strings.Cut(record.ID, ":")
					families[id] = record.Group
				}
			}
		}
		want[kind] = dumpDigest(rows)
	}
	run, table, work, _, _ := pinnedReplay(t)
	for _, id := range slices.Sorted(maps.Keys(families)) {
		run.fitRecords = append(run.fitRecords, dataset.Record{ID: id, Group: families[id]})
	}
	run.feedback = &FeedbackPolicy{ImprovedPromptFraction: "0.5", Low: 0, High: 20, MeaningPenalty: 10}
	run.systemVariant = "deslop"
	table.Rewrites = testcheck.Must(run.replayRewrites(t.Context(), table, work, run.keptIDs(), rewriteRoundLimit))(t)
	return run, table, want
}

func TestFeedbackMatchesEveryM6RecordOnItsMembership(t *testing.T) {
	run, table, want := pinnedFeedback(t)
	got := table.Feedback
	if got == nil || got.Turns != 502 || got.Pairs != 81 || got.Groups != 464 || got.Rollouts != 2769 || got.Desirable != 116 || got.Undesirable != 467 || got.Between != 0 {
		t.Fatalf("on %d records got unexpected counts", len(run.fitRecords))
	}
	for _, kind := range []string{"pairs", "unpaired", "rollouts"} {
		sum := want[kind]
		data := got.files[kind]
		rows := strings.Split(strings.TrimSuffix(string(data), "\n"), "\n")
		if dumpDigest(rows) != sum || artifact.SHA256Hex(data) != got.Digests[kind] {
			t.Fatalf("%s rows differ", kind)
		}
	}
}

// TestM6PublicationResumesFromOneMembership checks SFT with the deslop
// turns M6 selects for M5 (rewrite/system_prompt.py). Only the reference train partition uses improved prompts.
func TestM6PublicationResumesFromOneMembership(t *testing.T) {
	run, table, want := pinnedFeedback(t)
	prompts := stageRun(t, referenceStageVectorsAndEntries(t), pinnedPromptStages(t))
	prompts.systemVariant, prompts.rewriter = "deslop", run.rewriter
	roles := []string{"audio_embedder=stub-audio", "embedder=stub-model", "fluency_scorer=stub-scorer", "judge=stub-judge", "rewriter=stub-rewriter", "tokenizer=stub-tokenizer"}
	table.SystemPrompts = testcheck.Must(prompts.systemPrompts(t.Context(), table, run.keptIDs(), roles))(t)
	parts := []artifact.HashPartition{{Name: "train", Weight: 8}, {Name: "test", Weight: 1}, {Name: "validation", Weight: 1}}
	got := table.Feedback
	for _, r := range run.fitRecords {
		if testcheck.Must(artifact.SelectHashPartition(0, r.Group, parts))(t) != "train" {
			delete(got.improved, r.ID)
		}
	}
	testcheck.NoError(t, run.sftRows(t.Context(), table))
	lines := strings.Split(strings.TrimSuffix(string(got.files["sft"]), "\n"), "\n")
	if !maps.Equal(got.Excluded, map[string]int{"fully-rewritten": 17, "near-duplicate": 27, "unsupported-kind": 16}) || got.Conversations != 237 || got.Prompts != 90 || dumpDigest(lines) != want["sft"] {
		t.Fatalf("M6 got %d conversations, %d improved, %d inputs, excluded %v, digest %s want %s", got.Conversations, got.Prompts, len(run.fitRecords), got.Excluded, dumpDigest(lines), want["sft"])
	}

	// Never publish the diagnostic population. Build a separate projection
	// with one fit family and nonempty examples of all four outputs.
	source := testutil.ArtifactID(t, artifact.KindDataset, "fixture")
	id := strings.Repeat("0", 64)
	fit := testcheck.Must(dataset.NewMembership(source, 0, dataset.SliceViewFit, []dataset.Record{{ID: id, Group: id}}))(t)
	if testcheck.Must(dataset.FamilyView(id))(t) != fit.Partition {
		t.Fatal("expected fit family")
	}
	one := nearRun{feedback: run.feedback, fitRecords: fit.Records, conversations: map[string]nearConversation{id: {turns: []nearTurn{
		{role: dataset.RoleUser, kind: dataset.TurnText, text: "Question"},
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: "Original"},
	}}}}
	small := &phraseTable{changes: map[string]map[int]string{id: {1: "Replacement"}}}
	small.Feedback = testcheck.Must(one.feedbackRows(t.Context(), small, &rewriteWork{}, nil))(t)
	testcheck.NoError(t, one.sftRows(t.Context(), small))
	p := Panel{Input: testutil.ArtifactID(t, artifact.KindDatasetShard, "fixture"), Membership: testutil.ArtifactID(t, artifact.KindDatasetShard, "development"), Families: &FamilyEvidence{FitMembership: fit.ID, Phrases: &small.PhraseEvidence}}
	sources := []PanelSource{{Path: "test.jsonl", Use: "train", Terms: "local"}}
	root := t.TempDir()
	stage := testcheck.Must(os.MkdirTemp(root, ".interrupted.stage-"))(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(stage, "sft.jsonl"), []byte("partial"), 0600))
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := p.publishFit(ctx, root, sources); !errors.Is(err, context.Canceled) || p.FitGeneration != "" || len(testcheck.Must(os.ReadDir(root))(t)) != 1 {
		t.Fatalf("cancelled attempt published files: %v", err)
	}
	publish := func() error { return p.publishFit(t.Context(), root, sources) }
	testcheck.NoError(t, publish())
	first := p.FitGeneration
	dir := filepath.Join(root, first)
	if len(testcheck.Must(os.ReadDir(dir))(t)) != 6 {
		t.Fatal("incomplete fit output")
	}
	checkFiles := func() map[string]fs.FileInfo {
		t.Helper()
		info := map[string]fs.FileInfo{}
		for name, data := range small.Feedback.files {
			path := filepath.Join(dir, name+".jsonl")
			info[name] = testcheck.Must(os.Stat(path))(t)
			if len(data) == 0 || !bytes.Equal(testcheck.Must(os.ReadFile(path))(t), data) {
				t.Fatalf("missing or mixed %s records", name)
			}
		}
		return info
	}
	before := checkFiles()
	p.FitGeneration = ""
	testcheck.NoError(t, publish())
	if p.FitGeneration != first {
		t.Fatal("lost report did not recover")
	}
	for name, after := range checkFiles() {
		if !os.SameFile(before[name], after) || !before[name].ModTime().Equal(after.ModTime()) {
			t.Fatalf("unmodified %s rewritten", name)
		}
	}
	sources[0].Terms = "private"
	testcheck.NoError(t, publish())
	if p.FitGeneration == first {
		t.Fatal("source terms not bound")
	}
	checkFiles()
	path := filepath.Join(root, p.FitGeneration, "pairs.jsonl")
	body := testcheck.Must(os.ReadFile(path))(t)
	body[0] ^= 1
	testcheck.NoError(t, os.WriteFile(path, body, 0600))
	p.FitGeneration = ""
	if err := publish(); err == nil || p.FitGeneration != "" {
		t.Fatal("accepted a corrupted generation")
	}
	checkFiles()
}
