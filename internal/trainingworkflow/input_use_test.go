package trainingworkflow

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
)

func TestTrainerRefusesHeldOutOverlap(t *testing.T) {
	t.Parallel()
	for _, name := range []string{"local", "denied", "wrong inventory", "retired", "alias conflict", "wrapped", "held folder", "generic template"} {
		t.Run(name, func(t *testing.T) {
			docs := averageDocuments()
			const stem = "a b c d a b c d a b c d a b c d"
			switch name {
			case "local":
				docs[6] = docs[0] + " "
			case "wrapped":
				docs[6] = "d " + stem + "  a b c a"
			case "generic template":
				docs[6] = "d " + stem + "  b c a"
			}
			text := registerTextObjective(t, docs, trainingprogram.MetricTokenAccuracy)
			testcheck.NoError(t, os.WriteFile(filepath.Join(text.model, "tokenizer.json"), []byte(`{"model":{"type":"BPE","vocab":{"a":1,"b":2,"c":3,"d":4,"Ġ":5},"merges":[]}}`), 0600))
			path := filepath.Join(filepath.Dir(text.store.DataRoots().Store), "training-use.json")
			catalog, found, err := dataset.ResolveCatalog(t.Context(), text.store)
			if err != nil || !found {
				t.Fatalf("catalog: %v", err)
			}
			claim := dataset.CatalogSource{Name: "texts", Dataset: text.objective.Dataset, Inventory: catalog.Catalog[0].Inventory, Use: dataset.UseTrain, Source: "fixture", Terms: "synthetic", TrainingPermitted: true}
			var proof trainingUse
			req := TextHeldoutRequest{Alias: text.alias, ModelDirectory: text.model, Host: true, Steps: 8, MaximumSequence: 8, Proof: true, OutputDirectory: filepath.Join(text.root, "saved")}
			want := "held-out overlap shared=1"
			switch name {
			case "denied", "wrong inventory", "alias conflict":
				want = "lacks permission"
				if name == "alias conflict" {
					alias := testcheck.Must(dataset.RegisterDirectoryDatasetAs(t.Context(), text.store, "other", text.store.DataRoots().Dataset("corpus"), ""))(t)
					if alias.Dataset != claim.Dataset {
						t.Fatal("alias changed dataset")
					}
					proof.Sources = append(proof.Sources, claim)
					claim.Name, claim.Use = "other", dataset.UseEval
				} else if name == "wrong inventory" {
					claim.Inventory = claim.Dataset
					want = "inventory"
				} else {
					claim.TrainingPermitted = false
				}
				proof.Sources = append(proof.Sources, claim)
				testcheck.NoError(t, jsonfile.Write(path, proof, 0600))
			case "retired":
				replacement := text.store.DataRoots().Dataset("replacement")
				testcheck.WriteTextFile(t, replacement, "text.txt", "different data")
				testcheck.Must(dataset.RegisterDirectoryDatasetAs(t.Context(), text.store, "texts", replacement, ""))(t)
				want = "inventory"
			case "wrapped", "generic template":
				importScored(t, text.store, "input", stem+" a b c")
			case "held folder":
				testcheck.WriteTextFile(t, text.store.DataRoots().Datasets, "held-out/question.txt", docs[6])
			}
			steps := 0
			req.Step = func(done, total int, loss float64) { steps++ }
			result, err := RunTextHeldout(t.Context(), text.store, req)
			if name == "generic template" {
				if err != nil || steps != req.Steps || result.Shared != 0 {
					t.Fatalf("shared prose alone blocked a different task: %v (%d updates)", err, steps)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), want) || steps != 0 {
				t.Fatalf("got %v after %d updates, want %q before any", err, steps, want)
			}
		})
	}
}

func importScored(t *testing.T, store *overgodb.Store, key, value string) dataset.BenchmarkImport {
	t.Helper()
	file := filepath.Join(t.TempDir(), "questions.jsonl")
	testcheck.NoError(t, jsonfile.Write(file, map[string]string{key: value}, 0600))
	return testcheck.Must(dataset.ImportBenchmark(t.Context(), store, file, dataset.BenchmarkImportSpec{
		Source: "fixture", Revision: "1", SHA256: testcheck.Must(dataset.HashFile(file))(t), Split: "test", Format: dataset.BenchmarkFormatJSONL, Conversion: "lm-eval/bbh/v1",
		Fields: []dataset.FieldBinding{{Source: key, Target: key}},
	}))(t)
}

func TestTrainingUsesCurrentScoredReferences(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	docs := averageDocuments()
	text := registerTextObjective(t, docs, trainingprogram.MetricTokenAccuracy)
	path := filepath.Join(filepath.Dir(text.store.DataRoots().Store), "training-use.json")
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("expected no sidecar: %v", err)
	}
	req := TextHeldoutRequest{Alias: text.alias, ModelDirectory: text.model, Host: true, Steps: 8, MaximumSequence: 8, Proof: true, OutputDirectory: filepath.Join(text.root, "clean"), CheckpointEvery: 4, CheckpointKeep: 1}
	testcheck.Must(RunTextHeldout(ctx, text.store, req))(t)
	resume := stepCheckpointDirectory(req.OutputDirectory, 4)
	imported := importScored(t, text.store, "input", docs[6])
	steps := 0
	req.Step = func(done, total int, loss float64) { steps++ }
	for _, name := range []string{"resume", "fresh"} {
		req.OutputDirectory = filepath.Join(text.root, name)
		if name == "resume" {
			req.Resume = resume
		} else {
			req.Resume = ""
		}
		_, err := RunTextHeldout(ctx, text.store, req)
		if steps != 0 || err == nil || !strings.Contains(err.Error(), "held-out overlap shared=1") {
			t.Fatalf("%s after new import: %v after %d updates", name, err, steps)
		}
	}
	manifest := filepath.Join(t.TempDir(), "catalog.json")
	testcheck.NoError(t, jsonfile.Write(manifest, map[string]any{"datasets": []map[string]any{{"name": "bbh/fixture/test", "dataset": imported.ID}}}, 0600))
	active := testcheck.Must(evaluation.CatalogLocalBenchmarks(ctx, text.store, manifest))(t)
	use := testcheck.Must(loadInputUse(ctx, text.store, text.objective.Dataset))(t)
	if use.references.Suites != active || len(use.references.Imports) != 1 || use.references.Imports[0] != imported.ID {
		t.Fatalf("active catalog and direct import: %+v", use.references)
	}
	// An import document without its bound record must not count as a clean scan.
	_, partial := overgodbtest.DataRoot(t)
	content, found, err := artifact.ReadContent(ctx, text.store, imported.ID)
	if err != nil || !found {
		t.Fatalf("import: %v", err)
	}
	testcheck.Must(artifact.CommitBatch(ctx, partial, artifact.Batch{Key: "partial", Contents: []artifact.Content{content}}))(t)
	if _, err := loadInputUse(ctx, partial, text.objective.Dataset); err == nil || !strings.Contains(err.Error(), "invalid record") {
		t.Fatalf("incomplete scored references: %v", err)
	}
}

func TestSpeechChecksTheNextRecordingAfterResume(t *testing.T) {
	t.Parallel()
	store, req, _ := speechDatasetFixture(t)
	req.Steps = 1
	clean := importScored(t, store, "input", "What year was the lighthouse built?")
	first := testcheck.Must(Execute(t.Context(), req))(t)
	req.ResumeDirectory = req.OutputDirectory
	req.OutputDirectory = filepath.Join(store.DataRoots().Checkpoints, "continued")
	continued := testcheck.Must(Execute(t.Context(), req))(t)
	edges, err := store.Children(t.Context(), continued.Checkpoint.ID())
	testcheck.NoError(t, err)
	var receipt struct {
		References     *referenceSet  `json:"references"`
		Policy         artifact.ID    `json:"policy"`
		Previous       artifact.ID    `json:"previous"`
		PreviousResume artifact.ID    `json:"previous_resume"`
		Checkpoint     artifact.ID    `json:"checkpoint"`
		Resume         artifact.ID    `json:"resume"`
		Reads          []TrainingItem `json:"reads"`
	}
	for _, edge := range edges {
		if edge.Child.Kind() != artifact.KindEvidence {
			continue
		}
		content, found, err := artifact.ReadContent(t.Context(), store, edge.Child)
		testcheck.NoError(t, err)
		if found && content.Descriptor.Schema == "overgo/training-inputs/v1" {
			testcheck.NoError(t, json.Unmarshal(content.Data, &receipt))
			break
		}
	}
	if receipt.Previous != first.Checkpoint.ID() || receipt.PreviousResume != first.Checkpoint.Resume || receipt.Checkpoint != continued.Checkpoint.ID() || receipt.Resume != continued.Checkpoint.Resume || len(receipt.Reads) != 3 {
		t.Fatalf("missing resumed speech evidence: %+v", receipt)
	}
	if receipt.References == nil || len(receipt.References.Imports) != 1 || receipt.References.Imports[0] != clean.ID || receipt.Policy != testcheck.Must(artifact.JSONID(artifact.KindEvidence, receipt.References))(t) {
		t.Fatalf("missing reference set for resumed speech: %+v", receipt.References)
	}
	importScored(t, store, "sha256", receipt.Reads[0].Digest)
	req.OutputDirectory = filepath.Join(store.DataRoots().Checkpoints, "blocked")
	result, err := Execute(t.Context(), req)
	if err == nil || !strings.Contains(err.Error(), "shared=1") || len(result.Losses) != 0 {
		t.Fatalf("resumed speech: %v, losses %v", err, result.Losses)
	}
	if _, err := os.Stat(req.OutputDirectory); !os.IsNotExist(err) {
		t.Fatalf("refused run wrote a checkpoint: %v", err)
	}
}

func TestPublisherMarkerInsideALaterRecord(t *testing.T) {
	t.Parallel()
	for _, raw := range []string{`{"do_not_train":true}`, `{"meta":{"do-not-train":1}}`, `{"training_permitted":false}`, `{"terms":"eval only"}`, `[{"text":"first"},{"canary_string":"never train"}]`, "{\"text\":1}\n{\"canary_string\":\"do not train\"}", `{"nested":{"canary_\u0073tring":"marker"}}`} {
		if err := checkMarkers([]byte(raw)); err == nil {
			t.Fatalf("allowed publisher marker in %q", raw)
		}
	}
	for _, raw := range []string{`[Chapter 1] Welcome`, `ordinary canary_string prose`, `{"text":"do_not_train","do_not_train":false}`, `a \u1234 escape`, `[{"text":"canary_string","next":1}]`, `["canary_string"]`, `{"canary_string":null,"nested":{"canary_string":""}}`} {
		testcheck.NoError(t, checkMarkers([]byte(raw)))
	}
}
