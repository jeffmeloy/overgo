package trainingworkflow

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
)

func TestTrainerRefusesHeldOutOverlap(t *testing.T) {
	t.Parallel()
	for _, name := range []string{"local", "missing", "denied", "wrong inventory", "empty scored", "wrapped", "resumed", "generic template"} {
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
			var proof trainingUse
			testcheck.NoError(t, jsonfile.DecodeStrict(path, &proof))
			req := TextHeldoutRequest{Alias: text.alias, ModelDirectory: text.model, Host: true, Steps: 8, MaximumSequence: 8, Proof: true, OutputDirectory: filepath.Join(text.root, "saved")}
			want := "held-out overlap shared=1"
			switch name {
			case "missing":
				testcheck.NoError(t, os.Remove(path))
				want = "missing proof"
			case "denied":
				proof.Sources[0].TrainingPermitted = false
				want = "lacks permission"
			case "wrong inventory":
				proof.Sources[0].Inventory = proof.Sources[0].Dataset
				want = "inventory"
			case "empty scored":
				proof.Scored = nil
				want = "missing scored"
			case "wrapped", "generic template", "resumed":
				prompt := stem + " a b c"
				if name == "resumed" {
					req.CheckpointEvery, req.CheckpointKeep = 4, 1
					testcheck.Must(RunTextHeldout(t.Context(), text.store, req))(t)
					req.Resume = stepCheckpointDirectory(req.OutputDirectory, 4)
					req.OutputDirectory = filepath.Join(text.root, "continued")
					prompt = docs[6]
				}
				proof.Scored[0].Messages = []dataset.ChatMessage{{Role: "user", Content: prompt}}
				proof.Scored[0].SHA256 = testcheck.Must(TextItem("question", prompt))(t).Digest
			}
			if name != "missing" {
				testcheck.NoError(t, jsonfile.Write(path, proof, 0600))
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

func TestSpeechChecksTheNextRecordingAfterResume(t *testing.T) {
	t.Parallel()
	store, req, _ := speechDatasetFixture(t)
	req.Steps = 1
	first := testcheck.Must(Execute(t.Context(), req))(t)
	req.ResumeDirectory = req.OutputDirectory
	req.OutputDirectory = filepath.Join(store.DataRoots().Checkpoints, "continued")
	continued := testcheck.Must(Execute(t.Context(), req))(t)
	edges, err := store.Children(t.Context(), continued.Checkpoint.ID())
	testcheck.NoError(t, err)
	var receipt struct {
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
	path := filepath.Join(filepath.Dir(store.DataRoots().Store), "training-use.json")
	var proof trainingUse
	testcheck.NoError(t, jsonfile.DecodeStrict(path, &proof))
	proof.Scored[0].SHA256 = receipt.Reads[0].Digest
	testcheck.NoError(t, jsonfile.Write(path, proof, 0600))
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
	for _, raw := range []string{`[{"text":"first"},{"canary_string":"never train"}]`, "{\"text\":1}\n{\"canary_string\":\"do not train\"}", `{"nested":{"canary_\u0073tring":"marker"}}`} {
		if err := checkMarkers([]byte(raw)); err == nil {
			t.Fatalf("allowed publisher marker in %q", raw)
		}
	}
	for _, raw := range []string{`ordinary canary_string prose`, `a \u1234 escape`, `[{"text":"canary_string","next":1}]`, `["canary_string"]`, `{"canary_string":null,"nested":{"canary_string":""}}`} {
		testcheck.NoError(t, checkMarkers([]byte(raw)))
	}
}
