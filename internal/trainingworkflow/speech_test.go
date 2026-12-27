package trainingworkflow

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/speechsynth"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingdata/trainingdatatest"
	"overgo/internal/trainingprogram"
)

func speechDatasetFixture(t *testing.T) (*overgodb.Store, Request, string) {
	t.Helper()
	roots, store := overgodbtest.DataRoot(t)
	directory := writeTinySpeech(t, filepath.Join(roots.Models, "model"))
	commit := func(batch artifact.Batch) {
		t.Helper()
		if _, err := artifact.Publish(t.Context(), store, batch); err != nil {
			t.Fatal(err)
		}
	}
	inventory := testcheck.Must(speechsynth.Inventory(t.Context(), directory, nil))(t)
	batch := testcheck.Must(inventory.Batch("model"))(t)
	commit(batch)
	base := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskSpeech, inventory.Manifest.ID))(t)
	if _, _, err := modelrecipe.PublishCandidate(t.Context(), store, "speech-base", base); err != nil {
		t.Fatal(err)
	}
	model := testcheck.Must(speechsynth.Load(directory))(t)
	facts := testcheck.Must(speechTrainingFacts(model))(t)
	conditioning := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindProfile, "fixture/text-bos"), "text-bos"))(t)
	profile := trainingdata.SpeechLatentProfile{Model: base.Model, Transform: facts[0].Descriptor.ID, Noise: facts[1].Descriptor.ID,
		Conditioning: conditioning.Descriptor.ID, Width: 2, MaximumFrames: 3, MaximumTextBytes: 64, MaximumEncodedBytes: 2048}
	for _, component := range inventory.Manifest.Components {
		if component.Role == artifact.ComponentTokenizer {
			profile.Tokenizer = component.Artifact
		}
		if component.Role == artifact.ComponentWeights {
			profile.Codec = component.Artifact
		}
	}
	profileContent := testcheck.Must(profile.Content())(t)
	commit(artifact.Batch{Key: "processing", Contents: append(facts, conditioning, profileContent)})
	source := testutil.ArtifactID(t, artifact.KindFile, "independent fixture latent producer")
	var raw bytes.Buffer
	for index, text := range []string{"a b", "b c", "c a"} {
		testcheck.NoError(t, json.NewEncoder(&raw).Encode(trainingdata.SpeechLatentRecord{Profile: profileContent.Descriptor.ID, Source: source,
			SourceRecord: fmt.Sprintf("source-%d", index), Text: text, Frames: 2, Seed: int64(index + 7), Latents: []float32{0.5 + float32(index)/8, -0.25, 0.75, 0.125}}))
	}
	path := filepath.Join(roots.Datasets, "targets.jsonl")
	testcheck.NoError(t, os.WriteFile(path, raw.Bytes(), 0o600))
	asset := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, raw.Bytes()))(t)
	version := testcheck.Must(dataset.NewVersion([]dataset.Asset{{Name: "latents", Artifact: asset, Records: 3}}))(t)
	trainingdatatest.Source(t, store, version.ID)
	training := testcheck.Must(dataset.NewMembership(version.ID, 9, "train", []dataset.Record{{ID: dataset.RecordID(version.ID, "latents", 0), Group: "one"}, {ID: dataset.RecordID(version.ID, "latents", 1), Group: "two"}}))(t)
	heldout := testcheck.Must(dataset.NewMembership(version.ID, 9, "heldout", []dataset.Record{{ID: dataset.RecordID(version.ID, "latents", 2), Group: "three"}}))(t)
	versionContent := testcheck.Must(version.Content())(t)
	trainContent := testcheck.Must(training.Content())(t)
	heldContent := testcheck.Must(heldout.Content())(t)
	commit(artifact.Batch{Key: "dataset", Contents: []artifact.Content{versionContent, trainContent, heldContent},
		Artifacts: []artifact.Descriptor{{ID: asset, Size: uint64(raw.Len())}, {ID: source}},
		Lineage:   append(version.Lineage(), training.Lineage(), heldout.Lineage()), Locations: []artifact.LocationEvent{{Action: artifact.LocationAdd, Location: artifact.Location{Artifact: asset, Kind: artifact.LocationFile, Value: path}}}})
	objective := testcheck.Must(trainingprogram.NewObjective(trainingprogram.ObjectiveSpec{Name: "fixture speech", Kind: trainingprogram.ObjectiveLatentSequence,
		Signature: recipecontract.ModalitySignature{Inputs: []recipecontract.Modality{recipecontract.ModalityText}, Outputs: []recipecontract.Modality{recipecontract.ModalityAudio}},
		Dataset:   version.ID, Split: training.ID, Processors: []artifact.ID{profileContent.Descriptor.ID},
		Loss: testutil.ArtifactID(t, artifact.KindProfile, "loss"), Evaluation: testutil.ArtifactID(t, artifact.KindProfile, "evaluation"), Metric: trainingprogram.MetricAudioSNR,
		Evidence: []artifact.ID{testutil.ArtifactID(t, artifact.KindEvidence, "synthetic training fixture; no model quality claim")}, Authority: trainingprogram.ObjectiveApproved}))(t)
	trainingRecipe := testcheck.Must(BootstrapObjectiveForModel(t.Context(), store, base.Model, objective))(t)
	return store, Request{Repository: store, Recipe: trainingRecipe, Host: true, Steps: 2, OutputDirectory: filepath.Join(roots.Checkpoints, "checkpoint"),
		Speech: &SpeechTrainingSpec{BaseRecipe: base.ID, Profile: profile, MemoryBytes: 4096, Seed: 19, Shuffle: true}}, directory
}

func TestSpeechDatasetTraining(t *testing.T) {
	t.Parallel()
	store, request, _ := speechDatasetFixture(t)
	checkpoints := store.DataRoots().Checkpoints
	whole := testcheck.Must(Execute(t.Context(), request))(t)
	request.Steps, request.OutputDirectory = 1, filepath.Join(checkpoints, "first")
	first := testcheck.Must(Execute(t.Context(), request))(t)
	request.ResumeDirectory, request.OutputDirectory = request.OutputDirectory, filepath.Join(checkpoints, "resumed")
	resumed := testcheck.Must(Execute(t.Context(), request))(t)
	if whole.Checkpoint.Weights != resumed.Checkpoint.Weights || !reflect.DeepEqual(whole.Checkpoint.Optimizer, resumed.Checkpoint.Optimizer) ||
		!reflect.DeepEqual(whole.Checkpoint.Stream, resumed.Checkpoint.Stream) || !reflect.DeepEqual(whole.Checkpoint.RNG, resumed.Checkpoint.RNG) ||
		whole.Losses[0] != first.Losses[0] || whole.Losses[1] != resumed.Losses[0] || resumed.StreamPosition != 2 {
		t.Fatalf("dataset continuation differs: whole=%+v first=%+v resumed=%+v", whole, first, resumed)
	}
	for _, failure := range []string{"order", "normalization", "tokenizer", "codec", "cancelled", "cancel-after-step", "existing-output"} {
		t.Run(failure, func(t *testing.T) {
			bad := request
			spec := *bad.Speech
			bad.Speech, bad.OutputDirectory = &spec, filepath.Join(checkpoints, "rejected-"+failure)
			ctx := t.Context()
			switch failure {
			case "order":
				spec.Seed++
			case "normalization":
				spec.Profile.Transform = testutil.ArtifactID(t, artifact.KindProfile, "wrong")
			case "tokenizer":
				spec.Profile.Tokenizer = testutil.ArtifactID(t, artifact.KindFile, "wrong")
			case "codec":
				spec.Profile.Codec = testutil.ArtifactID(t, artifact.KindTensorSet, "wrong")
			case "cancelled":
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				cancel()
			case "cancel-after-step":
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				defer cancel()
				bad.Progress = speechCancelWriter{cancel}
			case "existing-output":
				bad.OutputDirectory = request.ResumeDirectory
			}
			head, sequence := store.Head()
			if _, err := Execute(ctx, bad); err == nil {
				t.Fatal("invalid continuation admitted")
			}
			if next, count := store.Head(); next != head || count != sequence {
				t.Fatal("rejected continuation mutated store")
			}
			if failure != "existing-output" {
				if _, err := os.Stat(bad.OutputDirectory); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("failed run published checkpoint: %v", err)
				}
			}
		})
	}
}

func TestSpeechCheckpointPublication(t *testing.T) {
	t.Parallel()
	store, request, directory := speechDatasetFixture(t)
	result := testcheck.Must(Execute(t.Context(), request))(t)
	status, found, err := modelrecipe.Status(t.Context(), store, result.Candidate)
	if err != nil || !found || status != recipe.StatusCandidate {
		t.Fatalf("publication activated recipe: %s %v", status, err)
	}
	definition := testcheck.Must(recipe.RequireDefinition(t.Context(), store, result.Candidate))(t)
	voiceDirectory := filepath.Join(directory, "embeddings")
	testcheck.NoError(t, os.Mkdir(voiceDirectory, 0o700))
	header := []byte(`{"transformer.layers.0.self_attn/cache":{"dtype":"F32","shape":[2,1,1,2,2],"data_offsets":[0,32]},"transformer.layers.0.self_attn/offset":{"dtype":"I64","shape":[1],"data_offsets":[32,40]}}`)
	voice := append(binary.LittleEndian.AppendUint64(nil, uint64(len(header))), header...)
	voice = append(voice, make([]byte, 32)...)
	voice = binary.LittleEndian.AppendUint64(voice, 1)
	testcheck.NoError(t, os.WriteFile(filepath.Join(voiceDirectory, "fixture.safetensors"), voice, 0o600))
	load := func() *speechsynth.Synthesizer {
		t.Helper()
		return testcheck.Must(speechsynth.LoadSynthesizer(directory))(t)
	}
	read := func(s *speechsynth.Synthesizer) speechsynth.Audio {
		t.Helper()
		audio := testcheck.Must(s.Speak(t.Context(), speechsynth.DocumentRequest{Text: "a b.", Voice: "fixture", Seed: 7}))(t)
		return audio
	}
	untrained := read(load())
	synth := load()
	testcheck.NoError(t, synth.RestoreRecipe(t.Context(), store, definition))
	trained := read(synth)
	if len(trained.PCM) == 0 || slices.Equal(untrained.PCM, trained.PCM) {
		t.Fatal("serving did not apply trained weights")
	}
	for _, failure := range []string{"topology", "lineage", "cancelled"} {
		t.Run(failure, func(t *testing.T) {
			candidate := definition
			var repository artifact.Repository = store
			ctx := t.Context()
			switch failure {
			case "topology":
				candidate.Model = testutil.ArtifactID(t, artifact.KindModel, "foreign")
			case "lineage":
				repository = speechMissingLineage{store}
			case "cancelled":
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				cancel()
			}
			if err := synth.RestoreRecipe(ctx, repository, candidate); err == nil {
				t.Fatal("invalid checkpoint binding served")
			}
			if !reflect.DeepEqual(read(synth), trained) {
				t.Fatal("refused reload mutated served model")
			}
		})
	}
	testcheck.NoError(t, os.Remove(filepath.Join(request.OutputDirectory, "momentum.bin")))
	reloaded := load()
	testcheck.NoError(t, reloaded.RestoreRecipe(t.Context(), store, definition))
	if again := read(reloaded); !reflect.DeepEqual(again, trained) {
		t.Fatal("serving reload differs")
	}
	if _, err := trainingprogram.LoadCheckpoint(request.OutputDirectory); err == nil {
		t.Fatal("resume ignored missing optimizer payload")
	}
	weightsPath := filepath.Join(request.OutputDirectory, trainingprogram.CheckpointWeights)
	weights := testcheck.Must(os.ReadFile(weightsPath))(t)
	weights[len(weights)-1] ^= 1
	testcheck.NoError(t, os.WriteFile(weightsPath, weights, 0o600))
	if err := load().RestoreRecipe(t.Context(), store, definition); err == nil {
		t.Fatal("corrupt checkpoint served")
	}
	if entries, err := filepath.Glob(filepath.Join(filepath.Dir(request.OutputDirectory), ".overgo-checkpoint-*")); err != nil || len(entries) != 0 {
		t.Fatalf("publication retained staging: %v %v", entries, err)
	}
}

type speechCancelWriter struct{ cancel context.CancelFunc }

func (w speechCancelWriter) Write(data []byte) (int, error) {
	w.cancel()
	return len(data), nil
}

type speechMissingLineage struct{ artifact.Repository }

func (speechMissingLineage) Parents(context.Context, artifact.ID) ([]artifact.Lineage, error) {
	return nil, nil
}

// TestSpeechDatasetCommand retains the route's publication contract on the same dataset fixture: the recipe its
// -objective binds, then its training.
func TestSpeechDatasetCommand(t *testing.T) {
	t.Parallel()
	store, request, _ := speechDatasetFixture(t)
	definition := testcheck.Must(recipe.RequireDefinition(t.Context(), store, request.Recipe))(t)
	objective, _ := definition.PrimaryDependency(recipe.DependencyObjective)
	const alias = "objective.fixture.speech"
	if _, err := artifact.Publish(t.Context(), store, artifact.Batch{Key: "speech-command-objective", Aliases: []artifact.AliasBinding{{Name: alias, Target: objective}}}); err != nil {
		t.Fatal(err)
	}
	// The route cmd/train's -objective takes, in this process: its recipe, then the training (register/sqa-699-commands:
	// run by go run, the command keyed this package's 176 s of tests on the whole tree).
	id := testcheck.Must(SpeechObjectiveRecipe(t.Context(), store, *request.Speech, alias))(t)
	if _, err := Execute(t.Context(), Request{Repository: store, Recipe: id, Speech: request.Speech, OutputDirectory: request.OutputDirectory,
		Steps: 2, Host: true, Observations: store, Progress: io.Discard}); err != nil {
		t.Fatalf("speech route: %v", err)
	}
	checkpoint, err := trainingprogram.LoadCheckpoint(request.OutputDirectory)
	if err != nil || checkpoint.Optimizer.Step != 2 || checkpoint.Stream.Position != 2 {
		t.Fatalf("command checkpoint=%+v %v", checkpoint, err)
	}
}
