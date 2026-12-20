package main

import (
	"encoding/json"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// corpusRate is the sample rate of a corpus fixture's recordings.
const corpusRate = 16000

// toneRecording is a recording of samples values of a square tone at level, encoded as the corpus's files are not but
// as its inspection reads all the same: one channel of sixteen-bit samples.
func toneRecording(samples int, level int16) []byte {
	wave := make([]int16, samples)
	for index := range wave {
		wave[index] = level
		if index%2 != 0 {
			wave[index] = -level
		}
	}
	return testutil.MonoPCM16WAV(corpusRate, wave)
}

// corpusPolicy admits a fixture's tones and refuses silence.
func corpusPolicy() dataset.AudioInspectionPolicy {
	return dataset.AudioInspectionPolicy{
		MaximumEncodedBytes: 1 << 20, MaximumSamples: 1 << 19, ClipThreshold: 1,
		Admission: recipecontract.AudioAdmissionPolicy{MinimumChannels: 1, MaximumChannels: 1, SilenceRMSThreshold: 1.0 / math.MaxInt16, MaximumAbsoluteDCOffset: 1},
	}
}

// TestTheTranscriptionCorpusBindsItsRecordingsBeforeAnyModel: a corpus built of a container's recordings names, with
// no model in sight, each recording's inspected audio, its length, its transcript as the reference and where a run
// reads it; it is counted as the round trip of the same texts is; its split is the one a run derives from the
// manifest it reads back, and moves with the selection while its dataset stays the container's recordings; and the
// manifest names no model. A recording the policy refuses, one picked twice and an empty pick refuse the corpus.
func TestTheTranscriptionCorpusBindsItsRecordingsBeforeAnyModel(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	container, other := testutil.ArtifactID(t, artifact.KindFile, "a parquet file of recordings"), testutil.ArtifactID(t, artifact.KindFile, "another")
	testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{Key: "corpus/containers", Artifacts: []artifact.Descriptor{{ID: container}, {ID: other}}}))(t)
	const path = "/corpus/test/0000.parquet"
	utterances := []utterance{
		{Row: 41, Name: "1089-134686-0000", Text: "HE HOPED THERE WOULD BE STEW FOR DINNER", Payload: toneRecording(4000, 9000)},
		{Row: 7, Name: "121-123852-0004", Text: "MY HEART DOTH PLEAD THAT THOU IN HIM DOST LIE", Payload: toneRecording(6400, 3000)},
		{Row: 300, Name: "8463-294828-0012", Text: "TEN MEN WASN'T ENOUGH", Payload: toneRecording(2400, 12000)},
	}
	policy := corpusPolicy()
	suite, inputs, err := transcriptionCorpus(ctx, store, container, path, utterances, policy)
	testcheck.NoError(t, err)
	if suite.Kind != evaluation.TranscriptionKind || suite.Schema != libriSpeechTranscriptionSchema || suite.Source != libriSpeechTranscriptionSource ||
		!slices.Equal(suite.Normalization, evaluation.LibriSpeechNormalization()) || suite.Prompt != "" || len(suite.Cases) != len(utterances) || len(inputs) != len(utterances) {
		t.Fatalf("the corpus is %+v with %d inputs, want the native LibriSpeech suite counted as its round trip is, a case and an input for each recording", suite, len(inputs))
	}
	if _, found, err := store.Artifact(ctx, suite.Dataset); err != nil || !found || suite.Dataset.Kind() != artifact.KindDataset {
		t.Fatalf("the store holds the corpus's dataset %s: %t (%v), want it published before a run", suite.Dataset, found, err)
	}
	for index, recording := range utterances {
		audio := testutil.ArtifactBytesID(t, artifact.KindFile, recording.Payload)
		samples := uint64(len(recording.Payload)-len(toneRecording(0, 0))) / 2
		testCase, input := suite.Cases[index], inputs[index]
		if testCase.Name != recording.Name || testCase.Group != libriSpeechTranscriptionGroup || testCase.Reference != recording.Text ||
			testCase.Source.Audio != audio || !testCase.Source.Profile.Valid() || testCase.SampleCount != samples || testCase.SampleRate != corpusRate || testCase.SilentControl {
			t.Errorf("case %d is %+v, want %s with its transcript, its own audio %s and %d samples at %d", index, testCase, recording.Name, audio, samples, corpusRate)
		}
		if input.Name != recording.Name || input.Path != path || input.Origin.Container != container || input.Origin.Column != libriSpeechAudioColumn ||
			input.Origin.Row == nil || *input.Origin.Row != recording.Row || input.Origin.ValueIndex != 0 || input.Policy != policy {
			t.Errorf("input %d is %+v, want %s read at row %d of %s in the container, under the policy", index, input, recording.Name, recording.Row, libriSpeechAudioColumn)
		}
	}
	// The manifest as a run reads it back derives the split the corpus names, and names no model.
	written := testcheck.Must(json.Marshal(transcriptionResourceManifest{
		Suite: "corpus.suite.json", MemoryBytes: 1 << 30, Options: evaluation.TranscriptionResourceOptions{TimedRuns: corpusTimedRuns}, Inputs: inputs,
	}))(t)
	for _, field := range []string{`"model"`, `"model_definition"`, `"runtime_recipe"`, `"environment"`, `"code_commit"`} {
		if strings.Contains(string(written), field) {
			t.Errorf("the manifest names %s, want none of a model's facts before a recognizer is given: %s", field, written)
		}
	}
	var read transcriptionResourceManifest
	testcheck.NoError(t, strictjson.DecodeBytes(written, &read))
	var readSuite evaluation.TranscriptionSuite
	testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(json.Marshal(suite))(t), &readSuite))
	byName := map[string]evaluation.TranscriptionResourceInput{}
	for _, input := range manifestInputs("/elsewhere", read.Inputs, readSuite.Cases) {
		byName[input.Name] = input
	}
	derived := testcheck.Must(selectedMembership(readSuite.Dataset, readSuite.Cases, byName))(t)
	if readSuite.Split != derived.ID || suite.Split.Kind() != artifact.KindDatasetShard {
		t.Errorf("the corpus names the split %s; a run derives %s from the manifest it reads, want the same", suite.Split, derived.ID)
	}
	// The dataset is the container's recordings, whichever are picked; the split is the pick, at its rows.
	build := func(from artifact.ID, picked []utterance) evaluation.TranscriptionSuite {
		t.Helper()
		built, _, err := transcriptionCorpus(ctx, store, from, path, picked, policy)
		testcheck.NoError(t, err)
		return built
	}
	moved := slices.Clone(utterances)
	moved[0].Row++
	fewer, elsewhere, foreign := build(container, utterances[:2]), build(container, moved), build(other, utterances)
	if fewer.Dataset != suite.Dataset || fewer.Split == suite.Split || elsewhere.Dataset != suite.Dataset || elsewhere.Split == suite.Split || foreign.Dataset == suite.Dataset {
		t.Errorf("datasets %s, %s (fewer), %s (a row moved), %s (another container) and splits %s, %s, %s: want one dataset of a container and a split of each pick",
			suite.Dataset, fewer.Dataset, elsewhere.Dataset, foreign.Dataset, suite.Split, fewer.Split, elsewhere.Split)
	}
	silent := append(slices.Clone(utterances), utterance{Row: 9, Name: "silent-0000", Text: "NOTHING IS SAID", Payload: toneRecording(4000, 0)})
	twice := append(slices.Clone(utterances), utterances[1])
	for name, refused := range map[string]struct {
		utterances []utterance
		names      string
	}{
		"a recording the policy refuses": {silent, "silent-0000"},
		"a recording picked twice":       {twice, utterances[1].Name},
		"an empty pick":                  {nil, "at least one recording"},
	} {
		if _, _, err := transcriptionCorpus(ctx, store, container, path, refused.utterances, policy); err == nil || !strings.Contains(err.Error(), refused.names) {
			t.Errorf("%s builds a corpus (%v), want it refused naming %q", name, err, refused.names)
		}
	}
}

// publishedRecognizer publishes a one-file recognizer in a store of its own with the facts a transcription recipe
// binds, its tensor inventory among them, and takes its recipe through activation: the host recipe, or the one
// resident on a card. Without active it publishes the model and no recipe.
func publishedRecognizer(t *testing.T, resident, active bool) (*overgodb.Store, artifact.ID, recipe.Definition) {
	t.Helper()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	weights := testutil.ArtifactID(t, artifact.KindTensorSet, "recognizer-weights")
	contract, processor := testutil.ArtifactID(t, artifact.KindProfile, "audio-contract"), testutil.ArtifactID(t, artifact.KindProfile, "processor")
	tokenizer := testutil.ArtifactID(t, artifact.KindTokenizer, "tokenizer")
	model := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: weights}}))(t)
	tensors := testcheck.Must(modelartifact.NewTensorInventoryDocument(model.ID, modelartifact.TensorFormatSafetensors, []modelartifact.TensorFact{
		{Name: "encoder", Shape: []uint64{1}, Storage: "f32", Bytes: 4},
	}))(t)
	testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{
		Key:       "recognizer/model",
		Artifacts: []artifact.Descriptor{{ID: weights}, {ID: contract}, {ID: processor}, {ID: tokenizer}},
		Manifests: []artifact.Manifest{model},
		Contents:  []artifact.Content{testcheck.Must(tensors.Content())(t)},
		Lineage:   tensors.Lineage(),
	}))(t)
	definition := testcheck.Must(modelrecipe.TranscriptionDefinition(model.ID, contract, processor, tokenizer, tensors.ID))(t)
	if resident {
		definition = testcheck.Must(modelrecipe.DeviceTranscriptionDefinition(definition))(t)
	}
	if active {
		testcheck.NoError(t, modelrecipetest.PublishActivation(ctx, store, "recognizer/active", definition))
	}
	return store, model.ID, definition
}

// TestAManifestWithoutAModelBindsTheRecognizerItIsRunWith: a manifest that names no model is bound to the recognizer
// it is run with: the transcription recipe active for that model, the definition that binds the two, the commit
// given and an environment the store then holds, the host's for a recipe placed on the host and the card's, with its
// libraries, for one resident on the card. A model with no active transcription recipe binds nothing.
func TestAManifestWithoutAModelBindsTheRecognizerItIsRunWith(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	commit := strings.Repeat("c", 40)
	environments := map[bool]artifact.ID{}
	for _, resident := range []bool{false, true} {
		store, model, definition := publishedRecognizer(t, resident, true)
		var manifest transcriptionResourceManifest
		testcheck.NoError(t, bindRecognizer(ctx, store, &manifest, model, commit, 0, fixtureReading()))
		wantDefinition := testcheck.Must(modelrecipe.TaskModelDefinitionID(definition))(t)
		if manifest.Model != model || manifest.RuntimeRecipe != definition.ID || manifest.ModelDefinition != wantDefinition || manifest.CodeCommit != commit {
			t.Fatalf("resident %t: the manifest is bound to %+v, want model %s under its active recipe %s, definition %s and commit %s",
				resident, manifest, model, definition.ID, wantDefinition, commit)
		}
		testcheck.NoError(t, modelrecipe.RequireModelDefinitionBinding(ctx, store, manifest.ModelDefinition, manifest.Model, manifest.RuntimeRecipe))
		environment := testcheck.Must(runrecord.RequireEnvironment(ctx, store, manifest.Environment))(t)
		_, backend := runrecord.RecipeDevice(definition)
		if environment.Backend != backend || resident != (environment.Backend == cudaBackend) ||
			resident != reflect.DeepEqual(environment.Libraries, fixtureCard.Libraries(fixtureCuBLASLt)) {
			t.Errorf("resident %t: the run is named under %+v, want the place its recipe's work is done, with the card's libraries only on the card", resident, environment)
		}
		// An existing prediction file spells the authorities at the top level.
		raw := testcheck.Must(json.Marshal(map[string]any{
			"model_definition": wantDefinition, "runtime_recipe": definition.ID, "code_commit": commit, "environment": environment.ID,
		}))(t)
		var predictions transcriptionManifest
		testcheck.NoError(t, strictjson.DecodeBytes(raw, &predictions))
		if predictions.ModelDefinition != wantDefinition || predictions.RuntimeRecipe != definition.ID || predictions.CodeCommit != commit || predictions.Environment != environment.ID {
			t.Fatalf("stored prediction authorities changed: %+v", predictions)
		}
		environments[resident] = manifest.Environment
	}
	if environments[false] == environments[true] {
		t.Errorf("a host recipe and a resident one are both named under %s", environments[false])
	}
	store, model, _ := publishedRecognizer(t, false, false)
	var manifest transcriptionResourceManifest
	if err := bindRecognizer(ctx, store, &manifest, model, commit, 0, fixtureReading()); err == nil || manifest.RuntimeRecipe.Valid() || manifest.Model.Valid() {
		t.Errorf("a model with no active transcription recipe is bound to %+v (%v), want it refused and nothing bound", manifest, err)
	}
}
