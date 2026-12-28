//go:build modeltest

package audioparity

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/speechrecognition"
	"overgo/internal/testcheck"
)

type lifecycleCorpus struct {
	suite    evaluation.TranscriptionSuite
	compiled evaluation.TranscriptionPlan
	inputs   []evaluation.TranscriptionResourceInput
}

// lifecycleHeldout reads ground truth only from the immutable test shard. Its
// selection was fixed before prediction and is disjoint from both adapter
// training and the validation rows used by the native implementation oracle.
func lifecycleHeldout(t *testing.T, l *adapterLifecycle, selectionPath string) lifecycleCorpus {
	t.Helper()
	data, err := os.ReadFile(selectionPath)
	testcheck.NoError(t, err)
	var selection struct {
		Schema, Selection, Path, SHA256 string
		Bytes                           uint64
		Rows                            []uint64
	}
	testcheck.NoError(t, json.Unmarshal(data, &selection))
	if selection.Schema != "overgo/audio-lifecycle-heldout/v1" || selection.Path != "clean/test/0000.parquet" || len(selection.Rows) == 0 {
		t.Fatal("held-out selection differs")
	}
	shard, err := artifact.ParseID("file:sha256:" + selection.SHA256)
	testcheck.NoError(t, err)
	if shard == l.origin.Container || shard == l.fixture.election.Dataset.Artifact {
		t.Fatal("held-out source overlaps training or oracle selection")
	}
	livePath := librispeechPath(t, filepath.FromSlash(selection.Path))
	verifyASRFile(t, livePath, shard, selection.Bytes)
	path := stageFileInRoot(t, filepath.Join(l.roots.Datasets, "librispeech_asr-clean-xet", filepath.FromSlash(selection.Path)), livePath)
	location, err := artifact.CanonicalLocalLocation(shard, artifact.LocationFile, path)
	testcheck.NoError(t, err)
	l.commit(t, artifact.Batch{Key: "lifecycle/heldout-source", Artifacts: []artifact.Descriptor{{ID: shard, Size: selection.Bytes}}, Locations: []artifact.LocationEvent{{Location: location, Action: artifact.LocationAdd}}}, nil)
	content, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindDataset, MediaType: artifact.JSONMediaType, Schema: selection.Schema}, selection)
	datasetID := l.content(t, content, err)
	content, err = artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindDatasetShard, MediaType: artifact.JSONMediaType, Schema: selection.Schema}, selection)
	splitID := l.content(t, content, err)
	l.commit(t, artifact.Batch{Key: "lifecycle/heldout-lineage", Lineage: append(artifact.DependencyLineage(datasetID, shard), artifact.DependencyLineage(splitID, datasetID, shard)...)}, nil)
	rows, err := dataset.OpenParquetRows(t.Context(), path, []string{"id", "text", "audio.bytes"}, adapterAcceptanceMemory)
	testcheck.NoError(t, err)
	defer rows.Close()
	suite := evaluation.TranscriptionSuite{Kind: evaluation.TranscriptionKind, Schema: selection.Schema, Source: selection.Selection, Dataset: datasetID, Split: splitID,
		Normalization: []evaluation.TranscriptionNormalization{evaluation.TranscriptionLowercase, evaluation.TranscriptionStripPunctuation, evaluation.TranscriptionCollapseWhitespace}}
	var corpus lifecycleCorpus
	for i, row := range selection.Rows {
		if slices.Contains(selection.Rows[:i], row) {
			t.Fatal("duplicate held-out row")
		}
		values, err := rows.Read(t.Context(), row)
		testcheck.NoError(t, err)
		if values["id"] == nil || values["text"] == nil || values["audio.bytes"] == nil || *values["id"] == l.fixture.record.RowID {
			t.Fatal("held-out row absent or overlaps training")
		}
		payload := []byte(*values["audio.bytes"])
		// Admission is derived from this decoded record, within the same explicit
		// fixture numeric ceiling. It does not change silence/clipping policy.
		audio, _, err := media.DecodeAudio(t.Context(), payload, adapterAcceptanceMemory/4)
		testcheck.NoError(t, err)
		policy := l.policy
		policy.MaximumEncodedBytes, policy.MaximumSamples = uint64(len(payload)), uint64(len(audio.Samples))
		origin := dataset.AudioPayloadOrigin{Container: shard, Column: "audio.bytes", Row: &row}
		inspection, err := dataset.InspectAudio(t.Context(), l.store, payload, origin, policy)
		testcheck.NoError(t, err)
		name := *values["id"]
		speaker, _, found := strings.Cut(name, "-")
		if !found || speaker == "" {
			t.Fatal("held-out source has no speaker identifier")
		}
		suite.Cases = append(suite.Cases, evaluation.TranscriptionCase{Name: name, Group: "speaker-" + speaker, Source: inspection.Signal.Source,
			Reference: *values["text"], SampleCount: uint64(len(audio.Samples)), SampleRate: audio.Format.SampleRate})
		corpus.inputs = append(corpus.inputs, evaluation.TranscriptionResourceInput{Name: name, Reference: dataset.AudioPayloadReference{Path: path, Audio: inspection.Signal.Source.Audio, Origin: origin}, Policy: policy})
	}
	corpus.suite = suite
	corpus.compiled = testcheck.Must(evaluation.CompileTranscription(suite))(t)
	return corpus
}

func (corpus lifecycleCorpus) evaluate(t *testing.T, l *adapterLifecycle, definition recipe.Definition, binding recipecontract.SpeechRunBinding) evaluation.TranscriptionResourceReport {
	t.Helper()
	metadata, err := modelrecipe.PublishTaskModelDefinition(t.Context(), l.store, definition.ID)
	testcheck.NoError(t, err)
	environment := testcheck.Must(runrecord.RequireEnvironment(t.Context(), l.store, binding.Environment))(t)
	plan, err := evaluation.BindTranscription(corpus.compiled, evaluation.ExactAuthorities{ModelDefinition: metadata, RuntimeRecipe: definition.ID,
		CodeCommit: binding.CodeCommit, Environment: environment, Execution: evaluation.ExecutionPolicy{Lifecycle: evaluation.LifecycleResident}})
	testcheck.NoError(t, err)
	report, err := evaluation.EvaluateTranscriptionResources(t.Context(), l.store, corpus.compiled, plan, definition.Model, corpus.inputs,
		evaluation.TranscriptionResourceOptions{TimedRuns: 1}, adapterAcceptanceMemory, speechrecognition.LoadTranscription)
	testcheck.NoError(t, err)
	if report.Summary.Runs != uint64(len(corpus.inputs)) || report.QualityScore.Utterances == 0 || report.Summary.InferenceFailures != 0 {
		t.Fatalf("held-out execution denominator: %+v", report.Summary)
	}
	quality, err := evaluation.RequireTranscriptionReport(t.Context(), l.store, report.Quality)
	if err != nil || quality.Overall != report.QualityScore {
		t.Fatalf("persisted quality replay: %v", err)
	}
	for _, measurement := range report.Executions {
		if !measurement.Attempt.Valid() || !measurement.Observation.Valid() || measurement.WallNS == 0 {
			t.Fatal("unmeasured execution")
		}
		run, err := runrecord.RequireExactRun(t.Context(), l.store, measurement.Run)
		if err != nil || run.Recipe != definition.ID || !slices.Contains(run.Inputs, report.Dataset) || !slices.Contains(run.Inputs, report.Split) {
			t.Fatalf("held-out run lineage: %v", err)
		}
	}
	return report
}

func TestASRCPUClosedLoop(t *testing.T) {
	t.Parallel()
	l := newAdapterLifecycle(t)
	reference, _ := loadVADReference(t)
	vad := publishVADLifecycle(t, reference.Models[0], l.store)
	activity, err := recipe.RequireDefinition(t.Context(), l.store, vad.recipe)
	testcheck.NoError(t, err)
	compose := func(base recipe.Definition) recipe.Definition {
		definition := testcheck.Must(modelrecipe.SegmentedTranscriptionDefinition(base, activity))(t)
		if _, _, err := modelrecipe.PublishCandidate(t.Context(), l.store, "lifecycle/recipe/"+definition.ID.String(), definition); err != nil {
			t.Fatal(err)
		}
		return definition
	}
	base := compose(l.base)
	corpus := lifecycleHeldout(t, l, "testdata/lifecycle_heldout.json")
	environment, err := runrecord.CurrentEnvironment("cpu", "go-host")
	testcheck.NoError(t, err)
	content, err := environment.Content()
	l.content(t, content, err)
	binding := recipecontract.SpeechRunBinding{CodeCommit: strings.TrimSpace(baselineCommand(t, l.fixture.root, "git", "rev-parse", "HEAD")), Environment: environment.ID}
	before := corpus.evaluate(t, l, base, binding)
	initial := adapterWeights(t, l.adapter, l.binding)
	checkpoint, directory := verifyAdapterResume(t, l)
	if slices.Equal(initial, adapterWeights(t, l.adapter, l.binding)) || checkpoint.Stream.Position == 0 {
		t.Fatal("training performed no update")
	}
	batch, err := checkpoint.Batch("lifecycle/checkpoint", directory)
	l.commit(t, batch, err)
	adapted, err := modelrecipe.AdaptedTranscriptionDefinition(l.base, checkpoint.ID())
	testcheck.NoError(t, err)
	if _, _, err := modelrecipe.PublishCandidate(t.Context(), l.store, "lifecycle/adapted", adapted); err != nil {
		t.Fatal(err)
	}
	trained := compose(adapted)
	testcheck.NoError(t, l.store.Close())
	l.store = testcheck.Must(overgodb.Open(l.storePath))(t)
	after := corpus.evaluate(t, l, trained, binding)
	if before.Dataset != after.Dataset || before.Split != after.Split || before.Model != after.Model {
		t.Fatal("comparison authorities differ")
	}
	comparison, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-cpu-lifecycle-comparison/v1"}, struct {
		Baseline, Candidate, Checkpoint artifact.ID
		Promoted                        bool
	}{before.ID, after.ID, checkpoint.ID(), false})
	testcheck.NoError(t, err)
	l.commit(t, artifact.Batch{Key: "lifecycle/comparison", Contents: []artifact.Content{comparison}, Lineage: artifact.DependencyLineage(comparison.Descriptor.ID, before.ID, after.ID, checkpoint.ID(), l.spec.Dataset, l.spec.Split)}, nil)
	// The lifecycle's HTTP and recovery assertions follow this same reloaded
	// candidate; no quality observation elects it in the canonical user store.
	verifyLifecycleHTTP(t, l, corpus, trained, after, binding)
	t.Logf("CPU lifecycle: training rows=1 exact resumed updates=3 held-out rows=%d; WER before=%g after=%g RTF before=%g after=%g; fresh inference, dataset/adapter/segmentation/evaluation/HTTP lineage; no promotion, full-benchmark, process-peak, speedup or GPU claim", len(corpus.inputs), before.QualityScore.WordErrorRate, after.QualityScore.WordErrorRate, before.Summary.RealTimeFactor, after.Summary.RealTimeFactor)
}

func verifyLifecycleHTTP(t *testing.T, l *adapterLifecycle, corpus lifecycleCorpus, definition recipe.Definition, report evaluation.TranscriptionResourceReport, binding recipecontract.SpeechRunBinding) {
	t.Helper()
	input := corpus.inputs[0]
	source, err := dataset.NewAudioPayloadReader(adapterAcceptanceMemory)
	testcheck.NoError(t, err)
	defer source.Close()
	payload, err := source.Read(t.Context(), input.Reference, input.Policy.MaximumEncodedBytes)
	testcheck.NoError(t, err)
	expected, err := recipecontract.RequireTranscription(t.Context(), l.store, report.Executions[0].Output)
	testcheck.NoError(t, err)
	handler := newAudioHTTPFixture(t, l.store, definition, input.Policy, binding.CodeCommit)
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, audioHTTPRequest(t, definition, payload, true))
	var actual struct {
		Text string `json:"text"`
	}
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &actual) != nil || actual.Text != expected.Text {
		t.Fatalf("reloaded trained HTTP response %d: %s", response.Code, response.Body)
	}
	response = httptest.NewRecorder()
	handler.ServeHTTP(response, audioHTTPRequest(t, definition, payload, false))
	if response.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated trained route: %d", response.Code)
	}
	statuses := audioHTTPOperations(t, handler)
	if len(statuses) != 1 || statuses[0].State != operation.StateCompleted || statuses[0].Recipe != definition.ID || statuses[0].Run == nil {
		t.Fatal("HTTP operation did not complete under the adapted recipe")
	}
	run, err := runrecord.RequireExactRun(t.Context(), l.store, *statuses[0].Run)
	if err != nil || run.Recipe != definition.ID || !slices.Contains(run.Inputs, expected.Source.Audio) || len(run.Outputs) != 1 {
		t.Fatalf("HTTP run lost source/recipe lineage: %v", err)
	}
}
