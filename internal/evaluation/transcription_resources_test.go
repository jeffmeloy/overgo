package evaluation

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/audiodsp"
	"overgo/internal/dataset"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/speechrecognition"
	"overgo/internal/speechrecognitiontest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type transcriptionResourceFixture struct {
	store       artifact.Repository
	compiled    TranscriptionPlan
	plan        Plan
	model       artifact.ID
	environment runrecord.Environment
	inputs      []TranscriptionResourceInput
}

func TestTranscriptionResourceEvidenceContract(t *testing.T) {
	t.Parallel()
	t.Run("native-execution-and-measurement-scope", testTranscriptionResourcesNativeExecution)
	t.Run("refused-input-denominators", testTranscriptionResourcesFailureDenominators)
	t.Run("stable-output-required", testTranscriptionResourcesStableOutput)
	t.Run("unknown-not-zero", testTranscriptionResourcesUnknownCounters)
	t.Run("repeated-and-mismatched-attempts", testTranscriptionResourcesRunAuthority)
	t.Run("model-definition-mismatch", testTranscriptionResourcesModelMismatch)
	t.Run("profiling-refused-before-side-effects", testTranscriptionResourcesProfileRefusal)
}

func testTranscriptionResourcesNativeExecution(t *testing.T) {
	fixture := newTranscriptionResourceFixture(t)
	report := testcheck.Must(EvaluateTranscriptionResources(t.Context(), fixture.store, fixture.compiled, fixture.plan,
		fixture.model, fixture.inputs, TranscriptionResourceOptions{WarmupRuns: 1, TimedRuns: 2}, 1<<20))(t)
	if report.Summary.Runs != 4 || len(report.Executions) != 6 ||
		report.Summary.AdmissionFailures != 0 || report.Summary.InferenceFailures != 0 ||
		report.QualityScore.SilentControls != 1 || report.QualityScore.SilentControlFailures != 0 || report.QualityScore.WordErrorRate != 0 ||
		report.QualityScore.CharacterErrorRate != 0 {
		t.Fatalf("native report = %+v", report)
	}
	if report.Load.WallNS == 0 || report.Summary.WallSeconds <= 0 || report.Summary.RealTimeFactor <= 0 {
		t.Fatalf("missing measured time: %+v", report)
	}
	attempts := make(map[artifact.ID]bool)
	var wall, recorded, tail, allocations uint64
	for _, measurement := range report.Executions {
		if attempts[measurement.Attempt] {
			t.Fatalf("repeated attempt %s", measurement.Attempt)
		}
		attempts[measurement.Attempt] = true
		run := testcheck.Must(runrecord.RequireExactRun(t.Context(), fixture.store, measurement.Run))(t)
		if measurement.WallNS < run.MeasuredNS || measurement.RecordedWorkNS != run.MeasuredNS ||
			measurement.RecordedWorkNS+measurement.UnrecordedNS != measurement.WallNS {
			t.Fatalf("different timing scopes: %+v, run %+v", measurement, run)
		}
		if !measurement.Warmup {
			wall += measurement.WallNS
			recorded += measurement.RecordedWorkNS
			tail += measurement.UnrecordedNS
			allocations += measurement.ProcessAllocations
		}
		observation := testcheck.Must(runrecord.RequireObservationChunkSummary(t.Context(), fixture.store, measurement.Observation))(t)
		value, known := observation.Aggregate.Measure(runrecord.ResourceWallNS)
		inputBytes, inputKnown := observation.Aggregate.Measure(runrecord.ResourceInputBytes)
		_, peakKnown := observation.Aggregate.Measure(runrecord.ResourcePeakHostBytes)
		if !known || value != measurement.WallNS || !inputKnown || inputBytes == 0 ||
			peakKnown || observation.Aggregate.Interactions != nil {
			t.Fatalf("misclassified observation: %+v", observation)
		}
		if run.Outcome == runrecord.OutcomeSucceeded {
			output, err := speechrecognition.RequireTranscription(t.Context(), fixture.store, measurement.Output)
			if err != nil || output.Text != "x" {
				t.Fatalf("native output %+v: %v", output, err)
			}
		}
	}
	for _, pair := range [][2]float64{
		{report.Summary.WallSeconds, float64(wall) / 1e9},
		{report.Summary.RecordedWorkSeconds, float64(recorded) / 1e9},
		{report.Summary.UnrecordedSeconds, float64(tail) / 1e9},
	} {
		if math.Abs(pair[0]-pair[1]) > 1e-12 {
			t.Fatalf("summary span mismatch %v", pair)
		}
	}
	if report.Summary.ProcessAllocations != allocations {
		t.Fatal("allocation denominator differs")
	}
	for _, metric := range report.Metrics {
		if strings.Contains(metric.Name, "peak") {
			t.Fatalf("unobserved peak metric %+v", metric)
		}
	}
	content, found, err := artifact.ReadContent(t.Context(), fixture.store, report.ID)
	if err != nil || !found || content.Descriptor.Schema != transcriptionResourceReportSchema {
		t.Fatalf("report persistence: found=%t err=%v", found, err)
	}
	if strings.Contains(string(content.Data), "peak_host_bytes") || strings.Contains(string(content.Data), "\"interactions\"") {
		t.Fatal("report invents unavailable evidence")
	}
	repeated, err := EvaluateTranscriptionResources(t.Context(), fixture.store, fixture.compiled, fixture.plan,
		fixture.model, fixture.inputs, TranscriptionResourceOptions{TimedRuns: 1}, 1<<20)
	if err != nil || repeated.Summary.Runs != 2 {
		t.Fatalf("second evaluation must publish new measurements: %v", err)
	}
}

func testTranscriptionResourcesStableOutput(t *testing.T) {
	stable := transcriptionExecutionSignature{outcome: runrecord.OutcomeSucceeded, output: testutil.ArtifactID(t, artifact.KindOutput, "stable")}
	for _, changed := range []transcriptionExecutionSignature{
		{outcome: runrecord.OutcomeSucceeded, output: testutil.ArtifactID(t, artifact.KindOutput, "changed")},
		{outcome: runrecord.OutcomeFailed, failure: speechrecognition.AudioAdmissionFailure},
	} {
		signatures := make(map[string]transcriptionExecutionSignature)
		testcheck.NoError(t, recordTranscriptionResourceSignature(signatures, "case", stable))
		testcheck.NoError(t, recordTranscriptionResourceSignature(signatures, "case", stable))
		if err := recordTranscriptionResourceSignature(signatures, "case", changed); err == nil {
			t.Fatal("unstable execution accepted")
		}
	}
}

func testTranscriptionResourcesFailureDenominators(t *testing.T) {
	fixture := newTranscriptionResourceFixture(t)
	suite := fixture.compiled.suite
	suite.Cases = slices.Clone(suite.Cases)
	for index := range suite.Cases {
		if suite.Cases[index].SilentControl {
			suite.Cases[index].SilentControl = false
			suite.Cases[index].Reference = "x"
		}
	}
	compiled := testcheck.Must(CompileTranscription(suite))(t)
	plan := testcheck.Must(BindTranscription(compiled, ExactAuthorities{
		ModelDefinition: fixture.plan.body.ModelDefinition, RuntimeRecipe: fixture.plan.body.RuntimeRecipe,
		CodeCommit: fixture.plan.body.CodeCommit, Environment: fixture.environment,
		Execution: ExecutionPolicy{Lifecycle: LifecycleResident},
	}))(t)
	report := testcheck.Must(EvaluateTranscriptionResources(t.Context(), fixture.store, compiled, plan,
		fixture.model, fixture.inputs, TranscriptionResourceOptions{TimedRuns: 1}, 1<<20))(t)
	if report.Summary.Runs != 2 || report.Summary.AdmissionFailures != 1 || report.QualityScore.AdmissionFailures != 1 ||
		report.QualityScore.WordErrorRate != .5 || report.QualityScore.CharacterErrorRate != .5 {
		t.Fatalf("refused sample disappeared from denominator: %+v", report)
	}
}

func testTranscriptionResourcesUnknownCounters(t *testing.T) {
	fixture := newTranscriptionResourceFixture(t)
	attempt := testutil.ArtifactID(t, artifact.KindRun, "observed zero wall")
	fitness := testcheck.Must(transcriptionResourceFitness(fixture.plan, fixture.model, attempt, 0))(t)
	wall, known := fitness.Measure(runrecord.ResourceWallNS)
	_, peakKnown := fitness.Measure(runrecord.ResourcePeakHostBytes)
	if !known || wall != 0 || peakKnown || fitness.Interactions != nil {
		t.Fatalf("unknown differs from observed zero: %+v", fitness)
	}
}

func testTranscriptionResourcesRunAuthority(t *testing.T) {
	fixture := newTranscriptionResourceFixture(t)
	testCase := fixture.compiled.suite.Cases[0]
	run := testcheck.Must(runrecord.NewBoundRun(fixture.plan.body.RuntimeRecipe, runrecord.OutcomeFailed,
		[]artifact.ID{fixture.model, fixture.plan.body.Dataset, fixture.plan.body.Split, testCase.Source.Audio, testCase.Source.Profile},
		nil, speechrecognition.AudioAdmissionFailure, fixture.plan.body.CodeCommit, fixture.plan.body.Environment, 1, nil))(t)
	testcheck.NoError(t, validateTranscriptionResourceRun(run, fixture.plan, fixture.model, testCase))
	testcheck.NoError(t, publishPlanAuthorities(t.Context(), fixture.store, fixture.plan, nil))
	batch := testcheck.Must(run.Batch("resource-fixture/run"))(t)
	if _, err := artifact.CommitBatch(t.Context(), fixture.store, batch); err != nil {
		t.Fatal(err)
	}
	load := testcheck.Must(publishTranscriptionLoadMeasurement(t.Context(), fixture.store, fixture.plan, fixture.model, 1,
		transcriptionMemoryBoundary{}, transcriptionMemoryBoundary{}))(t)
	measurement := transcriptionResourceMeasurement{Name: testCase.Name, Run: run.ID, WallNS: 1, Outcome: run.Outcome, Failure: run.Failure}
	seen := make(map[string]bool)
	first, _, err := publishTranscriptionExecutionMeasurement(t.Context(), fixture.store, fixture.plan, fixture.model, load.Attempt, 1, measurement, seen)
	testcheck.NoError(t, err)
	measurement.WallNS++
	if _, _, err := publishTranscriptionExecutionMeasurement(t.Context(), fixture.store, fixture.plan, fixture.model, load.Attempt, 1, measurement, seen); err == nil {
		t.Fatal("duplicate repetition accepted")
	}
	measurement.Repetition++
	second, _, err := publishTranscriptionExecutionMeasurement(t.Context(), fixture.store, fixture.plan, fixture.model, load.Attempt, 1, measurement, seen)
	if err != nil || first == second {
		t.Fatalf("equal run content must allow distinct measured repetitions: %v", err)
	}
	for _, mutate := range []func(*runrecord.Run){
		func(r *runrecord.Run) { r.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "foreign") },
		func(r *runrecord.Run) { r.CodeCommit = strings.Repeat("a", len(transcriptionTestCommit)) },
		func(r *runrecord.Run) { r.Environment = testutil.ArtifactID(t, artifact.KindEvidence, "foreign") },
		func(r *runrecord.Run) {
			r.Inputs = slices.DeleteFunc(slices.Clone(r.Inputs), func(id artifact.ID) bool { return id == fixture.model })
		},
		func(r *runrecord.Run) { r.ID = artifact.ID{} },
	} {
		changed := run
		mutate(&changed)
		if err := validateTranscriptionResourceRun(changed, fixture.plan, fixture.model, testCase); err == nil {
			t.Fatalf("foreign run accepted %+v", changed)
		}
	}
}

func testTranscriptionResourcesModelMismatch(t *testing.T) {
	fixture := newTranscriptionResourceFixture(t)
	other := testutil.ArtifactID(t, artifact.KindModel, "foreign model")
	if _, err := EvaluateTranscriptionResources(t.Context(), fixture.store, fixture.compiled, fixture.plan,
		other, fixture.inputs, TranscriptionResourceOptions{TimedRuns: 1}, 1<<20); err == nil {
		t.Fatalf("model mismatch: %v", err)
	}
	if err := modelrecipe.RequireModelDefinitionBinding(t.Context(), fixture.store, fixture.plan.body.ModelDefinition,
		fixture.model, testutil.ArtifactID(t, artifact.KindRecipe, "foreign execution")); err == nil {
		t.Fatal("task definition accepted a different runtime recipe")
	}
	if _, err := EvaluateTranscriptionResources(t.Context(), fixture.store, fixture.compiled, fixture.plan,
		fixture.model, fixture.inputs, TranscriptionResourceOptions{TimedRuns: 1}, 0); err == nil {
		t.Fatal("absent memory bound accepted")
	}
}

func testTranscriptionResourcesProfileRefusal(t *testing.T) {
	profile := filepath.Join(t.TempDir(), "profile.pprof")
	output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: "go", Args: []string{"run", "../../cmd/evaluate",
		"-transcription-resource-manifest", filepath.Join(t.TempDir(), "absent.json"), "-cpuprofile", profile}})
	if err == nil || !strings.Contains(string(output), "CPU profiling is not allowed during timed transcription evaluation") {
		t.Fatalf("profile refusal: %v\n%s", err, output)
	}
	if _, err := os.Stat(profile); !os.IsNotExist(err) {
		t.Fatalf("profile created before refusal: %v", err)
	}
}

func newTranscriptionResourceFixture(t *testing.T) transcriptionResourceFixture {
	t.Helper()
	roots, store := overgodbtest.DataRoot(t)
	data := testcheck.Must(os.ReadFile("../speechrecognition/testdata/encoder.json"))(t)
	var captured struct {
		Declaration speechrecognition.Declaration `json:"declaration"`
		Weights     map[string]struct {
			Shape  []int     `json:"shape"`
			Values []float32 `json:"values"`
		} `json:"weights"`
	}
	testcheck.NoError(t, json.Unmarshal(data, &captured))
	values, shapes := make(map[string][]float32), make(map[string][]int)
	for name, weight := range captured.Weights {
		values[name], shapes[name] = weight.Values, weight.Shape
	}
	modelDir := filepath.Join(roots.Models, "speech-encoder")
	testcheck.NoError(t, os.MkdirAll(modelDir, 0o700))
	testcheck.NoError(t, safetensors.Save(filepath.Join(modelDir, "model.safetensors"), values, shapes, nil))
	for name, body := range map[string]string{
		"config.json":    `{"model_type":"fixture"}`,
		"tokenizer.json": `{"added_tokens":[],"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"x":3,"y":4},"merges":[],"byte_fallback":false}}`,
	} {
		testcheck.NoError(t, os.WriteFile(filepath.Join(modelDir, name), []byte(body), 0o600))
	}
	frontend := audiodsp.FrontendConfig{
		SampleRate: 16000, Geometry: recipecontract.AudioFrameGeometry{WindowSamples: 4, HopSamples: 2, FeatureBins: 4},
		FFTLength: 16, FrameSpan: 4, Padding: "zero", Window: "rectangular",
		Mel: audiodsp.MelConfig{Scale: "htk", MinFrequency: 20, MaxFrequency: 7000},
		Log: audiodsp.LogConfig{Power: true, Base: "natural", GuardMode: "clamp", Guard: 1e-8, Scale: 1},
	}
	profile := testcheck.Must(speechrecognition.NewExecutionProfile(speechrecognition.ExecutionProfile{Frontend: frontend,
		Grouping: audiodsp.GroupedFeatureConfig{StackFrames: 1, FinalFrameSamples: 4}, Encoder: captured.Declaration, BlankToken: 0, Language: "en"}))(t)
	definition := speechrecognitiontest.PublishModel(t, store, modelDir, profile)
	policy := dataset.AudioInspectionPolicy{
		MaximumEncodedBytes: 1 << 20, MaximumSamples: 1 << 16, ClipThreshold: .999,
		Admission: recipecontract.AudioAdmissionPolicy{MinimumChannels: 1, MaximumChannels: 1,
			SilenceRMSThreshold: .001, MaximumAbsoluteDCOffset: .1},
	}
	metadata := testcheck.Must(modelrecipe.PublishTaskModelDefinition(t.Context(), store, definition.ID))(t)
	datasetID := testutil.ArtifactID(t, artifact.KindDataset, "resource corpus")
	splitID := testutil.ArtifactID(t, artifact.KindDatasetShard, "resource split")
	environment := planEnvironment(t, "resource CPU")
	batch := artifact.Batch{Key: "resource-fixture/authorities", Artifacts: []artifact.Descriptor{{ID: datasetID}, {ID: splitID}}}
	if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	var cases []TranscriptionCase
	var inputs []TranscriptionResourceInput
	for _, name := range []string{"speech", "silence"} {
		wave, sampleCount := speechrecognitiontest.Wave(t, name == "silence")
		id := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, wave))(t)
		batch := artifact.Batch{Key: "resource-fixture/" + name, Artifacts: []artifact.Descriptor{{ID: id, Size: uint64(len(wave))}}}
		if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
			t.Fatal(err)
		}
		origin := dataset.AudioPayloadOrigin{Container: id}
		inspection := testcheck.Must(dataset.InspectAudio(t.Context(), store, wave, origin, policy))(t)
		reference := "x"
		if name == "silence" {
			reference = ""
		}
		cases = append(cases, TranscriptionCase{Name: name, Group: "fixture", Source: inspection.Signal.Source,
			Reference: reference, SampleCount: sampleCount, SampleRate: 16000, SilentControl: name == "silence"})
		path := filepath.Join(roots.Datasets, name+".wav")
		testcheck.NoError(t, os.WriteFile(path, wave, 0600))
		inputs = append(inputs, TranscriptionResourceInput{Name: name, Policy: policy,
			Reference: dataset.AudioPayloadReference{Path: path, Audio: id, Origin: origin}})
	}
	compiled := testcheck.Must(CompileTranscription(TranscriptionSuite{
		Kind: TranscriptionKind, Schema: "fixture/resource/v2", Source: "small encoder oracle and deterministic PCM controls",
		Dataset: datasetID, Split: splitID, Normalization: []TranscriptionNormalization{TranscriptionCollapseWhitespace}, Cases: cases,
	}))(t)
	plan := testcheck.Must(BindTranscription(compiled, ExactAuthorities{ModelDefinition: metadata, RuntimeRecipe: definition.ID,
		CodeCommit: transcriptionTestCommit, Environment: environment, Execution: ExecutionPolicy{Lifecycle: LifecycleResident}}))(t)
	return transcriptionResourceFixture{store: store, compiled: compiled, plan: plan, model: definition.Model, environment: environment, inputs: inputs}
}
