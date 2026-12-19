package server

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/audiodsp"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/speechrecognition"
	"overgo/internal/speechrecognitiontest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

const transcriptionHTTPCommit = "0123456789abcdef0123456789abcdef01234567"

func TestTranscriptionPolicyAndModelBindings(t *testing.T) {
	t.Parallel()
	fixture := newTranscriptionHTTPFixture(t, nil)
	policy := fixture.workspace.policy
	path := filepath.Join(t.TempDir(), "policy.json")
	for _, pinned := range []bool{true, false} {
		candidate := policy
		if !pinned {
			candidate.Recipe = artifact.ID{}
		}
		data, err := json.Marshal(candidate)
		testcheck.NoError(t, err)
		testcheck.NoError(t, os.WriteFile(path, data, 0o600))
		loaded, err := LoadTranscriptionPolicy(path)
		if err != nil || loaded != candidate {
			t.Fatalf("policy pin=%t changed: %v", pinned, err)
		}
		if !pinned {
			if _, err := NewTranscriptionWorkspace(t.Context(), fixture.store, loaded, transcriptionHTTPCommit); err == nil {
				t.Fatal("an unbound file policy became an executable workspace")
			}
		}
	}
	model := fixture.workspace.program.Definition().Model
	fixture.handler.config.ModelID = "served-audio"
	fixture.handler.modelArtifact = model
	for _, selector := range []string{policy.Recipe.String(), model.String(), "served-audio"} {
		response := httptest.NewRecorder()
		fixture.handler.ServeHTTP(response, fixture.request(t, fixture.wave, map[string]string{"model": selector}))
		if response.Code != http.StatusOK {
			t.Fatalf("bound selector %s: HTTP=%d %s", selector, response.Code, response.Body)
		}
	}
	fixture.handler.modelArtifact = testutil.ArtifactID(t, artifact.KindModel, "unrelated-served-model")
	response := httptest.NewRecorder()
	fixture.handler.ServeHTTP(response, fixture.request(t, fixture.wave, map[string]string{"model": "served-audio"}))
	if response.Code != http.StatusBadRequest {
		t.Fatal("display alias silently selected an unrelated transcription recipe")
	}
}

type transcriptionHTTPFixture struct {
	handler   *Handler
	workspace *TranscriptionWorkspace
	store     *overgodb.Store
	storePath string
	wave      []byte
}

// publishTranscriptionFixture writes the small captured encoder fixture inside
// store's managed models directory and publishes it through speechrecognitiontest.
func publishTranscriptionFixture(t *testing.T, store *overgodb.Store, oraclePath string) speechrecognitiontest.Fixture {
	t.Helper()
	data := testcheck.Must(os.ReadFile(oraclePath))(t)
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
	modelsDir := store.DataRoots().Models
	testcheck.NoError(t, os.MkdirAll(modelsDir, 0o755))
	directory := testcheck.Must(os.MkdirTemp(modelsDir, "speech-fixture-*"))(t)
	testcheck.NoError(t, safetensors.Save(filepath.Join(directory, "model.safetensors"), values, shapes, nil))
	for name, body := range map[string]string{
		"config.json":    `{"model_type":"fixture"}`,
		"tokenizer.json": `{"added_tokens":[],"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"x":3,"y":4},"merges":[],"byte_fallback":false}}`,
	} {
		testcheck.NoError(t, os.WriteFile(filepath.Join(directory, name), []byte(body), 0o600))
	}
	frontend := audiodsp.FrontendConfig{
		SampleRate: 16000, Geometry: recipecontract.AudioFrameGeometry{WindowSamples: 4, HopSamples: 2, FeatureBins: 4},
		FFTLength: 16, FrameSpan: 4, Padding: "zero", Window: "rectangular",
		Mel: audiodsp.MelConfig{Scale: "htk", MinFrequency: 20, MaxFrequency: 7000},
		Log: audiodsp.LogConfig{Power: true, Base: "natural", GuardMode: "clamp", Guard: 1e-8, Scale: 1},
	}
	profile := testcheck.Must(speechrecognition.NewExecutionProfile(speechrecognition.ExecutionProfile{Frontend: frontend,
		Grouping: audiodsp.GroupedFeatureConfig{StackFrames: 1, FinalFrameSamples: 4}, Encoder: captured.Declaration, BlankToken: 0, Language: "en"}))(t)
	definition := speechrecognitiontest.PublishModel(t, store, directory, profile)
	return speechrecognitiontest.Fixture{Definition: definition, Policy: dataset.AudioInspectionPolicy{
		MaximumEncodedBytes: 1 << 20, MaximumSamples: 1 << 16, ClipThreshold: .999,
		Admission: recipecontract.AudioAdmissionPolicy{MinimumChannels: 1, MaximumChannels: 1,
			SilenceRMSThreshold: .001, MaximumAbsoluteDCOffset: .1},
	}}
}

// newNativeTranscriptionStore opens an isolated test store whose managed models
// directory links to the host data root's models so PublishNative can register
// the on-disk native streaming model under a managed:<role>/<relative> path.
func newNativeTranscriptionStore(t *testing.T) *overgodb.Store {
	t.Helper()
	realRoots := testcheck.Must(dataroot.Resolve())(t)
	roots := dataroot.ForBase(t.TempDir())
	for _, dir := range []string{roots.Checkpoints, roots.Datasets, roots.RoleRoot(dataroot.RoleReferences)} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
	testcheck.NoError(t, os.Symlink(realRoots.Models, roots.Models))
	return overgodbtest.Create(t, roots.Store)
}

func newTranscriptionHTTPFixture(t *testing.T, configure func(*TranscriptionPolicy)) transcriptionHTTPFixture {
	t.Helper()
	roots, store := overgodbtest.DataRoot(t)
	storePath := roots.Store
	fixture := publishTranscriptionFixture(t, store, "../speechrecognition/testdata/encoder.json")
	verification := testcheck.Must(modelrecipetest.PublishVerification(t.Context(), store, "transcription/fixture-verification", fixture.Definition.ID))(t)
	testcheck.NoError(t, modelrecipe.ActivateCapability(t.Context(), store, fixture.Definition, verification, recipe.EvidenceParity, "isolated HTTP fixture activation; not production model-quality evidence"))
	policy := TranscriptionPolicy{Recipe: fixture.Definition.ID, MemoryBytes: 1 << 20, Inspection: fixture.Policy}
	if configure != nil {
		configure(&policy)
	}
	workspace := testcheck.Must(NewTranscriptionWorkspace(t.Context(), store, policy, transcriptionHTTPCommit))(t)
	t.Cleanup(func() {
		if err := workspace.Close(context.WithoutCancel(t.Context())); err != nil {
			t.Error(err)
		}
	})
	handler := testcheck.Must(New(Config{Repository: store, APIKey: testAPIKey, Workflows: workspace}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = handler.Close() })
	// A co-hosted text model must never become the ASR observation's model.
	textModel := testutil.ArtifactID(t, artifact.KindModel, "unrelated text model")
	if _, err := store.Commit(t.Context(), artifact.Batch{Key: "transcription/text-model", Artifacts: []artifact.Descriptor{{ID: textModel}}}); err != nil {
		t.Fatal(err)
	}
	handler.modelArtifact = textModel
	wave, _ := speechrecognitiontest.Wave(t, false)
	return transcriptionHTTPFixture{handler: handler, workspace: workspace, store: store, storePath: storePath, wave: wave}
}

func (fixture transcriptionHTTPFixture) request(t *testing.T, data []byte, fields map[string]string) *http.Request {
	t.Helper()
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part := testcheck.Must(writer.CreateFormFile("file", "clip.wav"))(t)
	if _, err := part.Write(data); err != nil {
		t.Fatal(err)
	}
	if fields == nil {
		testcheck.NoError(t, writer.WriteField("model", fixture.workspace.policy.Recipe.String()))
	}
	for name, value := range fields {
		testcheck.NoError(t, writer.WriteField(name, value))
	}
	testcheck.NoError(t, writer.Close())
	request := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	request.Header.Set("Content-Type", writer.FormDataContentType())
	request.Header.Set("Authorization", "Bearer "+testAPIKey)
	return request
}

func TestAudioTranscriptionsAcceptance(t *testing.T) {
	t.Parallel()
	t.Run("native-cpu-and-repeat-lineage", testAudioTranscriptionsNative)
	t.Run("authentication-before-upload", testAudioTranscriptionsAuthentication)
	t.Run("invalid-input-and-controls", testAudioTranscriptionsInvalid)
	t.Run("upload-and-sample-bounds", testAudioTranscriptionsLimits)
	t.Run("cancelled-operation-releases-session", testAudioTranscriptionsCancellation)
	t.Run("flac-native-cpu", testAudioTranscriptionsFLAC)
	t.Run("recipe-admission-and-retirement", testAudioTranscriptionsLifecycle)
	t.Run("multipart-contract", testAudioTranscriptionsMultipart)
}

func testAudioTranscriptionsFLAC(t *testing.T) {
	t.Parallel()
	fixture := newTranscriptionHTTPFixture(t, nil)
	// Independently encoded and round-trip checked against Wave's 128 PCM samples:
	// SoundFile 0.14.0, libsndfile 1.2.2; SHA256
	// e5d8371b075ab406db365306e2ad28ddb5d3c11803fb2fe049cd1a19d6f33347.
	data := testcheck.Must(hex.DecodeString("664c6143000000221000100000006300006303e800f0000000804da079258be0ec51abb4c859ae07606e84000028200000007265666572656e6365206c6962464c414320312e342e3320323032333036323300000000fff86508007f8f4980000c3e2d407641000b4223c30382e5685280776b4bfeefb9cc295dd76b4bfeefb9cc295dd76b4bfeefb9cc295dd76b4bfeefb9cc295dd76b4bfeefb9cc295dd76b4bfeefb9cc295dd76b4bfeefb9cc295dd76b4bfeefb9c02971"))(t)
	response := httptest.NewRecorder()
	fixture.handler.ServeHTTP(response, fixture.request(t, data, map[string]string{
		"model": fixture.workspace.policy.Recipe.String(), "response_format": "json", "stream": "false",
	}))
	var output map[string]string
	if err := json.Unmarshal(response.Body.Bytes(), &output); err != nil || response.Code != http.StatusOK || output["text"] != "x" || len(output) != 1 {
		t.Fatalf("FLAC status=%d output=%s decode=%v", response.Code, response.Body, err)
	}
}

func testAudioTranscriptionsNative(t *testing.T) {
	t.Parallel()
	fixture := newTranscriptionHTTPFixture(t, nil)
	attempts := make(map[artifact.ID]bool)
	operations := make(map[artifact.ID]bool)
	for range 2 {
		response := httptest.NewRecorder()
		fixture.handler.ServeHTTP(response, fixture.request(t, fixture.wave, nil))
		var output map[string]string
		if err := json.Unmarshal(response.Body.Bytes(), &output); err != nil || response.Code != http.StatusOK || output["text"] != "x" || len(output) != 1 {
			t.Fatalf("status=%d output=%s decode=%v", response.Code, response.Body, err)
		}
	}
	statuses := fixture.handler.operations.List()
	if len(statuses) != 2 {
		t.Fatalf("operations=%d", len(statuses))
	}
	// Equal run contents may deduplicate when measured durations coincide.
	// Fresh requests require distinct operations and operation-bound attempts.
	for _, status := range statuses {
		if status.State != operation.StateCompleted || status.Run == nil || len(status.Outputs) != 2 || len(status.Attempts) != 1 || operations[status.ID] {
			t.Fatalf("incomplete or reused operation: %+v", status)
		}
		operations[status.ID] = true
		if attempts[status.Attempts[0]] {
			t.Fatalf("reused serving attempt: %s", status.Attempts[0])
		}
		attempts[status.Attempts[0]] = true
		run, err := runrecord.RequireExactRun(t.Context(), fixture.store, *status.Run)
		if err != nil || run.CodeCommit != transcriptionHTTPCommit || run.Recipe != fixture.workspace.policy.Recipe || run.Environment != fixture.workspace.environment {
			t.Fatalf("bound run=%+v err=%v", run, err)
		}
		transcription, err := recipecontract.RequireTranscription(t.Context(), fixture.store, status.Outputs[0])
		if err != nil || transcription.Text != "x" {
			t.Fatalf("stored transcription=%+v err=%v", transcription, err)
		}
		content, found, err := artifact.ReadContent(t.Context(), fixture.store, status.Attempts[0])
		if err != nil || !found {
			t.Fatalf("observation content: found=%t err=%v", found, err)
		}
		observation, err := runrecord.ParseServingObservation(content.Data)
		if err != nil || observation.Operation != status.ID || observation.Model != fixture.workspace.program.Definition().Model || observation.Recipe != run.Recipe || observation.Run != run.ID {
			t.Fatalf("wrong serving model/run: %+v err=%v", observation, err)
		}
		// The handler was opened with no environment of its own, so it observes under the process's; the run is
		// bound to the host's, and the attempt is recorded under the one that made it.
		if observation.Environment != run.Environment {
			t.Fatalf("the attempt is under environment %s, want %s, the one its run is bound to", observation.Environment, run.Environment)
		}
	}
}

func testAudioTranscriptionsAuthentication(t *testing.T) {
	t.Parallel()
	fixture := newTranscriptionHTTPFixture(t, nil)
	request := fixture.request(t, fixture.wave, nil)
	request.Header.Del("Authorization")
	response := httptest.NewRecorder()
	fixture.handler.ServeHTTP(response, request)
	id := testutil.ArtifactBytesID(t, artifact.KindFile, fixture.wave)
	_, found, err := fixture.store.Artifact(t.Context(), id)
	if response.Code != http.StatusUnauthorized || found || err != nil || len(fixture.handler.operations.List()) != 0 {
		t.Fatalf("unauthenticated side effect: status=%d found=%t err=%v", response.Code, found, err)
	}
}

func testAudioTranscriptionsInvalid(t *testing.T) {
	t.Parallel()
	fixture := newTranscriptionHTTPFixture(t, nil)
	for _, name := range []string{"language", "prompt", "timestamp_granularities[]", "temperature"} {
		t.Run(name, func(t *testing.T) {
			response := httptest.NewRecorder()
			fixture.handler.ServeHTTP(response, fixture.request(t, fixture.wave, map[string]string{
				"model": fixture.workspace.policy.Recipe.String(), name: "unsupported",
			}))
			if response.Code != http.StatusBadRequest {
				t.Fatalf("unsupported control: %d %s", response.Code, response.Body)
			}
		})
	}
	for _, fields := range []map[string]string{
		{}, {"model": "unconfigured"},
		{"model": fixture.workspace.policy.Recipe.String(), "stream": "true"},
		{"model": fixture.workspace.policy.Recipe.String(), "response_format": "verbose_json"},
	} {
		response := httptest.NewRecorder()
		fixture.handler.ServeHTTP(response, fixture.request(t, fixture.wave, fields))
		if response.Code != http.StatusBadRequest {
			t.Fatalf("invalid control: %d %s", response.Code, response.Body)
		}
	}
	if len(fixture.handler.operations.List()) != 0 {
		t.Fatal("invalid protocol controls reached execution")
	}
	for _, data := range [][]byte{nil, []byte("unsupported encoding"), fixture.wave[:len(fixture.wave)/2]} {
		response := httptest.NewRecorder()
		fixture.handler.ServeHTTP(response, fixture.request(t, data, nil))
		if response.Code != http.StatusBadRequest {
			t.Fatalf("invalid audio: %d %s", response.Code, response.Body)
		}
	}
}

func testAudioTranscriptionsLimits(t *testing.T) {
	t.Parallel()
	fixture := newTranscriptionHTTPFixture(t, func(policy *TranscriptionPolicy) { policy.Inspection.MaximumSamples = 1 })
	for _, test := range []struct {
		data []byte
		code int
	}{
		{fixture.wave, http.StatusBadRequest},
		{make([]byte, int(fixture.workspace.policy.Inspection.MaximumEncodedBytes)+1), http.StatusRequestEntityTooLarge},
		{make([]byte, maxMediaBytes+1), http.StatusRequestEntityTooLarge},
	} {
		response := httptest.NewRecorder()
		fixture.handler.ServeHTTP(response, fixture.request(t, test.data, nil))
		if response.Code != test.code {
			t.Fatalf("limit status=%d want=%d body=%s", response.Code, test.code, response.Body)
		}
	}
}

type observedTranscriptionWorkspace struct {
	*TranscriptionWorkspace
	entered chan artifact.ID
}

func (workspace observedTranscriptionWorkspace) ExecuteWorkflow(ctx context.Context, kind WorkflowKind, capability WorkflowCapability, raw json.RawMessage, reporter operation.Reporter) (operation.Completion, error) {
	workspace.entered <- reporter.OperationID()
	return workspace.TranscriptionWorkspace.ExecuteWorkflow(ctx, kind, capability, raw, reporter)
}

func testAudioTranscriptionsCancellation(t *testing.T) {
	t.Parallel()
	fixture := newTranscriptionHTTPFixture(t, nil)
	lease, err := fixture.workspace.sessions.Lease(t.Context())
	testcheck.NoError(t, err)
	defer lease.Release()
	entered := make(chan artifact.ID, 1)
	fixture.handler.config.Workflows = observedTranscriptionWorkspace{fixture.workspace, entered}
	ctx, cancel := context.WithCancelCause(t.Context())
	defer cancel(nil)
	request := fixture.request(t, fixture.wave, nil).WithContext(ctx)
	response := httptest.NewRecorder()
	done := make(chan struct{})
	go func() {
		fixture.handler.ServeHTTP(response, request)
		close(done)
	}()
	var id artifact.ID
	select {
	case id = <-entered:
	case <-t.Context().Done():
		t.Fatal("transcription operation never started")
	}
	cancel(context.Canceled)
	<-done
	status, err := fixture.handler.operations.Wait(t.Context(), id)
	if err != nil || status.State != operation.StateCancelled || status.Run == nil || response.Code == http.StatusOK {
		t.Fatalf("cancelled operation=%+v HTTP=%d err=%v", status, response.Code, err)
	}
	run, err := runrecord.RequireExactRun(t.Context(), fixture.store, *status.Run)
	if err != nil || run.Outcome != runrecord.OutcomeCancelled {
		t.Fatalf("cancelled run=%+v err=%v", run, err)
	}
	testcheck.NoError(t, lease.Release())
}

// TestResolverProbesAreReads holds two files a server reads of the data root to the read notes a covered run's credit
// is carried on (SQA-929): the transcription policy beside the store, read through the bounded reader every policy
// document and response file takes, and an evaluation suite under the datasets. A server that found neither notes
// where it asked for each, so a policy or a suite that arrives, or one read that changes, moves what the run is held
// by.
func TestResolverProbesAreReads(t *testing.T) {
	// Serial: the notes a process keeps are named by a setting of the process.
	roots, store := overgodbtest.DataRoot(t)
	base, notes := filepath.Dir(roots.Store), filepath.Join(t.TempDir(), "reads")
	testcheck.NoError(t, dataroot.StartReadNotes(notes, base))
	t.Setenv(dataroot.ReadsEnvironment, notes)
	if policy, err := LoadTranscriptionPolicy(roots.Destination(dataroot.TranscriptionPolicy)); err == nil {
		t.Fatalf("a transcription policy no file holds was read as %+v", policy)
	}
	model, definition := testutil.ArtifactID(t, artifact.KindModel, "model"), testutil.ArtifactID(t, artifact.KindModelDefinition, "definition")
	evaluated := testutil.ArtifactID(t, artifact.KindRecipe, "evaluation recipe")
	_, err := store.Commit(t.Context(), artifact.Batch{Key: "fixture/resolver-reads/evaluated", Artifacts: []artifact.Descriptor{{ID: model}, {ID: definition}, {ID: evaluated}}})
	testcheck.NoError(t, err)
	environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "fixture", Arch: "fixture", Device: "fixture", Backend: "fixture", Driver: "fixture"}))(t)
	identity := modelrecipe.ProgramIdentity{Model: model, Definition: definition, Recipe: evaluated}
	suite := filepath.Join(roots.Datasets, "suites", "absent.json")
	if _, err := NewEvaluationWorkspace(store, identity, environment, evaluationTestCommit, 1, []string{suite}); err == nil {
		t.Fatal("an evaluation suite no file holds was compiled")
	}
	noted := testcheck.Must(dataroot.ReadNotes(notes, base))(t)
	for _, want := range []string{"transcription_policy.json", "datasets/suites/absent.json"} {
		if !slices.Contains(noted, want) {
			t.Errorf("the asking after the absent %s is not noted; the notes are %q", want, noted)
		}
	}
}
