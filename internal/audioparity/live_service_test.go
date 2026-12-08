//go:build modeltest

package audioparity

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/audiodsp"
	"overgo/internal/dataset"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/modelswap"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/server"
	"overgo/internal/speechrecognition"
	"overgo/internal/speechrecognitiontest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowruntime"
)

// snapshotAudioSource captures a clean, independent source fixture for both
// real server execution and source-bound library acceptance: one commit of a
// shared clone holding exactly the checkout's working tree, made by git in an
// index of its own, and checked out. Candidate verification worktrees
// intentionally differ from HEAD; attributing their executable to that parent
// would falsify run provenance. The tests that build from it run in the models
// lane, where what they executed decides when they rerun, so nothing is copied
// in-process and no list of a build closure is kept. The fixture commit changes
// no campaign refs and no campaign worktree bytes.
func snapshotAudioSource(t *testing.T) (string, string) {
	t.Helper()
	root := testcheck.RepoRoot(t)
	directory := filepath.Join(t.TempDir(), "source")
	baselineCommand(t, root, "git", "clone", "--quiet", "--shared", "--no-checkout", root, directory)
	// The checkout's working tree, every file git does not ignore, becomes one commit of the fixture repository in an
	// index of its own: git reads the bytes, and the fixture's commit names exactly what the acceptances build.
	index := filepath.Join(t.TempDir(), "index")
	inFixture := func(arguments ...string) string {
		t.Helper()
		command := exec.CommandContext(t.Context(), "git", append([]string{"--git-dir", filepath.Join(directory, ".git"), "--work-tree", root}, arguments...)...)
		command.Env = append(os.Environ(), "GIT_INDEX_FILE="+index)
		output, err := command.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", arguments, err, output)
		}
		return strings.TrimSpace(string(output))
	}
	inFixture("read-tree", "HEAD")
	inFixture("add", "--all")
	tree := inFixture("write-tree")
	commit := inFixture("-c", "user.name=Audio source fixture", "-c", "user.email=audio-fixture@invalid", "-c", "commit.gpgsign=false",
		"commit-tree", tree, "-p", "HEAD", "-m", "Exact audio service candidate fixture")
	baselineCommand(t, directory, "git", "checkout", "--quiet", "--detach", commit)
	testcheck.Must(runrecord.VerifyingCommit(directory))(t)
	return directory, commit
}

func buildLiveASRServer(t *testing.T) (string, string, string) {
	t.Helper()
	directory, commit := snapshotAudioSource(t)
	binary := filepath.Join(t.TempDir(), "server.exe")
	testutil.SpawnsTheTree(t)
	baselineCommand(t, directory, "go", "build", "-buildvcs=true", "-trimpath", "-o", binary, "./cmd/server")
	return binary, directory, commit
}

type liveASRFixture struct {
	store              *overgodb.Store
	path, sourceCommit string
	definitions        []recipe.Definition
	inputs             [][]byte
	native             speechrecognitiontest.NativeFixture
	launcher           modelswap.ServerLauncher
	seenRuns           map[artifact.ID]bool
}

func newLiveASRFixture(t *testing.T) *liveASRFixture {
	t.Helper()
	previousLog := log.Writer()
	log.SetOutput(testutil.UnexpectedLog{Test: t})
	t.Cleanup(func() { log.SetOutput(previousLog) })
	binary, directory, commit := buildLiveASRServer(t)
	t.Setenv("OVERGO_API_KEY", audioHTTPFixtureKey)
	roots := newPrivateDataRoot(t)
	f := &liveASRFixture{path: roots.Store, sourceCommit: commit, seenRuns: make(map[artifact.ID]bool)}
	var err error
	f.store, err = overgodb.Create(f.path)
	testcheck.NoError(t, err)
	t.Cleanup(func() { f.store.Close() })
	ctc := loadCTCTrainingFixture(t)
	publication := audioPublication{store: f.store}
	base, _ := publication.publishTranscriptionBase(t, ctc)
	f.native = speechrecognitiontest.PublishNative(t, f.store)
	f.definitions = []recipe.Definition{base, f.native.Definition}
	f.inputs = [][]byte{ctc.payload, speechrecognitiontest.NativeWave(t, f.native.Clips[0].PCM, f.native.Profile.Frontend.SampleRate)}
	for _, definition := range f.definitions {
		verification := testcheck.Must(modelrecipetest.PublishVerification(t.Context(), f.store, "live-service/fixture/"+definition.ID.String(), definition.ID))(t)
		testcheck.NoError(t, modelrecipe.ActivateCapability(t.Context(), f.store, definition, verification, recipe.EvidenceParity, "isolated real-model serving acceptance, not production promotion"))
	}
	policyBytes, err := os.ReadFile("../dataset/testdata/audio_inspection_policy.json")
	testcheck.NoError(t, err)
	var inspection dataset.AudioInspectionPolicy
	testcheck.NoError(t, json.Unmarshal(policyBytes, &inspection))
	inspection.MaximumSamples = max(ctc.record.Samples, uint64(len(f.native.Clips[0].PCM)))
	inspection.MaximumEncodedBytes = uint64(max(len(f.inputs[0]), len(f.inputs[1])))
	policyBytes, err = json.Marshal(server.TranscriptionPolicy{MemoryBytes: adapterAcceptanceMemory, Inspection: inspection})
	testcheck.NoError(t, err)
	testcheck.NoError(t, os.WriteFile(filepath.Join(filepath.Dir(f.path), "transcription_policy.json"), policyBytes, 0o600))
	f.launcher = modelswap.ServerLauncher{Binary: binary, Store: f.path, Dir: directory}
	return f
}

func (f *liveASRFixture) proxy(t *testing.T) (*modelswap.Supervisor, *httptest.Server) {
	t.Helper()
	reader := testcheck.Must(overgodb.OpenReadOnly(f.path))(t)
	t.Cleanup(func() { reader.Close() })
	supervisor := testcheck.Must(modelswap.New(f.launcher, 0))(t)
	t.Cleanup(func() { supervisor.Close() })
	front := httptest.NewServer(&modelswap.Proxy{Supervisor: supervisor, Resolver: &modelswap.CatalogResolver{Store: reader, Limit: len(f.definitions)}})
	t.Cleanup(front.Close)
	return supervisor, front
}

func (f *liveASRFixture) transcribe(t *testing.T, front *httptest.Server, index int) string {
	t.Helper()
	definition := f.definitions[index]
	request := audioHTTPRequest(t, definition, f.inputs[index], true)
	request.RequestURI = ""
	request.URL.Scheme, request.URL.Host = "http", strings.TrimPrefix(front.URL, "http://")
	request.Host = request.URL.Host
	query := request.URL.Query()
	query.Set("swap", definition.Model.String())
	request.URL.RawQuery = query.Encode()
	ctx := t.Context()
	response, err := front.Client().Do(request.WithContext(ctx))
	testcheck.NoError(t, err)
	defer response.Body.Close()
	raw, err := io.ReadAll(response.Body)
	var output struct {
		Text string `json:"text"`
	}
	if err != nil || response.StatusCode != http.StatusOK || json.Unmarshal(raw, &output) != nil || output.Text == "" {
		t.Fatalf("transcription model=%s status=%d output=%s error=%v", definition.Model, response.StatusCode, raw, err)
	}
	return output.Text
}

func TestASRModelSwitchAcceptance(t *testing.T) {
	f := newLiveASRFixture(t)
	supervisor, front := f.proxy(t)
	baseline := make(map[int]string)
	for _, index := range []int{0, 1, 0} {
		text := f.transcribe(t, front, index)
		if previous, found := baseline[index]; found && text != previous {
			t.Fatalf("transcript changed after model restart: %q != %q", text, previous)
		}
		baseline[index] = text
		if current, ok := supervisor.Status(); !ok || current.Model != f.definitions[index].Model.String() {
			t.Fatal("proxy selected a different model identity")
		}
		f.assertRuns(t, front, f.definitions[index])
	}
	if baseline[1] != f.native.Clips[0].Offline {
		t.Fatalf("native transcript=%q want=%q", baseline[1], f.native.Clips[0].Offline)
	}
	testcheck.NoError(t, supervisor.Close())
	if _, running := supervisor.Status(); running {
		t.Fatal("closed supervisor retained a child")
	}
	f.rollback(t)
	f.refusedStartup(t)
	t.Logf("actual server CLI: 2 ASR models, exact switch/restart transcript, predecessor rollback, 2 refused startup policies and recovery; recipe/source attribution fixture=%s; no GPU, training, throughput or promotion claim", f.sourceCommit)
}

func (f *liveASRFixture) refusedStartup(t *testing.T) {
	t.Helper()
	path := filepath.Join(filepath.Dir(f.path), "transcription_policy.json")
	policy := testcheck.Must(server.LoadTranscriptionPolicy(path))(t)
	for _, test := range []struct {
		name   string
		mutate func(*server.TranscriptionPolicy)
	}{
		{"mismatched-recipe", func(policy *server.TranscriptionPolicy) { policy.Recipe = f.definitions[0].ID }},
		{"insufficient-memory", func(policy *server.TranscriptionPolicy) { policy.MemoryBytes = 1 }},
	} {
		t.Run(test.name, func(t *testing.T) {
			candidate := policy
			test.mutate(&candidate)
			data := testcheck.Must(json.Marshal(candidate))(t)
			testcheck.NoError(t, os.WriteFile(path, data, 0o600))
			supervisor, front := f.proxy(t)
			ctx := t.Context()
			request := testcheck.Must(http.NewRequestWithContext(ctx, http.MethodGet, front.URL+"/health?swap="+f.native.Definition.Model.String(), nil))(t)
			response := testcheck.Must(front.Client().Do(request))(t)
			response.Body.Close()
			if _, running := supervisor.Status(); response.StatusCode != http.StatusServiceUnavailable || running {
				t.Fatalf("invalid startup policy admitted: HTTP=%d running=%t", response.StatusCode, running)
			}
		})
	}
	data := testcheck.Must(json.Marshal(policy))(t)
	testcheck.NoError(t, os.WriteFile(path, data, 0o600))
	supervisor, recovered := f.proxy(t)
	if text := f.transcribe(t, recovered, 1); text != f.native.Clips[0].Offline {
		t.Fatal("startup refusal leaked resources or changed recovered output")
	}
	f.assertRuns(t, recovered, f.native.Definition)
	testcheck.NoError(t, supervisor.Close())
}

func (f *liveASRFixture) rollback(t *testing.T) {
	t.Helper()
	testcheck.NoError(t, f.store.Refresh(t.Context()))
	// The native capture requires masking the incomplete final hop. Publish a
	// valid but behaviorally incorrect successor to exercise retirement on an
	// actual preprocessing mismatch, not a fabricated model-load failure.
	broken := f.native.Profile
	broken.Frontend.MaskIncompleteHop = false
	broken, err := speechrecognition.NewExecutionProfile(broken)
	testcheck.NoError(t, err)
	location, err := artifact.AvailablePath(t.Context(), f.store, f.native.Definition.Model, artifact.LocationDirectory)
	testcheck.NoError(t, err)
	successor := speechrecognitiontest.PublishModel(t, f.store, location, broken)
	verification, err := modelrecipetest.PublishVerification(t.Context(), f.store, "live/rollback/successor", successor.ID)
	testcheck.NoError(t, err)
	testcheck.NoError(t, modelrecipe.ActivateCapability(t.Context(), f.store, successor, verification, recipe.EvidenceParity, "isolated successor for failed-boundary rollback; not production promotion"))
	started := time.Now()
	clip := f.native.Clips[0]
	for _, profile := range []speechrecognition.ExecutionProfile{f.native.Profile, broken} {
		frontend, err := audiodsp.NewFrontend(profile.Frontend, adapterAcceptanceMemory)
		testcheck.NoError(t, err)
		var workspace audiodsp.Workspace
		values, _, err := frontend.Process(t.Context(), [][]float32{clip.PCM}, profile.Frontend.SampleRate, &workspace, audiodsp.ProcessOptions{})
		testcheck.NoError(t, err)
		begin := uint64(len(clip.PCM)) / profile.Frontend.Geometry.HopSamples * uint64(profile.Frontend.Geometry.FeatureBins)
		if begin >= uint64(len(values)) {
			t.Fatal("rollback fixture has no incomplete hop")
		}
		mismatch := false
		for _, value := range values[begin:] {
			mismatch = mismatch || value != 0
		}
		if mismatch == profile.Frontend.MaskIncompleteHop {
			t.Fatal("native capture boundary did not distinguish successor from predecessor")
		}
	}
	duration := uint64(time.Since(started).Nanoseconds())
	environment, err := runrecord.CurrentEnvironment("cpu", "go")
	testcheck.NoError(t, err)
	publication := audioPublication{store: f.store}
	batch, err := environment.Batch("live/rollback/environment")
	publication.commit(t, batch, err)
	failed, err := runrecord.NewGateRecord(successor.ID, environment.ID, f.sourceCommit, runrecord.OutcomeFailed, "native-incomplete-hop-mismatch", duration,
		[]runrecord.GateStep{{Name: "native-incomplete-hop", Phase: runrecord.PhaseValidate, Outcome: runrecord.StepFailed, DurationNS: duration}})
	testcheck.NoError(t, err)
	batch, err = failed.Batch("live/rollback/failed-boundary")
	publication.commit(t, batch, err)
	testcheck.NoError(t, modelrecipe.RetireActiveCapability(t.Context(), f.store, successor, modelrecipe.Verification{Gate: failed.Result.ID, Run: failed.Run.ID}, "native capture's incomplete-hop mask differs"))
	fresh, err := modelrecipetest.PublishVerification(t.Context(), f.store, "live/rollback/predecessor-reverified", f.native.Definition.ID)
	testcheck.NoError(t, err)
	testcheck.NoError(t, modelrecipe.RollbackActivation(t.Context(), f.store, successor.Model, recipe.TaskTranscription, fresh, recipe.EvidenceParity, "restore native-capture-bound predecessor"))
	active, _, err := modelrecipe.ResolveActiveCapability(t.Context(), f.store, successor.Model, recipe.TaskTranscription)
	if err != nil || active.Definition.ID != f.native.Definition.ID {
		t.Fatalf("rollback active recipe=%s error=%v", active.Definition.ID, err)
	}
	if status, found, err := modelrecipe.Status(t.Context(), f.store, successor.ID); err != nil || !found || status != recipe.StatusSuperseded {
		t.Fatalf("retired successor history changed: %s %t %v", status, found, err)
	}
	supervisor, front := f.proxy(t)
	if text := f.transcribe(t, front, 1); text != clip.Offline {
		t.Fatal("rolled-back child did not restore native output")
	}
	f.assertRuns(t, front, f.native.Definition)
	testcheck.NoError(t, supervisor.Close())
}

func (f *liveASRFixture) assertRuns(t *testing.T, front *httptest.Server, definition recipe.Definition) {
	t.Helper()
	request := testcheck.Must(http.NewRequestWithContext(t.Context(), http.MethodGet, front.URL+"/operations", nil))(t)
	request.Header.Set("Authorization", "Bearer "+audioHTTPFixtureKey)
	response := testcheck.Must(front.Client().Do(request))(t)
	defer response.Body.Close()
	var statuses []operation.Status
	if err := json.NewDecoder(response.Body).Decode(&statuses); err != nil || response.StatusCode != http.StatusOK {
		t.Fatalf("operations HTTP=%d: %v", response.StatusCode, err)
	}
	testcheck.NoError(t, f.store.Refresh(t.Context()))
	found := false
	for _, status := range statuses {
		if status.Run == nil || status.State != operation.StateCompleted || f.seenRuns[*status.Run] {
			continue
		}
		run := testcheck.Must(runrecord.RequireExactRun(t.Context(), f.store, *status.Run))(t)
		if run.Recipe != definition.ID || status.Recipe != definition.ID || run.CodeCommit != f.sourceCommit || !run.Environment.Valid() || len(run.Outputs) == 0 {
			t.Fatalf("unbound served run: %+v", run)
		}
		transcript := testcheck.Must(speechrecognition.RequireTranscription(t.Context(), f.store, run.Outputs[0]))(t)
		for index, candidate := range f.definitions {
			if candidate.ID != definition.ID {
				continue
			}
			source, err := artifact.IdentifyBytes(artifact.KindFile, f.inputs[index])
			if err != nil || transcript.Source.Audio != source {
				t.Fatalf("served run changed source audio: %s != %s: %v", transcript.Source.Audio, source, err)
			}
		}
		f.seenRuns[run.ID] = true
		found = true
	}
	if !found {
		t.Fatalf("no completed source-bound run for %s", definition.ID)
	}
}

func TestASRLiveOperationsAcceptance(t *testing.T) {
	f := newLiveASRFixture(t)
	source, chunks := f.native.PublishStream(t, f.store, f.native.Clips[0], f.native.Profile.Frontend.SampleRate+1)
	supervisor, front := f.proxy(t)
	initial := struct {
		Model string `json:"model"`
		speechrecognition.StreamRequest
	}{Model: f.native.Definition.Model.String(), StreamRequest: speechrecognition.StreamRequest{Source: source}}
	// With no swap query, the proxy must route the opening envelope and return
	// created before this producer sends a chunk or closes its request body.
	client := openLiveASRStream(t, front, initial)
	defer client.close()
	first := client.send(t, chunks[0])
	current, running := supervisor.Status()
	if !running || current.Model != initial.Model {
		t.Fatal("live envelope started the wrong model")
	}
	other := f.definitions[0]
	location := testcheck.Must(artifact.AvailablePath(t.Context(), f.store, other.Model, artifact.LocationDirectory))(t)
	ctx, cancel := context.WithCancelCause(t.Context())
	swapped := make(chan error, 1)
	go func() {
		lease, err := supervisor.Acquire(ctx, modelswap.Servable{Name: filepath.Base(location), Model: other.Model.String(), Location: location})
		if lease != nil {
			lease.Release()
		}
		swapped <- err
	}()
	// A swap that did not wait for the open audio stream would answer with
	// success, which the cancelled result below refuses.
	cancel(context.Canceled)
	if err := <-swapped; !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled live swap: %v", err)
	}
	if after, running := supervisor.Status(); !running || after != current {
		t.Fatal("canceled swap replaced the streaming child")
	}
	client.close()
	testcheck.NoError(t, supervisor.Close())
	// A fresh supervisor and actual child restore the durable cursor. No old
	// Go object, predictor workspace or in-memory proxy state is reused.
	_, resumed := f.proxy(t)
	initial.Resume = first.Checkpoint
	client = openLiveASRStream(t, resumed, initial)
	defer client.close()
	var transcript strings.Builder
	transcript.WriteString(first.Transcript.Text)
	for _, chunk := range chunks[1:] {
		event := client.send(t, chunk)
		if event.Transcript.Recipe != f.native.Definition.ID || event.Transcript.Source != source {
			t.Fatal("resumed stream changed recipe or source")
		}
		transcript.WriteString(event.Transcript.Text)
	}
	client.close()
	if transcript.String() != f.native.Clips[0].Streaming {
		t.Fatalf("resumed child transcript=%q want=%q", transcript.String(), f.native.Clips[0].Streaming)
	}
	// Concurrent HTTP requests use the existing admission owner; their outputs
	// must be isolated even when recognizer execution is serialized by a lease.
	baseline := f.transcribe(t, resumed, 0)
	for range 2 {
		t.Run("concurrent-request", func(t *testing.T) {
			t.Parallel()
			if got := f.transcribe(t, resumed, 0); got != baseline {
				t.Fatalf("concurrent request changed transcript: %q != %q", got, baseline)
			}
		})
	}
	t.Logf("actual native child: %d live chunks, canceled pending swap, fresh-child checkpoint resume, 2 concurrent CTC requests; fixture source=%s; CPU only, no parallel-kernel or performance claim", len(chunks), f.sourceCommit)
}

type liveASREvent struct {
	Transcript speechrecognition.TranscriptionChunk `json:"transcript"`
	Checkpoint artifact.ID                          `json:"checkpoint"`
	Output     artifact.ID                          `json:"output"`
}

type liveASRStream struct {
	writer  *io.PipeWriter
	body    io.ReadCloser
	scanner *bufio.Scanner
	cancel  context.CancelFunc
}

func openLiveASRStream(t *testing.T, front *httptest.Server, initial any) *liveASRStream {
	t.Helper()
	ctx, cancelCause := context.WithCancelCause(t.Context())
	cancel := func() { cancelCause(context.Canceled) }
	reader, writer := io.Pipe()
	client := &liveASRStream{writer: writer, cancel: cancel}
	t.Cleanup(client.close)
	request := testcheck.Must(http.NewRequestWithContext(ctx, http.MethodPost, front.URL+"/v1/audio/transcriptions", reader))(t)
	request.Header.Set("Content-Type", "application/x-ndjson")
	request.Header.Set("Authorization", "Bearer "+audioHTTPFixtureKey)
	sent := make(chan error, 1)
	go func() { sent <- json.NewEncoder(writer).Encode(initial) }()
	response := testcheck.Must(front.Client().Do(request))(t)
	client.body = response.Body
	if response.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(response.Body)
		t.Fatalf("live startup HTTP=%d: %s", response.StatusCode, body)
	}
	if err := <-sent; err != nil {
		t.Fatal(err)
	}
	client.scanner = bufio.NewScanner(client.body)
	if name, _ := client.event(t); name != "created" {
		t.Fatal("live child did not acknowledge source before chunks")
	}
	return client
}

func (client *liveASRStream) event(t *testing.T) (string, []byte) {
	t.Helper()
	var name string
	for client.scanner.Scan() {
		line := client.scanner.Text()
		if value, ok := strings.CutPrefix(line, "event: "); ok {
			name = value
		}
		if value, ok := strings.CutPrefix(line, "data: "); ok {
			return name, []byte(value)
		}
	}
	t.Fatalf("live stream ended without event: %v", client.scanner.Err())
	return "", nil
}

func (client *liveASRStream) send(t *testing.T, chunk workflowruntime.AudioStreamChunk) liveASREvent {
	t.Helper()
	testcheck.NoError(t, json.NewEncoder(client.writer).Encode(chunk))
	name, data := client.event(t)
	var event liveASREvent
	if json.Unmarshal(data, &event) != nil || !event.Output.Valid() || !event.Checkpoint.Valid() || event.Transcript.Sequence != chunk.Sequence || event.Transcript.Final != chunk.Final ||
		chunk.Final && name != "done" || !chunk.Final && name != "token" {
		t.Fatalf("live chunk event %s: %s", name, data)
	}
	return event
}

func (client *liveASRStream) close() {
	client.cancel()
	client.writer.Close()
	if client.body != nil {
		client.body.Close()
	}
}
