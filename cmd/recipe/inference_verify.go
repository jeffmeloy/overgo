package main

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/clioptions"
	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/devicelibraries"
	"overgo/internal/evaluation"
	"overgo/internal/hfconvert"
	"overgo/internal/inference"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelapi"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/projector"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/server"
	"overgo/internal/strictjson"
	"overgo/internal/tokenizer"
)

// verifyInference verifies the inference recipe the code derives for the
// model by the exact suite the input holds, or with protocol by the cases it lists.
func verifyInference(
	repository, path, input string,
	override modelintake.SessionOverride,
	residency recipe.ResidencyPolicy,
	protocol bool,
) error {
	revision, err := modelintake.CleanRevision(context.Background())
	if err != nil {
		return err
	}
	var suite evaluation.ExactSuite
	var exactPlan evaluation.ExactPlan
	var protocolInput evaluation.ProtocolInput
	var digest string
	if protocol {
		if protocolInput, digest, err = readProtocol(input, artifact.ReadContentFile); err != nil {
			return err
		}
	} else {
		if err := json.Unmarshal([]byte(input), &suite); err != nil {
			return fmt.Errorf("recipe: decode inference suite: %w", err)
		}
		if exactPlan, err = evaluation.CompileExact(suite); err != nil {
			return fmt.Errorf("recipe: compile inference suite: %w", err)
		}
	}
	ctx := context.Background()
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	candidate, err := prepareExactCandidate(ctx, store, path, override, residency)
	if err != nil {
		return err
	}
	if protocol {
		_, err = acceptProtocol(ctx, store, candidate.Definition, candidate.Resolved.Document.ID, revision, protocolInput, digest, func(ctx context.Context) (exactRuntime, error) {
			return openExactCandidate(ctx, store, path, candidate)
		}, server.Config{MaxConcurrent: 1}, true)
		return err
	}
	_, err = verifyExactRuntime(ctx, store, candidate.Definition, revision, suite, exactPlan, candidate.Resolved.Document.ID, &deferredExactRuntime{open: func(ctx context.Context) (exactRuntime, error) {
		return openExactCandidate(ctx, store, path, candidate)
	}, libraries: cardLibraries})
	return err
}

func prepareExactCandidate(ctx context.Context, store *overgodb.Store, path string,
	override modelintake.SessionOverride, residency recipe.ResidencyPolicy,
) (modelintake.Candidate, error) {
	candidate, err := modelintake.PrepareInferenceCandidate(ctx, store, path, override, residency)
	if err != nil {
		return modelintake.Candidate{}, err
	}
	if err := modelintake.RegisterCandidate(ctx, store, candidate); err != nil {
		return modelintake.Candidate{}, err
	}
	return candidate, nil
}

func openExactCandidate(ctx context.Context, store artifact.Reader, path string, candidate modelintake.Candidate) (*inference.Runner, error) {
	loaded, err := modelrecipe.ResolveCandidateGGUF(ctx, store, path, hfconvert.OpenDirectory, candidate.Definition, candidate.Resolved, candidate.Inventory.Claim)
	if err != nil {
		return nil, err
	}
	runner, err := inference.OpenWithProgram(ctx, &loaded, inference.OpenOptions{})
	if err != nil {
		return nil, errors.Join(err, loaded.Close())
	}
	return runner, nil
}

// Projection cases carry exact source identities inside the existing exact suite (evaluation.ProjectionInput).
// Audio fixtures are headerless little-endian float32 at the projector's rate.

type projectedExactRuntime struct {
	runner     *inference.Runner
	projection modelapi.ProjectorSession
}

// Close releases the projection and language runtimes, retaining both errors.
func (runtime *projectedExactRuntime) Close() error {
	return errors.Join(runtime.projection.Close(), runtime.runner.Close())
}

func projectionModes(capabilities modelapi.ProjectorCapabilities) map[string]bool {
	return map[string]bool{"image": capabilities.Image, "images": capabilities.MultiImage,
		"audio": capabilities.Audio, "video": capabilities.Video, "mixed": capabilities.MediaHistory}
}

func decodeProjectionInput(raw string, capabilities modelapi.ProjectorCapabilities) (evaluation.ProjectionInput, error) {
	var input evaluation.ProjectionInput
	if err := json.Unmarshal([]byte(raw), &input); err != nil {
		return input, err
	}
	if !projectionModes(capabilities)[input.Kind] || len(input.Files) == 0 || strings.TrimSpace(strings.Join(input.Text, "")) == "" {
		return input, errors.New("projection: undeclared mode or empty fixture")
	}
	images, audio := 0, 0
	for _, file := range input.Files {
		if file.Path == "" || file.Artifact.Kind() != artifact.KindFile {
			return input, errors.New("projection: fixture requires a path and exact file identity")
		}
		switch file.Kind {
		case "image":
			images++
		case "audio-f32le", audioWAVFixture:
			audio++
		default:
			return input, errors.New("projection: unsupported fixture encoding")
		}
	}
	valid := len(input.Text) == 2
	switch input.Kind {
	case "image":
		valid = valid && images == 1 && audio == 0
	case "images":
		valid = images >= 2 && audio == 0 && len(input.Text) == images+1
	case "audio":
		valid = valid && audio == 1 && images == 0
	case "video":
		valid = valid && images >= 2 && audio == 0 && input.FPS > 0 && !math.IsInf(input.FPS, 0) && !math.IsNaN(input.FPS)
	case "mixed":
		valid = images > 0 && audio > 0 && len(input.Text) == len(input.Files)+1
	}
	if !valid {
		return input, errors.New("projection: fixture does not cover its declared input mode")
	}
	return input, nil
}

func requireProjectionCoverage(suite evaluation.ExactSuite, capabilities modelapi.ProjectorCapabilities) error {
	remaining := projectionModes(capabilities)
	for _, test := range suite.Cases {
		input, err := decodeProjectionInput(test.Prompt, capabilities)
		if err != nil {
			return fmt.Errorf("projection case %s: %w", test.Name, err)
		}
		delete(remaining, input.Kind)
	}
	for mode, required := range remaining {
		if required {
			return fmt.Errorf("projection: declared %s mode has no executed-case contract", mode)
		}
	}
	return nil
}

// audioWAVFixture is a projection fixture's sound kept as a WAV file, mono at the rate the projector reads: a format
// docs/verification admits and a person can play, where audio-f32le is raw samples.
const audioWAVFixture = "audio-wav"

// wavFixture is a WAV fixture's samples, refused unless mono at the rate the session's projector reads.
func (runtime *projectedExactRuntime) wavFixture(ctx context.Context, data []byte) ([]float32, error) {
	decoded, _, err := media.DecodeAudio(ctx, data, uint64(len(data)))
	if err != nil {
		return nil, err
	}
	rate, err := projector.AudioSampleRate(runtime.projection)
	if err != nil {
		return nil, err
	}
	if decoded.Format.Channels != 1 || decoded.Format.SampleRate != uint64(rate) {
		return nil, fmt.Errorf("projection: a WAV fixture is %d channels at %d Hz, want one at the projector's %d Hz",
			decoded.Format.Channels, decoded.Format.SampleRate, rate)
	}
	return decoded.Samples, nil
}

// Generate validates fixture identities and executes projection-to-language generation.
func (runtime *projectedExactRuntime) Generate(ctx context.Context, raw string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	input, err := decodeProjectionInput(raw, runtime.projection.Capabilities())
	if err != nil {
		return nil, "", err
	}
	var pictures []image.Image
	var waveform []float32
	var ordered []modelapi.MediaInput
	for _, file := range input.Files {
		if err := ctx.Err(); err != nil {
			return nil, "", err
		}
		data, err := artifact.ReadContentFile(file.Path)
		if err != nil {
			return nil, "", err
		}
		identity, err := artifact.IdentifyBytes(artifact.KindFile, data)
		if err != nil || identity != file.Artifact {
			return nil, "", errors.New("projection: fixture bytes differ from the exact suite")
		}
		if file.Kind == "image" {
			picture, _, err := image.Decode(bytes.NewReader(data))
			if err != nil {
				return nil, "", err
			}
			pictures = append(pictures, picture)
			ordered = append(ordered, modelapi.NewImageMediaInput(picture))
		} else if file.Kind == audioWAVFixture {
			if waveform, err = runtime.wavFixture(ctx, data); err != nil {
				return nil, "", err
			}
			ordered = append(ordered, modelapi.NewAudioMediaInput(waveform))
		} else {
			width := binary.Size(float32(0))
			if len(data)%width != 0 {
				return nil, "", errors.New("projection: incomplete float32 audio scalar")
			}
			waveform = make([]float32, len(data)/width)
			if err := binary.Read(bytes.NewReader(data), binary.LittleEndian, waveform); err != nil {
				return nil, "", err
			}
			ordered = append(ordered, modelapi.NewAudioMediaInput(waveform))
		}
	}
	var prompt modelapi.MultimodalPrompt
	switch input.Kind {
	case "image":
		prompt, err = runtime.projection.BuildImagePrompt(ctx, runtime.runner, pictures[0], input.Text[0], input.Text[1], false)
	case "images":
		prompt, err = runtime.projection.BuildImagesPrompt(ctx, runtime.runner, pictures, input.Text, modelapi.PromptOptions{})
	case "audio":
		prompt, err = runtime.projection.BuildAudioPrompt(ctx, runtime.runner, waveform, input.Text[0], input.Text[1])
	case "video":
		prompt, err = runtime.projection.BuildVideoPrompt(ctx, runtime.runner, pictures, input.Text[0], input.Text[1], input.FPS, false)
	case "mixed":
		prompt, err = runtime.projection.BuildMediaHistoryPrompt(ctx, runtime.runner, ordered, input.Text)
	}
	if err != nil {
		return nil, "", err
	}
	ids, projected, err := modelapi.CompileProjectedInputs(prompt, runtime.runner.Spec().EmbeddingLength)
	if err != nil {
		return nil, "", err
	}
	options.PromptTokenIDs, options.ProjectedInputs = ids, &projected
	return runtime.runner.Generate(ctx, "", options)
}

// projectionReverification is the decision a re-verification of an active
// projection recipe records.
const projectionReverification = "an exact suite ran again under the active projection recipe and matched every case"

// protocolReverification is the decision a re-verification of the active projection recipe on a protocol acceptance
// records.
const protocolReverification = "a protocol ran again under the active projection recipe and every case answered as its independent reference does"

// verifyProjection runs an exact suite through the projection recipe the code
// derives for the model and projector, and with reverify re-verifies the
// model's active recipe on the verification it records, as a training run
// re-verifies its recipe: the activation's accepted proof is then bound to the
// commit that ran it. A derived recipe that is not the active one is refused,
// since re-verification adopts no recipe and activating another is a reviewed
// decision.
func verifyProjection(repository, path, projectorPath, input string,
	override modelintake.SessionOverride, residency recipe.ResidencyPolicy, reverify, protocol bool,
) error {
	revision, err := modelintake.CleanRevision(context.Background())
	if err != nil {
		return err
	}
	var suite evaluation.ExactSuite
	var exactPlan evaluation.ExactPlan
	var protocolInput evaluation.ProtocolInput
	var digest string
	if protocol {
		if protocolInput, digest, err = readProtocol(input, artifact.ReadContentFile); err != nil {
			return err
		}
	} else {
		if err := json.Unmarshal([]byte(input), &suite); err != nil {
			return err
		}
		if exactPlan, err = evaluation.CompileExact(suite); err != nil {
			return err
		}
	}
	ctx := context.Background()
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	_, definition, err := mediacapability.Prepare(ctx, store, path, recipe.TaskProjection, mediacapability.Projection(ctx, store, projectorPath))
	if err != nil {
		return err
	}
	if reverify {
		active, found, err := modelrecipe.ActiveRecord(ctx, store, definition.Model, recipe.TaskProjection)
		if err != nil {
			return err
		}
		if !found || active.Definition.ID != definition.ID {
			return fmt.Errorf("recipe: the code derives %s, which is not the model's active projection recipe: re-verification adopts no recipe", definition.ID)
		}
	}
	if err := clioptions.Ready(); err != nil {
		return err
	}
	if _, published, err := modelrecipe.Status(ctx, store, definition.ID); err != nil {
		return err
	} else if !published {
		if _, _, err := modelrecipe.PublishCandidate(ctx, store, "recipe/candidate/"+definition.ID.String(), definition); err != nil {
			return err
		}
	}
	program, err := modelrecipe.CompileCapability(definition)
	if err != nil {
		return err
	}
	if _, err := modelrecipe.CompileCandidateExecution(ctx, store, program); err != nil {
		return err
	}
	candidate, err := prepareExactCandidate(ctx, store, path, override, residency)
	if err != nil {
		return err
	}
	_, _, declaredProcessor, err := projector.InspectProjection(ctx, projectorPath, hfconvert.OpenProjectorDirectory)
	if err != nil {
		return err
	}
	processor, err := projector.ResolvePreprocessProfile(ctx, store, definition, declaredProcessor)
	if err != nil {
		return err
	}
	projection, err := projector.OpenSession(ctx, projectorPath, projector.OpenOptions{CUDA: true, MediaPreprocess: processor, Directory: hfconvert.OpenProjectorDirectory})
	if err != nil {
		return err
	}
	var verification modelrecipe.Verification
	decision := projectionReverification
	if protocol {
		decision = protocolReverification
		// The acceptance closes the projection, with the runtime, before it reads what the process holds of the card.
		verification, err = acceptProtocol(ctx, store, definition, candidate.Resolved.Document.ID, revision, protocolInput, digest, func(ctx context.Context) (exactRuntime, error) {
			return openExactCandidate(ctx, store, path, candidate)
		}, projectionServing(projection), false)
	} else {
		if err := requireProjectionCoverage(suite, projection.Capabilities()); err != nil {
			return errors.Join(err, projection.Close())
		}
		runtime := &deferredExactRuntime{release: projection.Close, libraries: cardLibraries, open: func(ctx context.Context) (exactRuntime, error) {
			runner, err := openExactCandidate(ctx, store, path, candidate)
			if err != nil {
				return nil, err
			}
			return &projectedExactRuntime{runner: runner, projection: projection}, nil
		}}
		verification, err = verifyExactRuntime(ctx, store, definition, revision, suite, exactPlan, candidate.Resolved.Document.ID, runtime)
	}
	if err != nil || !reverify {
		return err
	}
	if err := modelrecipe.ActivateCapability(ctx, store, definition, verification, recipe.EvidenceVerified, decision); err != nil {
		return err
	}
	fmt.Printf("projection recipe re-verified and active: %s (run %s at %.12s)\n", definition.ID, verification.Run, revision)
	return nil
}

type exactRuntime interface {
	modelapi.Generator
	Close() error
}

// The exact ledger calls Generate only for missing cases. Prepared resources
// transfer to the acquired runtime; otherwise Close releases them directly.
type deferredExactRuntime struct {
	open    func(context.Context) (exactRuntime, error)
	release func() error
	// libraries reads the device libraries the runtime's card runs on without loading it (cublas.CardLibraries); nil
	// for a runtime that loads no card, whose environment names the libraries the process has run on so far.
	libraries func() (devicelibraries.Libraries, error)
	runtime   exactRuntime
	closed    bool
}

// cardLibraries reads the libraries of the card an exact runtime loads on, the default device, as its environment
// names it (cuda:0).
func cardLibraries() (devicelibraries.Libraries, error) {
	return cublas.CardLibraries(device.DefaultOrdinal())
}

// environment is the environment the runtime's work runs in, named before it loads: work on the CUDA device, with the
// libraries a reading of its card gives. The plan bound to it, the retained verification looked up under it and the
// verification published under it then name the libraries the work runs on, so one made before a driver or cuBLAS
// upgrade is not reused after it (libraries-everywhere/exact-verifications).
func (runtime *deferredExactRuntime) environment() (runrecord.Environment, error) {
	environment, err := runrecord.CurrentEnvironment("cuda:0", "cuda")
	if err != nil {
		return environment, err
	}
	if runtime.libraries == nil {
		return environment, nil
	}
	libraries, err := runtime.libraries()
	if err != nil {
		return environment, fmt.Errorf("recipe: the libraries of the card the verification runs on: %w", err)
	}
	return environment.On(libraries)
}

// Generate acquires the language runtime once for missing case execution.
func (runtime *deferredExactRuntime) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	if err := runtime.acquire(ctx); err != nil {
		return nil, "", err
	}
	return runtime.runtime.Generate(ctx, prompt, options)
}

func (runtime *deferredExactRuntime) acquire(ctx context.Context) error {
	if runtime.closed {
		return errors.New("recipe: exact runtime is closed")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if runtime.runtime == nil {
		opened, err := runtime.open(ctx)
		if err != nil {
			return err
		}
		if opened == nil {
			return errors.New("recipe: exact runtime acquisition returned nil")
		}
		runtime.runtime = opened
	}
	return nil
}

// Close releases acquired or prepared resources once.
func (runtime *deferredExactRuntime) Close() error {
	if runtime.closed {
		return nil
	}
	runtime.closed = true
	if runtime.runtime != nil {
		return runtime.runtime.Close()
	}
	if runtime.release != nil {
		return runtime.release()
	}
	return nil
}

// bindExactPlan binds an exact plan to the candidate recipe, its model's definition, the code and the environment its
// work runs in, carried into the plan's authority batch (SQA-543).
func bindExactPlan(definition recipe.Definition, revision string,
	exactPlan evaluation.ExactPlan, modelDefinition artifact.ID, environment runrecord.Environment,
) (evaluation.Plan, error) {
	evaluationPlan, err := evaluation.BindExact(exactPlan, evaluation.ExactAuthorities{
		ModelDefinition: modelDefinition,
		RuntimeRecipe:   definition.ID,
		CodeCommit:      revision,
		Environment:     environment,
		Execution:       evaluation.ExecutionPolicy{Lifecycle: evaluation.LifecycleResident},
	})
	if err != nil {
		return evaluation.Plan{}, fmt.Errorf("recipe: bind exact evaluation: %w", err)
	}
	return evaluationPlan, nil
}

// verifyExactRuntime shares real execution, failure publication and release for
// language-only and projected generation. Compilation alone cannot publish
// success. It returns the verification it published or replayed, which
// succeeded when it returns no error.
func verifyExactRuntime(ctx context.Context, store *overgodb.Store, definition recipe.Definition, revision string,
	suite evaluation.ExactSuite, exactPlan evaluation.ExactPlan, modelDefinition artifact.ID, runtime *deferredExactRuntime,
) (modelrecipe.Verification, error) {
	// A preflight ends here, before the card is read for the environment (clioptions.Ready).
	if err := clioptions.Ready(); err != nil {
		return modelrecipe.Verification{}, errors.Join(err, runtime.Close())
	}
	environment, err := runtime.environment()
	if err != nil {
		return modelrecipe.Verification{}, errors.Join(err, runtime.Close())
	}
	evaluationPlan, err := bindExactPlan(definition, revision, exactPlan, modelDefinition, environment)
	if err != nil {
		return modelrecipe.Verification{}, errors.Join(err, runtime.Close())
	}
	started := time.Now()
	retained, retainedReport, err := retainedExactVerification(ctx, store, definition.ID, revision, environment.ID, evaluationPlan.Identity())
	if err != nil {
		return modelrecipe.Verification{}, errors.Join(err, runtime.Close())
	}
	if retained.Gate.ID != (artifact.ID{}) {
		// A terminal record proves the previous lifecycle, including cleanup.
		// Missing ledger entries contradict it; never silently acquire again.
		runtime.open = func(context.Context) (exactRuntime, error) {
			return nil, errors.New("recipe: terminal verification has incomplete case evidence")
		}
	} else if err := runtime.acquire(ctx); err != nil {
		return modelrecipe.Verification{}, errors.Join(err, runtime.Close())
	}
	reportID, evaluateErr := evaluation.EvaluateExactSharded(ctx, store, runtime, exactPlan, evaluationPlan, nil)
	closeErr := runtime.Close()
	if retained.Gate.ID != (artifact.ID{}) {
		if closeErr != nil || reportID != retainedReport {
			return modelrecipe.Verification{}, errors.Join(evaluateErr, closeErr, errors.New("recipe: retained verification could not be replayed exactly"))
		}
		if retained.Gate.Outcome == runrecord.OutcomeFailed {
			evaluateErr = errors.Join(evaluateErr, fmt.Errorf("recipe: retained verification failed: %s", retained.Gate.Steps[0].Evidence))
		}
		return modelrecipe.Verification{Gate: retained.Gate.ID, Run: retained.Run.ID}, errors.Join(evaluateErr, json.NewEncoder(os.Stdout).Encode(map[string]any{
			"gate_id": retained.Gate.ID.String(), "recipe_id": definition.ID.String(),
			"run_id": retained.Run.ID.String(), "report_id": reportID.String(),
			"outcome": retained.Gate.Outcome, "reused": true,
		}))
	}
	if evaluateErr != nil || closeErr != nil {
		failure := errors.Join(evaluateErr, closeErr)
		evidence := fmt.Sprintf("plan=%s;report=%s; %s", evaluationPlan.Identity(), reportID, strings.ReplaceAll(failure.Error(), "\n", " "))
		if len(evidence) > 1900 {
			evidence = evidence[:1900]
		}
		verification, publishErr := modelintake.PublishFailure(
			ctx, store, definition, revision, time.Since(started),
			environment, "contract=exact; "+evidence, "exact-mismatch",
		)
		if publishErr != nil {
			return modelrecipe.Verification{}, errors.Join(failure, publishErr)
		}
		if encodeErr := json.NewEncoder(os.Stdout).Encode(map[string]any{
			"error": failure.Error(), "gate_id": verification.Gate.String(),
			"outcome": "failed", "recipe_id": definition.ID.String(),
			"run_id":    verification.Run.String(),
			"report_id": reportID.String(),
		}); encodeErr != nil {
			return modelrecipe.Verification{}, errors.Join(failure, encodeErr)
		}
		return modelrecipe.Verification{}, fmt.Errorf("recipe: exact generation evaluation: %w", failure)
	}
	evidence := fmt.Sprintf("contract=exact;plan=%s;report=%s;cases=%d", evaluationPlan.Identity(), reportID, len(suite.Cases))
	verification, err := modelintake.PublishVerification(
		ctx, store, definition, revision, time.Since(started), environment, evidence,
	)
	if err != nil {
		return modelrecipe.Verification{}, err
	}
	return verification, json.NewEncoder(os.Stdout).Encode(map[string]any{
		"gate_id": verification.Gate.String(), "recipe_id": definition.ID.String(),
		"run_id": verification.Run.String(), "report_id": reportID.String(),
	})
}

// protocolObservation is the schema of what a protocol acceptance observed:
// each case it sent, with what the served model gave for it.
const protocolObservation = "overgo/protocol-acceptance/v1"

// protocolCase is one case of a protocol input (evaluation.ProtocolCase) with what came back for it: the status, the
// answer and how its turn finished, whether it was accepted, and the response whole.
type protocolCase struct {
	evaluation.ProtocolCase
	Status   int    `json:"status,omitzero"`
	Answer   string `json:"answer,omitzero"`
	Finish   string `json:"finish,omitzero"`
	Passed   bool   `json:"accepted,omitzero"`
	Response string `json:"response,omitzero"`
}

// promptTrace serves through the runner and keeps the prompt tokens of the request it last generated for, which a case
// whose independent reader recorded them is held to.
type promptTrace struct {
	*inference.Runner
	ids []tokenizer.TokenID
}

// Generate keeps the request's prompt tokens and generates on the runner.
func (trace *promptTrace) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	trace.ids = slices.Clone(options.PromptTokenIDs)
	if trace.ids == nil {
		ids, err := trace.TokenizeText(prompt, true, options.ParseSpecial)
		if err != nil {
			return nil, "", err
		}
		trace.ids = ids
	}
	return trace.Runner.Generate(ctx, prompt, options)
}

// projectionServing is the serving a projection's protocol acceptance sends its cases through: one request at a time,
// the projection reading both pictures and sound.
func projectionServing(projection modelapi.ProjectorSession) server.Config {
	return server.Config{MaxConcurrent: 1, ImageProjector: projection, AudioProjector: projection}
}

// readProtocol reads a protocol input, the files its cases name read by read (from the checkout the command runs in,
// artifact.ReadContentFile) and held to their identities, and the SHA-256 of its bytes, which the verification's
// evidence names (cmd/validate grounds a projection cell by it).
func readProtocol(raw string, read func(name string) ([]byte, error)) (evaluation.ProtocolInput, string, error) {
	input, err := evaluation.ParseProtocolInput([]byte(raw))
	if err != nil {
		return evaluation.ProtocolInput{}, "", err
	}
	input, err = input.Resolve(read)
	return input, fmt.Sprintf("%x", sha256.Sum256([]byte(raw))), err
}

// serveProtocol sends the input's cases through the serving handlers, configured as serving and the input's video
// sampling, over runtime, and says which came back unaccepted. A runner's prompt tokens are traced, which a case
// recording them is held to; a runtime that is no runner accepts no such case.
func serveProtocol(ctx context.Context, runtime exactRuntime, serving server.Config, input evaluation.ProtocolInput) ([]protocolCase, error) {
	if input.Video != nil {
		serving.VideoFPS, serving.VideoMaxFrames = input.Video.FPS, input.Video.MaxFrames
	}
	var generator modelapi.Generator = runtime
	var trace *promptTrace
	if runner, isRunner := runtime.(*inference.Runner); isRunner {
		trace = &promptTrace{Runner: runner}
		generator = trace
	}
	handler, err := server.New(serving, generator)
	if err != nil {
		return nil, err
	}
	cases := make([]protocolCase, len(input.Cases))
	var failure error
	for index, test := range input.Cases {
		cases[index] = protocolCase{ProtocolCase: test}
		if !serveProtocolCase(ctx, handler, trace, &cases[index]) {
			failure = errors.Join(failure, fmt.Errorf("recipe: protocol case %s answered %q, finishing %q", test.Name, cases[index].Answer, cases[index].Finish))
		}
	}
	return cases, errors.Join(failure, handler.Close())
}

// acceptProtocol sends the input's cases through the serving handlers, configured as serving, of the runtime open
// loads. It owns the projectors serving holds and closes each once with the runtime (closeProjectors), whatever
// happens, the runtime unopened among it. Only when every case is accepted, the runtime and the projectors close and
// the process then holds no device memory does it publish the verification, whose run binds the observation as its
// input and whose evidence names the input by digest; otherwise it publishes nothing. With bind it also records the
// first chat case as an exact plan on the same runtime and names the plan in the gate's evidence, so recipe measure can
// replay it. Its caller had closed the projection once it returned, so every protocol-grounded projection proof on the
// card read the projector's memory as held after close: gemma-4-E4B's, 2,079,245,568 bytes (SQA-846).
func acceptProtocol(ctx context.Context, store *overgodb.Store, definition recipe.Definition, modelDefinition artifact.ID,
	revision string, input evaluation.ProtocolInput, digest string, open func(context.Context) (exactRuntime, error), serving server.Config, bind bool,
) (modelrecipe.Verification, error) {
	started := time.Now()
	runtime, err := open(ctx)
	if err != nil {
		return modelrecipe.Verification{}, errors.Join(err, closeProjectors(serving))
	}
	cases, failure := serveProtocol(ctx, runtime, serving, input)
	// Named once the runtime has served, the environment names the libraries its card loaded: the plan and the
	// verification are kept under it.
	environment, err := runrecord.CurrentEnvironment("cuda:0", "cuda")
	failure = errors.Join(failure, err)
	planned := ""
	if failure == nil && bind {
		var planID, reportID artifact.ID
		planID, reportID, failure = bindProtocolExact(ctx, store, definition, modelDefinition, revision, runtime, cases, environment)
		planned = fmt.Sprintf(";plan=%s;report=%s", planID, reportID)
	}
	failure = errors.Join(failure, runtime.Close(), closeProjectors(serving))
	if held := driver.ProcessCurrentBytes(); held != 0 {
		failure = errors.Join(failure, fmt.Errorf("recipe: the process holds %d device bytes after close", held))
	}
	observation, err := artifact.JSONContent(artifact.JSONContract(artifact.KindEvidence, protocolObservation), cases)
	failure = errors.Join(failure, err)
	result := map[string]any{"recipe_id": definition.ID.String(), "observation_id": observation.Descriptor.ID.String(), "cases": cases}
	var verification modelrecipe.Verification
	if failure == nil {
		verification, failure = modelintake.PublishMeasuredVerification(ctx, store, definition, revision, time.Since(started), environment,
			fmt.Sprintf("contract=protocol;input=%s;observation=%s;cases=%d%s; every case answered as expected through the serving handlers, the runtime closed and the process held no device bytes after", digest, observation.Descriptor.ID, len(cases), planned),
			capabilityruntime.Measured{Input: observation})
		result["gate_id"], result["run_id"] = verification.Gate.String(), verification.Run.String()
	}
	return verification, errors.Join(failure, json.NewEncoder(os.Stdout).Encode(result))
}

// closeProjectors closes each projector serving holds once: one session reads both pictures and sound
// (projectionServing), and a session is held by its identity, as projector.OpenSession's are pointers.
func closeProjectors(serving server.Config) error {
	var closed []modelapi.ProjectorSession
	var err error
	for _, projection := range []modelapi.ProjectorSession{serving.Qwen3VLProjector, serving.ImageProjector, serving.AudioProjector} {
		if projection == nil || slices.Contains(closed, projection) {
			continue
		}
		closed = append(closed, projection)
		err = errors.Join(err, projection.Close())
	}
	return err
}

// protocolChatRoute is the route whose cases bind the exact plan a protocol acceptance names.
const protocolChatRoute = "/v1/chat/completions"

// bindProtocolExact records a protocol acceptance's first chat case on the runtime as an exact case, its
// conversation formatted as the served model formats a chat under that case's token budget, and evaluates the
// suite it makes on the same runtime: the plan and report recipe measure replays.
func bindProtocolExact(ctx context.Context, store *overgodb.Store, definition recipe.Definition, modelDefinition artifact.ID,
	revision string, runtime exactRuntime, cases []protocolCase, environment runrecord.Environment,
) (plan, report artifact.ID, err error) {
	formatter, ok := runtime.(interface {
		FormatChatWithOptions([]modelapi.ChatMessage, modelapi.ChatFormatOptions) (string, error)
	})
	if !ok {
		return plan, report, errors.New("recipe: the served model formats no chat to bind as an exact plan")
	}
	for _, test := range cases {
		var body struct {
			Messages  []modelapi.ChatMessage `json:"messages"`
			MaxTokens int                    `json:"max_tokens"`
		}
		if test.Route != protocolChatRoute || test.Cancel {
			continue
		}
		if err := json.Unmarshal(test.Body, &body); err != nil {
			return plan, report, fmt.Errorf("recipe: the protocol case %s: %w", test.Name, err)
		}
		if len(body.Messages) == 0 || body.MaxTokens <= 0 {
			continue
		}
		prompt, err := formatter.FormatChatWithOptions(body.Messages, modelapi.ChatFormatOptions{AddGenerationPrompt: true})
		if err != nil {
			return plan, report, err
		}
		recorded, err := evaluation.Record(ctx, runtime, test.Name, prompt, body.MaxTokens)
		if err != nil {
			return plan, report, err
		}
		suite := evaluation.ExactSuite{
			Schema: "overgo/protocol-exact/v1", Source: "the protocol acceptance's first chat case, recorded on its candidate",
			Cases: []evaluation.ExactCase{{
				Name: test.Name, Prompt: prompt, MaxTokens: body.MaxTokens, Text: recorded.Text,
				PromptTokens: recorded.PromptTokens, GeneratedTokens: recorded.GeneratedTokens,
			}},
		}
		exactPlan, err := evaluation.CompileExact(suite)
		if err != nil {
			return plan, report, err
		}
		evaluationPlan, err := bindExactPlan(definition, revision, exactPlan, modelDefinition, environment)
		if err != nil {
			return plan, report, err
		}
		report, err = evaluation.EvaluateExactSharded(ctx, store, runtime, exactPlan, evaluationPlan, nil)
		return evaluationPlan.Identity(), report, err
	}
	return plan, report, errors.New("recipe: the protocol input lists no chat case to bind as an exact plan")
}

// protocolEvidencePlan reads the exact plan a protocol verification's evidence names, zero where it names none.
func protocolEvidencePlan(evidence string) artifact.ID {
	fields := strings.Split(evidence, ";")
	if strings.TrimSpace(fields[0]) != "contract=protocol" {
		return artifact.ID{}
	}
	for _, field := range fields[1:] {
		if text, declared := strings.CutPrefix(strings.TrimSpace(field), "plan="); declared {
			plan, _ := artifact.ParseID(text)
			return plan
		}
	}
	return artifact.ID{}
}

// serveProtocolCase sends one case through the handler and records what came
// back. The answer is the text of whichever protocol's fields hold it, whole
// or streamed, and a case is accepted when it is the expected answer of a
// finished turn; a cancelled case is accepted when its turn did not finish.
func serveProtocolCase(ctx context.Context, handler http.Handler, trace *promptTrace, test *protocolCase) bool {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	request := httptest.NewRequestWithContext(ctx, http.MethodPost, test.Route, bytes.NewReader(test.Body))
	request.Header.Set("Content-Type", "application/json")
	recorder := httptest.NewRecorder()
	client := http.ResponseWriter(recorder)
	if test.Cancel {
		client = hangUp{recorder, cancel}
	}
	handler.ServeHTTP(client, request)
	test.Status, test.Response, test.Answer, test.Finish = recorder.Code, recorder.Body.String(), "", ""
	payloads := []string{test.Response}
	stream := recorder.Header().Get("Content-Type") == "text/event-stream"
	if stream {
		payloads = nil
		for line := range strings.Lines(test.Response) {
			if payload, found := strings.CutPrefix(strings.TrimSpace(line), "data: "); found && payload != "[DONE]" {
				payloads = append(payloads, payload)
			}
		}
	}
	parsed := !stream || strings.Contains(test.Response, "data: [DONE]")
	for _, payload := range payloads {
		var turn protocolTurn
		parsed = json.Unmarshal([]byte(payload), &turn) == nil && parsed
		answer, finish, answerErr := turn.answer()
		parsed = parsed && answerErr == nil
		test.Answer, test.Finish = test.Answer+answer, cmp.Or(finish, test.Finish)
	}
	prepared := len(test.PromptIDs) == 0 || trace != nil && slices.Equal(trace.ids, test.PromptIDs)
	test.Passed = parsed && prepared && test.Status == http.StatusOK && test.Finish == "stop" && test.Answers(strings.TrimSpace(test.Answer))
	if test.Cancel {
		test.Passed = ctx.Err() != nil && test.Finish == ""
	}
	return test.Passed
}

// hangUp is a client that hangs up once streamed content reaches it.
type hangUp struct {
	*httptest.ResponseRecorder
	cancel context.CancelFunc
}

// Flush delivers what was written, and hangs up once that holds content.
func (client hangUp) Flush() {
	client.ResponseRecorder.Flush()
	if strings.Contains(client.Body.String(), `"content":`) {
		client.cancel()
	}
}

// protocolTurn holds the fields a turn's answer and finish come in under the
// chat, responses and messages protocols.
type protocolTurn struct {
	Choices []struct {
		Message struct {
			Content   string
			ToolCalls []modelapi.ChatToolCall `json:"tool_calls"`
		}
		Delta        struct{ Content string }
		FinishReason string `json:"finish_reason"`
	}
	Output []struct{ Content []struct{ Text string } }
	// Content is the messages route's parts, or the completion route's text whole.
	Content    json.RawMessage
	Status     string
	StopReason string `json:"stop_reason"`
	StopType   string `json:"stop_type"`
}

// answer is the turn's text and how it finished, stop for a finished turn
// under every protocol. A turn that ends in one call of a tool with one
// argument answers the tool's name and the argument's value. A turn whose
// call's arguments or content does not decode is an error.
func (turn protocolTurn) answer() (string, string, error) {
	text, finish := "", ""
	for _, choice := range turn.Choices {
		text, finish = text+choice.Message.Content+choice.Delta.Content, cmp.Or(choice.FinishReason, finish)
		calls := choice.Message.ToolCalls
		if len(calls) != 1 || finish != "tool_calls" {
			continue
		}
		var arguments map[string]string
		if err := json.Unmarshal([]byte(calls[0].Function.Arguments), &arguments); err != nil {
			return "", "", fmt.Errorf("the call of %s: %w", calls[0].Function.Name, err)
		}
		if len(arguments) == 1 {
			for _, value := range arguments {
				return calls[0].Function.Name + ":" + value, "stop", nil
			}
		}
	}
	for _, item := range turn.Output {
		for _, part := range item.Content {
			text += part.Text
		}
	}
	if strictjson.HasValue(turn.Content) {
		var whole string
		var parts []struct{ Text string }
		if wholeErr := json.Unmarshal(turn.Content, &whole); wholeErr != nil {
			if err := json.Unmarshal(turn.Content, &parts); err != nil {
				return "", "", fmt.Errorf("the turn's content is neither text nor parts: %w", errors.Join(wholeErr, err))
			}
		}
		text += whole
		for _, part := range parts {
			text += part.Text
		}
	}
	if turn.Status == "completed" || turn.StopReason == "end_turn" || turn.StopType == "eos" || turn.StopType == "word" {
		finish = "stop"
	}
	return text, finish, nil
}
