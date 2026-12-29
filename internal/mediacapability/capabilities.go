package mediacapability

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/audioparity"
	"overgo/internal/capabilityruntime"
	"overgo/internal/drama3"
	"overgo/internal/enhancerchat"
	"overgo/internal/heldfile"
	"overgo/internal/jsonfile"
	"overgo/internal/latentmusic"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/seq2seq"
	"overgo/internal/seriesforecast"
	"overgo/internal/speechactivity"
	"overgo/internal/speechrecognition"
	"overgo/internal/speechsynth"
	"overgo/internal/strictjson"
	"overgo/internal/tabularicl"
	"overgo/internal/textgeneration"
	"overgo/internal/thoughtbank"
	"overgo/internal/vitencoder"
)

// Capability is one task the catalog can register and execute: Resolve reads a
// model path into its inventory and recipe definition, each file identified by
// the Identifier it is given (a nil one reads every file whole); Execute runs the
// compiled program against the model bytes with a JSON input.
type Capability struct {
	Resolve func(context.Context, string, modelartifact.Identifier) (Source, error)
	Execute capabilityruntime.Executor
	Plan    capabilityruntime.Executor
	// ValidationInput derives a bounded functional request from source geometry.
	// It establishes executable output and repeatability rather than model quality.
	ValidationInput func(directory, prompt string) (string, error)
	// Preview shows what a request's run reads of its input before any run (a MOSS depth section's depth map); nil
	// where the capability previews nothing.
	Preview capabilityruntime.Executor
	// Levels reads, from a model's directory, the levels of the quantiles a forecast is given at beside each step's
	// point value, which a reader of the forecast's flat list needs to take it in steps; nil where the capability's
	// answer has no such layout.
	Levels func(directory string) ([]float64, error)
	Avatar media.AvatarRenderer
}

// Executor reports the capability's executor, so a consumer binding a
// catalog by task names the executor without naming this type.
func (capability Capability) Executor() capabilityruntime.Executor { return capability.Execute }

// Planner runs a separately queued first stage where clients use its result as input.
func (capability Capability) Planner() capabilityruntime.Executor { return capability.Plan }

// Previewer reports the capability's preview, nil where it previews nothing.
func (capability Capability) Previewer() capabilityruntime.Executor { return capability.Preview }

// Leveller reports what reads the levels of the capability's answer from a model's directory, nil where it has none.
func (capability Capability) Leveller() func(string) ([]float64, error) { return capability.Levels }

// AvatarRenderer supplies the live counterpart to video generation.
func (capability Capability) AvatarRenderer() media.AvatarRenderer { return capability.Avatar }

// Source is what Resolve reads from a model path: the model inventory, the
// related inventories (a projector), the component-group manifests, and the
// definition the recipe is built from.
type Source struct {
	Inventory modelartifact.Inventory
	Related   []modelartifact.Inventory
	// manifests are component-group model manifests the source derives
	// from the composite inventory, published so slotted recipe stages
	// resolve their component models by content identity.
	Manifests []artifact.Manifest
	Define    func(artifact.ID) (recipe.Definition, []artifact.Content, error)
}

func definitionSource(
	inventory modelartifact.Inventory,
	err error,
	define func(artifact.ID) (recipe.Definition, error),
) (Source, error) {
	if err != nil {
		return Source{}, err
	}
	return Source{Inventory: inventory, Define: func(modelID artifact.ID) (recipe.Definition, []artifact.Content, error) {
		definition, err := define(modelID)
		return definition, nil, err
	}}, nil
}

// lazyExecutor shares a task or module's executor after its first request.
// Keep model types inside the builder so a catalog lookup neither registers
// idle sessions nor ties unrelated tests and measurements to those types.
func lazyExecutor(build func() capabilityruntime.Executor) capabilityruntime.Executor {
	next := sync.OnceValue(build)
	return func(ctx context.Context, store artifact.Repository, path string, selection modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
		return next()(ctx, store, path, selection, raw)
	}
}

func inventoryCapability(
	inventory func(context.Context, string, modelartifact.Identifier) (modelartifact.Inventory, error),
	build func() capabilityruntime.Executor,
) Capability {
	return Capability{
		Resolve: func(ctx context.Context, path string, identify modelartifact.Identifier) (Source, error) {
			resolved, err := inventory(ctx, path, identify)
			return Source{Inventory: resolved}, err
		},
		Execute: lazyExecutor(build),
	}
}

func sessionExecutor[Input, Model, Output any](
	director *capabilityruntime.ModelSessionDirector[Input, Model, Output],
	err error,
) capabilityruntime.Executor {
	if err == nil {
		return director.Executor()
	}
	return func(context.Context, artifact.Repository, string, modelrecipe.CapabilityEvidenceSelection, string) (any, error) {
		return nil, err
	}
}

func thoughtBankExecutor() capabilityruntime.Executor {
	return sessionExecutor(capabilityruntime.NewModelSessionDirector[textgeneration.Request, *thoughtbank.Generator, thoughtbank.Generation](
		"generation", "host", recipe.SessionRequestCapacity,
		textgeneration.Validate,
		func(_ context.Context, _ artifact.Repository, path string, _ recipe.Program, _ textgeneration.Request) (*thoughtbank.Generator, error) {
			return thoughtbank.LoadGenerator(path)
		},
		func(context.Context, *thoughtbank.Generator, textgeneration.Request) error { return nil },
		thoughtbank.RegisterRuntime,
	))
}

func thoughtBankCapability() Capability {
	return Capability{
		Resolve: func(ctx context.Context, path string, identify modelartifact.Identifier) (Source, error) {
			inventory, inventoryErr := thoughtBankInventory(ctx, path, identify)
			return definitionSource(inventory, inventoryErr, func(modelID artifact.ID) (recipe.Definition, error) {
				return modelrecipe.CapabilityDefinition(recipe.TaskGeneration, modelID)
			})
		},
		Execute: lazyExecutor(thoughtBankExecutor),
	}
}

// Projection is the projection capability for one projector file: the model
// and the projector bind into a projection recipe (no executor).
func Projection(ctx context.Context, store overgodb.DocumentReader, projectorPath string) Capability {
	return Capability{Resolve: func(_ context.Context, modelPath string, identify modelartifact.Identifier) (Source, error) {
		// A physical GGUF shard is a tensor set. Synthetic views retain
		// the normal inventory fallback when the identifier has no file.
		var claim modelartifact.Claimer
		if identify != nil {
			claim = func(path string) (artifact.ID, uint64, bool) {
				id, size, err := identify(ctx, path, artifact.KindTensorSet)
				return id, size, err == nil
			}
		}
		candidate, err := modelintake.PrepareProjectionCandidate(ctx, store, modelPath, projectorPath, claim)
		if err != nil {
			return Source{}, err
		}
		return Source{Inventory: candidate.Model, Related: []modelartifact.Inventory{candidate.Projector},
			Define: func(modelID artifact.ID) (recipe.Definition, []artifact.Content, error) {
				if modelID != candidate.Model.Manifest.ID {
					return recipe.Definition{}, nil, errors.New("projection model identity changed")
				}
				var contents []artifact.Content
				if candidate.Processor != nil {
					content, err := candidate.Processor.Content()
					if err != nil {
						return recipe.Definition{}, nil, err
					}
					contents = append(contents, content)
				}
				if candidate.Config != nil {
					content, err := candidate.Config.Content()
					if err != nil {
						return recipe.Definition{}, nil, err
					}
					contents = append(contents, content)
				}
				return candidate.Definition, contents, nil
			},
		}, nil
	}}
}

// activityExecutor runs whole-recording activity detection. Its request carries the recording's
// bytes and the bounds it runs within; a page's names a stored recording instead, and is given both before the
// detector decodes it (speechactivity.CarriedRequest), so every other caller's request runs as it did.
func activityExecutor() capabilityruntime.Executor {
	detect := capabilityruntime.JSONScalar[speechactivity.DetectionRequest, *speechactivity.OfflineDetector, speechactivity.Detection](
		"activity-detection", speechactivity.ValidateDetectionRequest, loadActivityDetector, speechactivity.RegisterRuntime)
	return func(ctx context.Context, store artifact.Repository, path string, execution modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
		carried, err := speechactivity.CarriedRequest(ctx, store, raw)
		if err != nil {
			return nil, err
		}
		result, err := detect(ctx, store, path, execution, carried)
		if err != nil {
			return nil, err
		}
		measured, ok := result.(capabilityruntime.Measured)
		detection, typed := measured.Output.(speechactivity.Detection)
		if !ok || !typed {
			return nil, errors.New("activity detection: missing typed output")
		}
		if detection.Events != nil {
			measured.Output = detection.Events
		} else {
			measured.Output = detection.Speech
		}
		return measured, nil
	}
}

// forecastCapability is a forecasting model's capability: its answer is one flat list, read in steps by the levels
// its model declares.
func forecastCapability() Capability {
	capability := inventoryCapability(modelartifact.FromHFPathContext, forecastExecutor)
	capability.Levels = seriesforecast.Levels
	return capability
}

func forecastExecutor() capabilityruntime.Executor {
	return capabilityruntime.JSONScalar[[]float32, *seriesforecast.Model, seriesforecast.Forecast](
		"forecast", seriesforecast.ValidateRequest,
		capabilityruntime.IgnoreInput[[]float32](seriesforecast.Load), seriesforecast.RegisterRuntime)
}

func tabularExecutor() capabilityruntime.Executor {
	return capabilityruntime.JSONScalar[tabularicl.Request, *tabularicl.Model, tabularicl.Prediction](
		"tabular", tabularicl.ValidateRequest,
		func(_ context.Context, _ artifact.Repository, path string, _ recipe.Program, request tabularicl.Request) (*tabularicl.Model, error) {
			return tabularicl.LoadTask(path, request.Task)
		}, tabularicl.RegisterRuntime)
}

func seq2seqExecutor() capabilityruntime.Executor {
	return capabilityruntime.JSONScalar[textgeneration.Request, *seq2seq.Generator, string](
		"seq2seq", textgeneration.Validate,
		capabilityruntime.IgnoreInput[textgeneration.Request](seq2seq.LoadGenerator), seq2seq.RegisterRuntime)
}

func embeddingExecutor() capabilityruntime.Executor {
	return capabilityruntime.JSONScalar[vitencoder.EmbeddingRequest, *vitencoder.Encoder, vitencoder.Embedding](
		"image-embedding", vitencoder.ValidateEmbeddingRequest,
		capabilityruntime.IgnoreInput[vitencoder.EmbeddingRequest](vitencoder.Load), vitencoder.RegisterRuntime)
}

func transcriptionExecutor() capabilityruntime.Executor {
	return capabilityruntime.JSONScalar[speechrecognition.TranscriptionRequest, *speechrecognition.Recognizer, string](
		"transcription", speechrecognition.ValidateTranscriptionRequest, loadRecognizer, speechrecognition.RegisterRuntime)
}

// Catalog binds every registrable task to its capability; cmd/recipe and the
// server generation workspace execute the same code through it.
var Catalog = sync.OnceValue(func() map[recipe.Task]Capability {
	return map[recipe.Task]Capability{
		recipe.TaskGeneration:        thoughtBankCapability(),
		recipe.TaskForecast:          forecastCapability(),
		recipe.TaskTabular:           inventoryCapability(tabularInventory, tabularExecutor),
		recipe.TaskSeq2Seq:           inventoryCapability(modelartifact.FromHFPathContext, seq2seqExecutor),
		recipe.TaskSpeech:            speechCapability(),
		recipe.TaskAudioGeneration:   musicCapability(),
		recipe.TaskTranscription:     transcriptionCapability(),
		recipe.TaskActivityDetection: inventoryCapability(activityInventory, activityExecutor),
		recipe.TaskImageGen:          imageCapability(),
		recipe.TaskVideoGen:          videoCapability(),
		recipe.TaskVQA:               vqaCapability(),
		recipe.TaskImageEmbedding:    inventoryCapability(modelartifact.FromHFPathContext, embeddingExecutor),
		recipe.TaskReconstruction:    reconstructionCapability(),
	}
})

// transcriptionCapability registers a speech recognition checkpoint as the
// transcription recipe the speech runtime loads: its Hugging Face inventory,
// the identity that runtime recomputes, compiled with the execution profile
// and audio contract its reviewed declarations give. It executes through the
// same declarations. A model has one active transcription recipe, which
// serves its whole clips and its streams alike, and a resident recipe builds
// no stream. So a recognizer with no recurrent decoder, which transcribes
// whole clips only, registers the resident recipe, and a recurrent one keeps
// the CPU recipe its streams need.
func transcriptionCapability() Capability {
	return Capability{
		Resolve: func(ctx context.Context, path string, identify modelartifact.Identifier) (Source, error) {
			inventory, err := modelartifact.FromHFPathContext(ctx, path, identify)
			if err != nil {
				return Source{}, err
			}
			return Source{Inventory: inventory, Define: func(artifact.ID) (recipe.Definition, []artifact.Content, error) {
				spec, definition, facts, err := hostTranscription(path, inventory)
				if err == nil && spec.Transducer == nil {
					definition, err = modelrecipe.DeviceTranscriptionDefinition(definition)
				}
				return definition, facts, err
			}}, nil
		},
		Execute: lazyExecutor(transcriptionExecutor),
	}
}

// hostTranscription compiles the CPU transcription recipe of the checkpoint
// at path with the profile and contract it publishes beside its inventory.
func hostTranscription(path string, inventory modelartifact.Inventory) (speechrecognition.RecognizerSpec, recipe.Definition, []artifact.Content, error) {
	spec, err := reviewedRecognizer(path)
	if err != nil {
		return spec, recipe.Definition{}, nil, err
	}
	profile, err := spec.Profile()
	if err != nil {
		return spec, recipe.Definition{}, nil, err
	}
	definition, contract, err := modelrecipe.CompileTranscription(inventory, profile.ID, uint64(profile.Frontend.SampleRate), profile.Frontend.Geometry)
	if err != nil {
		return spec, recipe.Definition{}, nil, err
	}
	var facts []artifact.Content
	for _, fact := range []func() (artifact.Content, error){profile.Content, contract.Content} {
		content, err := fact()
		if err != nil {
			return spec, recipe.Definition{}, nil, err
		}
		facts = append(facts, content)
	}
	return spec, definition, facts, nil
}

// RecognizerRecipe identifies the CPU recipe of the recognizer at path, the
// one OpenRecognizer runs, so an evaluation it judges names what judged.
func RecognizerRecipe(path string) (artifact.ID, error) {
	inventory, err := modelartifact.FromHFPath(path)
	if err != nil {
		return artifact.ID{}, err
	}
	_, definition, _, err := hostTranscription(path, inventory)
	return definition.ID, err
}

// reviewedRecognizer resolves the reviewed declarations for what the
// checkpoint declares itself to be, and refuses a checkpoint no reviewed
// declaration answers for rather than binding it to another family's.
func reviewedRecognizer(path string) (speechrecognition.RecognizerSpec, error) {
	var declared struct {
		ModelType string `json:"model_type"`
	}
	if err := jsonfile.Decode(filepath.Join(path, "config.json"), &declared); err != nil {
		return speechrecognition.RecognizerSpec{}, fmt.Errorf("transcription: checkpoint configuration: %w", err)
	}
	reviewed, known, err := audioparity.RecognizerSpecFor(declared.ModelType)
	if err != nil {
		return speechrecognition.RecognizerSpec{}, err
	}
	if !known {
		return speechrecognition.RecognizerSpec{}, fmt.Errorf("transcription: no reviewed declaration answers for model type %q", declared.ModelType)
	}
	var declaration speechrecognition.Declaration
	if err := strictjson.DecodeBytes(reviewed.Execution, &declaration); err != nil {
		return speechrecognition.RecognizerSpec{}, fmt.Errorf("transcription: %s execution declaration: %w", declared.ModelType, err)
	}
	var transducer *speechrecognition.TransducerBinding
	if len(reviewed.Transducer) != 0 {
		var binding speechrecognition.TransducerBinding
		if err := strictjson.DecodeBytes(reviewed.Transducer, &binding); err != nil {
			return speechrecognition.RecognizerSpec{}, fmt.Errorf("transcription: %s decoder declaration: %w", declared.ModelType, err)
		}
		transducer = &binding
	}
	return speechrecognition.RecognizerSpec{
		Declaration: declaration, Frontend: reviewed.Frontend,
		Grouping: reviewed.Grouping, Blank: reviewed.Blank, Transducer: transducer,
	}, nil
}

// OpenRecognizer loads the speech recognizer at path against its reviewed
// declarations, for a caller that transcribes audio directly, as an
// evaluation does when it uses a recognizer to judge another model's speech.
func OpenRecognizer(ctx context.Context, path string, memoryBytes uint64) (*speechrecognition.Recognizer, error) {
	spec, err := reviewedRecognizer(path)
	if err != nil {
		return nil, err
	}
	return speechrecognition.LoadRecognizer(ctx, path, spec, memoryBytes)
}

// loadRecognizer loads the checkpoint against its reviewed declarations.
func loadRecognizer(ctx context.Context, _ artifact.Repository, path string, program recipe.Program, request speechrecognition.TranscriptionRequest) (*speechrecognition.Recognizer, error) {
	spec, err := reviewedRecognizer(path)
	if err != nil {
		return nil, err
	}
	recognizer, err := speechrecognition.LoadRecognizer(ctx, path, spec, request.MemoryBytes)
	if err != nil {
		return nil, err
	}
	for _, node := range program.Definition().Nodes {
		if node.Placement == recipe.PlacementHybrid {
			if err := recognizer.BindDevice(ctx, 0); err != nil {
				return nil, errors.Join(err, recognizer.Close())
			}
		}
	}
	return recognizer, nil
}

// activityInventory is a whole-recording activity checkpoint: its weights and
// the feature statistics its frontend was declared from.
func activityInventory(ctx context.Context, path string, identify modelartifact.Identifier) (modelartifact.Inventory, error) {
	return modelartifact.FromFiles(ctx, path, []modelartifact.FileSpec{
		{Path: filepath.Join(path, activityWeights), Name: "weights", Role: artifact.ComponentWeights},
		{Path: filepath.Join(path, "cmvn.ark"), Name: "cmvn", Role: artifact.ComponentPreprocessor},
	}, identify)
}

// activityWeights is the checkpoint file an activity model directory holds.
const activityWeights = "model.pth.tar"

// loadActivityDetector resolves the reviewed declarations by the digest of
// the checkpoint's weights and refuses weights no reviewed declaration
// answers for, rather than binding them to another checkpoint's tensors.
func loadActivityDetector(ctx context.Context, _ artifact.Repository, path string, _ recipe.Program, request speechactivity.DetectionRequest) (*speechactivity.OfflineDetector, error) {
	inventory, err := activityInventory(ctx, path, nil)
	if err != nil {
		return nil, fmt.Errorf("activity detection: checkpoint: %w", err)
	}
	var digest, cmvn string
	for _, component := range inventory.Manifest.Components {
		if component.Role == artifact.ComponentWeights {
			digest = component.Artifact.DigestHex()
		} else if component.Role == artifact.ComponentPreprocessor {
			cmvn = component.Artifact.DigestHex()
		}
	}
	reviewed, known, err := audioparity.ActivityDetectorFor(digest, cmvn)
	if err != nil {
		return nil, err
	}
	if !known {
		return nil, fmt.Errorf("activity detection: no reviewed declaration answers for weights %s", digest)
	}
	return speechactivity.NewOfflineDetector(ctx, filepath.Join(path, activityWeights), reviewed.Network, reviewed.Frontend, reviewed.Policy, reviewed.Events, request.MemoryBytes)
}

// speechExecutor gives a speech request to one of two executors over the same
// request, model and stages, by its frame limit. How many segments a text is
// read in is known only to a loaded model, and a stored answer is looked for
// before any load, so the limit decides. A request with no limit, or a limit
// of zero, is read whole. Any other goes to the bounded preview, a request
// that does not decode among them, so it is refused as it always was. The
// executor chosen decodes the request again; the two never share an answer,
// because the limit is part of the request an answer is kept under.
func speechExecutor(preview, whole capabilityruntime.Executor) capabilityruntime.Executor {
	return func(ctx context.Context, store artifact.Repository, path string, execution modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
		var request speechsynth.SynthesisRequest
		decoded := strictjson.DecodeBytes([]byte(raw), &request) == nil
		// A request that names no voice, prepared voice or reference recording is read in the reference's default voice
		// (speechsynth.DefaultVoice), which the request then names, so the answer kept for it is kept under what ran.
		if decoded && strings.TrimSpace(request.Voice) == "" && !request.PreparedVoice.Valid() && !request.ReferenceAudio.Valid() {
			voice, err := speechsynth.DefaultVoice(path)
			if err != nil {
				return nil, err
			}
			var fields map[string]json.RawMessage
			if err := json.Unmarshal([]byte(raw), &fields); err != nil {
				return nil, err
			}
			// A string always encodes.
			fields["voice"], _ = json.Marshal(voice)
			named, err := json.Marshal(fields)
			if err != nil {
				return nil, err
			}
			raw = string(named)
		}
		if decoded && request.MaxFrames == 0 {
			return whole(ctx, store, path, execution, raw)
		}
		return preview(ctx, store, path, execution, raw)
	}
}

// speechCapability reads texts aloud with the model a directory holds: Drama 3 where it holds GGUF files, Pocket TTS
// elsewhere.
func speechCapability() Capability {
	return Capability{
		Resolve: func(ctx context.Context, path string, identify modelartifact.Identifier) (Source, error) {
			text, sound, err := drama3.Files(path)
			if err != nil {
				return Source{}, err
			}
			if text == "" {
				inventory, err := speechsynth.Inventory(ctx, path, identify)
				return Source{Inventory: inventory}, err
			}
			inventory, err := modelartifact.FromFiles(ctx, path, []modelartifact.FileSpec{
				{Path: text, Name: "text", Role: artifact.ComponentWeights},
				{Path: sound, Name: "sound", Role: artifact.ComponentWeights},
			}, identify)
			return definitionSource(inventory, err, modelrecipe.CodecSpeechDefinition)
		},
		Execute: capabilityruntime.ExecutorCatalog{
			modelrecipe.ModuleSpeechTokenize:   lazyExecutor(defaultSpeechExecutor),
			modelrecipe.ModuleCodecSpeechSpeak: lazyExecutor(dramaExecutor),
		}.Execute,
	}
}

// heldClaim names a GGUF file's bytes by the identity the process holds for them (heldfile.Session), so opening it does
// not read them once more.
func heldClaim(path string) (modelartifact.Claimer, error) {
	id, size, err := heldIdentity(path, artifact.KindTensorSet)
	if err != nil {
		return nil, err
	}
	return func(string) (artifact.ID, uint64, bool) { return id, size, true }, nil
}

func heldIdentity(path string, kind artifact.Kind) (artifact.ID, uint64, error) {
	held, err := heldfile.Session.Identity(path)
	if err != nil {
		return artifact.ID{}, 0, err
	}
	info, err := os.Stat(path)
	if err != nil {
		return artifact.ID{}, 0, err
	}
	id, err := artifact.NewID(kind, held.Digest())
	return id, uint64(info.Size()), err
}

// dramaExecutor keeps Drama 3 loaded between requests, until another model asks for the card.
func dramaExecutor() capabilityruntime.Executor {
	director, err := capabilityruntime.NewModelSessionDirector[drama3.Request, *drama3.Speaker, speechsynth.Audio](
		"speech", imageDevice, recipe.SessionRequestCapacity,
		drama3.Request.Validate,
		func(ctx context.Context, store artifact.Repository, path string, _ recipe.Program, _ drama3.Request) (*drama3.Speaker, error) {
			text, sound, err := drama3.Files(path)
			if err != nil {
				return nil, err
			}
			claim, err := heldClaim(text)
			if err != nil {
				return nil, err
			}
			runner, err := enhancerchat.OpenRunner(ctx, store, text, claim)
			if err != nil {
				return nil, err
			}
			return drama3.Open(ctx, runner, sound)
		},
		func(context.Context, *drama3.Speaker, drama3.Request) error { return nil },
		drama3.RegisterRuntime,
	)
	if err != nil {
		return sessionExecutor(director, err)
	}
	return director.ReadsOnMiss(func(ctx context.Context, store artifact.Repository, _ string, request drama3.Request) (drama3.Request, error) {
		return request.Read(ctx, store)
	}).Executor()
}

func defaultSpeechExecutor() capabilityruntime.Executor {
	return speechReadings(speechsynth.LoadSynthesizer)
}

// speechReadings binds both readings to the model load gives:
// the bounded preview and the whole reading, which differ only in the stages
// each binds. The loader is a parameter so that a test with no model file
// holds which binding stands on which side of speechExecutor.
func speechReadings(load func(string) (*speechsynth.Synthesizer, error)) capabilityruntime.Executor {
	loaded := func(ctx context.Context, repository artifact.Repository, path string, program recipe.Program, request speechsynth.SynthesisRequest) (*speechsynth.Synthesizer, error) {
		synthesizer, err := load(path)
		if err == nil {
			err = synthesizer.RestoreRecipe(ctx, repository, program.Definition())
		}
		if err == nil {
			_, err = synthesizer.BindVoice(ctx, repository, program.Definition(), request)
		}
		return synthesizer, err
	}
	return speechExecutor(
		capabilityruntime.JSONScalar[speechsynth.SynthesisRequest, *speechsynth.Synthesizer, speechsynth.Audio](
			"speech", speechsynth.ValidateSynthesisRequest, loaded, speechsynth.RegisterRuntime),
		capabilityruntime.JSONScalar[speechsynth.SynthesisRequest, *speechsynth.Synthesizer, speechsynth.Audio](
			"speech", speechsynth.ValidateSynthesisRequest, loaded, speechsynth.RegisterWholeText))
}

func tabularInventory(ctx context.Context, path string, identify modelartifact.Identifier) (modelartifact.Inventory, error) {
	var specs []modelartifact.FileSpec
	for _, head := range tabularicl.Tasks() {
		specs = append(specs,
			modelartifact.FileSpec{Path: filepath.Join(path, head, "config.json"), Name: head + "/config", Role: artifact.ComponentConfig},
			modelartifact.FileSpec{Path: filepath.Join(path, head, "model.safetensors"), Name: head + "/weights", Role: artifact.ComponentWeights},
		)
	}
	return modelartifact.FromFiles(ctx, path, specs, identify)
}

func thoughtBankInventory(ctx context.Context, path string, identify modelartifact.Identifier) (modelartifact.Inventory, error) {
	return modelartifact.FromFiles(ctx, path, []modelartifact.FileSpec{
		{Path: filepath.Join(path, "model.pt"), Name: "weights", Role: artifact.ComponentWeights},
		{Path: filepath.Join(path, "tokenizer.json"), Name: "tokenizer", Role: artifact.ComponentTokenizer},
		{Path: filepath.Join(path, "generation_config.json"), Name: "generation", Role: artifact.ComponentConfig},
	}, identify)
}

func planMusic(ctx context.Context, store artifact.Repository, path string, selection modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
	var r latentmusic.Request
	if err := strictjson.DecodeBytes([]byte(raw), &r); err != nil {
		return nil, err
	}
	current, err := modelrecipe.RefreshCapabilityExecution(ctx, store, selection)
	if err != nil {
		return nil, err
	}
	inventory, err := modelrecipe.ACEStepInventory(ctx, path, func(_ context.Context, file string, kind artifact.Kind) (artifact.ID, uint64, error) {
		return heldIdentity(file, kind)
	})
	if err != nil {
		return nil, err
	}
	if inventory.Manifest.ID != current.Program.Definition().Model {
		return nil, errors.New("music planner differs from active model")
	}
	input, err := capabilityruntime.RequestContent("music-plan", r)
	if err != nil {
		return nil, err
	}
	g, err := latentmusic.Open(path)
	if err != nil {
		return nil, err
	}
	song, err := g.Plan(ctx, r)
	return capabilityruntime.Measured{Input: input, Output: song}, errors.Join(err, g.Close())
}

func musicCapability() Capability {
	return Capability{Resolve: ACEStepSource, Plan: capabilityruntime.ExecutorCatalog{modelrecipe.ModuleACEStepPlan: planMusic}.Execute, Execute: lazyExecutor(func() capabilityruntime.Executor {
		return sessionExecutor(capabilityruntime.NewModelSessionDirector[latentmusic.Request, *latentmusic.Generator, latentmusic.Audio](
			"audio-generation", imageDevice, recipe.SessionRequestCapacity, latentmusic.Request.Validate,
			func(ctx context.Context, _ artifact.Repository, path string, _ recipe.Program, _ latentmusic.Request) (*latentmusic.Generator, error) {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				return latentmusic.Open(path)
			}, func(ctx context.Context, _ *latentmusic.Generator, _ latentmusic.Request) error { return ctx.Err() }, latentmusic.RegisterRuntime))
	}), ValidationInput: func(_, prompt string) (string, error) {
		raw, err := json.Marshal(latentmusic.Request{Caption: prompt, Duration: latentmusic.DefaultDuration, Instrumental: true, Schedule: latentmusic.Turbo})
		return string(raw), err
	}}
}
