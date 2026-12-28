package speechsynth

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
	"overgo/internal/trainingprogram"
	"overgo/internal/workflowruntime"
)

var audioContract = artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.speech-audio.v1"}

type SynthesisRequest struct {
	Text string `json:"text"`
	// MaxFrames stops a bounded preview after that many frames. Zero, which
	// is how an absent limit reads, asks for the whole text read aloud.
	MaxFrames     int         `json:"max_frames"`
	Seed          int64       `json:"seed"`
	Voice         string      `json:"voice,omitempty"`
	PreparedVoice artifact.ID `json:"prepared_voice,omitzero" label:"Prepared voice"`
	// ReferenceAudio alone is read to its end, its preparation bounded by what the store keeps: the recording and
	// the voice prepared from it. An end sample cuts it short and a memory budget bounds the preparation further.
	ReferenceAudio       artifact.ID `json:"reference_audio,omitzero" label:"Reference recording" media:"audio"`
	ReferenceStartSample int         `json:"reference_start_sample,omitzero"`
	ReferenceEndSample   int         `json:"reference_end_sample,omitzero"`
	VoiceMemoryBytes     int64       `json:"voice_memory_bytes,omitzero" label:"Voice preparation memory budget (bytes)"`
	// Temperature scales the flow noise variance (std = sqrt(temp));
	// zero defers to the artifact's declared default.
	Temperature float64 `json:"temperature,omitzero"`
}

type Audio struct {
	// Complete records the native post-EOS stop. A bounded preview can be
	// false; a whole reading is published only when it is true. A value
	// rebuilt from a stored WAV carries no completeness and reads false, and
	// cmd/recipe prints the field.
	Complete   bool      `json:"complete"`
	PCM        []float32 `json:"pcm"`
	SampleRate int       `json:"sample_rate"`
	Channels   int       `json:"channels"`
}

type generationPlan struct {
	tokens    []int
	maxFrames int
	// framesAfterEnd is how many frames are generated after the end of speech
	// is first seen, as the model's own code generates them.
	framesAfterEnd int
	seed           int64
	voice          string
	temperature    float64
}

func ValidateSynthesisRequest(request SynthesisRequest) error {
	if strings.TrimSpace(request.Text) == "" || request.MaxFrames < tensor.FirstOffset {
		return errors.New("speechsynth: synthesis requires text, and a frame limit may not be negative")
	}
	if err := request.validateVoice(); err != nil {
		return err
	}
	if request.Temperature < 0 || math.IsNaN(request.Temperature) || math.IsInf(request.Temperature, 0) {
		return errors.New("speechsynth: temperature must be finite and nonnegative")
	}
	return nil
}

// referenceEOSThreshold is the reference decode API's end-of-speech
// logit threshold; the artifact config declares no override.
const referenceEOSThreshold = -4.0

type Synthesizer struct {
	model       *Model
	tokenizer   *Unigram
	directory   string
	boundRecipe artifact.ID
	// defaultTemperature is the artifact-declared flow noise variance
	// used when a request does not state one.
	defaultTemperature float64
	removeSemicolons   bool
	// voices caches loaded voice states by name.
	voices  map[string]*VoiceState
	voiceMu sync.Mutex
}

func LoadSynthesizer(directory string) (*Synthesizer, error) {
	model, err := Load(directory)
	if err != nil {
		return nil, err
	}
	tokenizer, err := LoadTokenizer(filepath.Join(directory, "tokenizer.model"))
	if err != nil {
		return nil, err
	}
	var config struct {
		DefaultTemperature float64 `json:"default_temperature"`
		RemoveSemicolons   bool    `json:"remove_semicolons"`
	}
	if err := jsonfile.Decode(filepath.Join(directory, "pockettts_config.json"), &config); err != nil {
		return nil, fmt.Errorf("speechsynth: artifact config: %w", err)
	}
	if config.DefaultTemperature <= 0 {
		return nil, errors.New("speechsynth: artifact declares no default temperature")
	}
	return &Synthesizer{
		model: model, tokenizer: tokenizer, directory: directory,
		defaultTemperature: config.DefaultTemperature, removeSemicolons: config.RemoveSemicolons, voices: map[string]*VoiceState{},
	}, nil
}

// RestoreRecipe applies a verified trained surface while retaining the immutable base codec and tokenizer.
// Serving reads no optimizer or sampler payload and never activates a recipe.
func (s *Synthesizer) RestoreRecipe(ctx context.Context, repository artifact.Repository, definition recipe.Definition) error {
	id, found := definition.PrimaryDependency(recipe.DependencyCheckpoint)
	if !found {
		if s != nil && s.boundRecipe.Valid() && s.boundRecipe != definition.ID {
			return errors.New("speechsynth: changing to a base recipe requires a fresh model load")
		}
		if s != nil {
			s.boundRecipe = definition.ID
		}
		return nil
	}
	if err := definition.ValidateIdentity(); err != nil {
		return err
	}
	if !s.complete() {
		return errors.New("speechsynth: checkpoint requires a complete base")
	}
	base, err := modelrecipe.CapabilityDefinition(recipe.TaskSpeech, definition.Model)
	if err != nil {
		return err
	}
	expected, err := modelrecipe.AdaptedSpeechDefinition(base, id)
	if err != nil || expected.ID != definition.ID {
		return errors.Join(err, errors.New("speechsynth: trained recipe topology differs"))
	}
	inventory, err := Inventory(ctx, s.directory, nil)
	if err != nil || inventory.Manifest.ID != base.Model {
		return errors.Join(errors.New("speechsynth: frozen base inventory differs"), err)
	}
	content, err := artifact.RequireTypedContent(ctx, repository, id)
	if err != nil {
		return err
	}
	checkpoint, err := trainingprogram.ParseCheckpoint(content.Data)
	if err != nil || checkpoint.ID() != id || checkpoint.Model != base.Model ||
		!slices.Contains(checkpoint.Lineage, trainingprogram.LineageParent{Artifact: base.ID, Relation: artifact.RelationDependsOn}) {
		return errors.Join(errors.New("speechsynth: checkpoint base lineage differs"), err)
	}
	parents, err := repository.Parents(ctx, id)
	if err != nil {
		return err
	}
	for _, edge := range append(checkpoint.ArtifactLineage(), artifact.Lineage{Child: id, Parent: checkpoint.Weights, Relation: artifact.RelationContains}) {
		if !slices.Contains(parents, edge) {
			return errors.New("speechsynth: checkpoint lineage is incomplete")
		}
	}
	directory, err := artifact.AvailablePath(ctx, repository, id, artifact.LocationDirectory)
	if err != nil {
		return err
	}
	loaded, err := trainingprogram.ReadCheckpoint(directory)
	if err != nil || loaded.ID() != id {
		return errors.Join(errors.New("speechsynth: checkpoint publication differs"), err)
	}
	weights, err := s.model.checkpointWeights(directory)
	if err != nil {
		return err
	}
	targets, _ := s.model.TrainedTensors(true)
	parameters := 0
	for _, values := range targets {
		parameters += len(values)
	}
	if checkpoint.ParameterCount != parameters {
		return errors.New("speechsynth: checkpoint parameter count differs")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	for name, values := range targets {
		copy(values, weights[name])
	}
	s.voiceMu.Lock()
	clear(s.voices)
	s.boundRecipe = definition.ID
	s.voiceMu.Unlock()
	return nil
}

func (s *Synthesizer) complete() bool {
	return s != nil && s.model != nil && s.model.Codec != nil && s.tokenizer != nil
}

func (s *Synthesizer) tokenize(request SynthesisRequest) (generationPlan, error) {
	if !s.complete() {
		return generationPlan{}, errors.New("speechsynth: incomplete synthesizer")
	}
	if err := ValidateSynthesisRequest(request); err != nil {
		return generationPlan{}, err
	}
	text, framesAfterEnd, err := spokenText(request.Text, s.removeSemicolons)
	if err != nil {
		return generationPlan{}, err
	}
	tokens, err := s.tokenizer.Encode(text)
	if err != nil {
		return generationPlan{}, err
	}
	temperature := request.Temperature
	if temperature == 0 {
		temperature = s.defaultTemperature
	}
	return generationPlan{
		tokens: tokens, maxFrames: request.MaxFrames, framesAfterEnd: framesAfterEnd, seed: request.Seed,
		voice: request.voiceKey(), temperature: temperature,
	}, nil
}

// voiceState resolves and caches one named artifact voice.
func (s *Synthesizer) voiceState(name string) (*VoiceState, error) {
	s.voiceMu.Lock()
	defer s.voiceMu.Unlock()
	if voice, ok := s.voices[name]; ok {
		return voice, nil
	}
	path, err := ResolveVoicePath(s.directory, name)
	if err != nil {
		return nil, err
	}
	voice, err := LoadVoiceState(path, s.model.Dims)
	if err != nil {
		return nil, err
	}
	s.voices[name] = voice
	return voice, nil
}

// frameNoise fills the noise one frame of a generation starts from.
type frameNoise func(step int, values []float32)

// seededNoise is the noise a served generation draws: normal values of the
// plan's temperature, from the plan's seed.
func seededNoise(plan generationPlan) frameNoise {
	random := rand.New(rand.NewSource(plan.seed))
	deviation := math.Sqrt(plan.temperature)
	return func(_ int, values []float32) {
		for index := range values {
			values[index] = float32(deviation * random.NormFloat64())
		}
	}
}

func (s *Synthesizer) generate(ctx context.Context, plan generationPlan) (LatentBatch, error) {
	return s.generateFrom(ctx, plan, seededNoise(plan))
}

// generateFrom generates the plan's frames from the noise given: the voice's
// stored state, then the text, then frames until the end of speech is seen and
// the plan's frames after it.
//
// Speech's parts are named for a ledger that reads them (processmeasure.Stage, served-parts), as a clip's are: the voice
// read, the latents generated, and, in decode, the latents decoded.
func (s *Synthesizer) generateFrom(ctx context.Context, plan generationPlan, noise frameNoise) (LatentBatch, error) {
	reading := processmeasure.Stage(ctx, "speech voice read")
	voice, params, err := s.prepareGeneration(plan, noise)
	reading()
	if err != nil {
		return LatentBatch{}, err
	}
	defer processmeasure.Stage(ctx, "speech latents generated")()
	latents, _, err := s.model.GenerateLatentsWithVoice(ctx, voice, plan.tokens, params)
	return latents, err
}

func (s *Synthesizer) prepareGeneration(plan generationPlan, noise frameNoise) (*VoiceState, GenerateParams, error) {
	params := GenerateParams{MaxFrames: plan.maxFrames, EOSThreshold: referenceEOSThreshold, FramesAfterEOS: plan.framesAfterEnd, NoiseAt: noise}
	if !s.complete() || len(plan.tokens) == tensor.FirstOffset || plan.maxFrames <= tensor.FirstOffset ||
		plan.voice == "" || plan.temperature <= 0 {
		return nil, params, errors.New("speechsynth: invalid generation plan")
	}
	voice, err := s.voiceState(plan.voice)
	if err != nil {
		return nil, params, err
	}
	return voice, params, nil
}

func (s *Synthesizer) decode(ctx context.Context, latents LatentBatch) (Audio, error) {
	if !s.complete() {
		return Audio{}, errors.New("speechsynth: incomplete synthesizer")
	}
	if err := context.Cause(ctx); err != nil {
		return Audio{}, err
	}
	decoding := processmeasure.Stage(ctx, "speech latents decoded")
	pcm, err := s.model.LatentsToPCM(ctx, latents)
	decoding()
	if err != nil {
		return Audio{}, err
	}
	if err := context.Cause(ctx); err != nil {
		return Audio{}, err
	}
	return Audio{PCM: pcm, SampleRate: s.model.Codec.SampleRate, Channels: tensor.SingletonExtent, Complete: latents.Complete}, nil
}

// RegisterRuntime binds one synthesizer to its recipe stage.
func RegisterRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, synthesizer *Synthesizer) error {
	if synthesizer == nil {
		return errors.New("speechsynth: incomplete runtime binding")
	}
	if err := workflowruntime.RegisterContextStage(runtime, modelrecipe.ModuleSpeechTokenize, modelID,
		func(ctx context.Context, request SynthesisRequest) (generationPlan, error) {
			if err := context.Cause(ctx); err != nil {
				return generationPlan{}, err
			}
			return synthesizer.tokenize(request)
		}, nil); err != nil {
		return err
	}
	// Persist the expensive stage through the existing receipt owner so recovery
	// can decode or replay a completed segment without generating it again.
	latentsContract := artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.speech-latents.v1"}
	if err := workflowruntime.RegisterContextStage(runtime, modelrecipe.ModuleSpeechGenerate, modelID,
		synthesizer.generate, func(latents LatentBatch) (artifact.Content, error) {
			return artifact.JSONContent(latentsContract, latents)
		}); err != nil {
		return err
	}
	return workflowruntime.RegisterContextStage(runtime, modelrecipe.ModuleSpeechDecode, modelID,
		synthesizer.decode, func(audio Audio) (artifact.Content, error) { return artifact.JSONContent(audioContract, audio) })
}
