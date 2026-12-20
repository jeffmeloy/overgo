package main

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/mediacapability"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

// transcriptionManifest deliberately keeps target-bearing suite data and
// target-free prediction data in separate files. The manifest binds both to
// the exact execution authorities expected on every stored prediction run.
type transcriptionManifest struct {
	Suite       string `json:"suite"`
	Predictions string `json:"predictions"`
	transcriptionAuthority
}

// transcriptionAuthority binds both manifest formats to the same execution.
// A resource manifest can leave these fields for the recognizer to supply.
type transcriptionAuthority struct {
	ModelDefinition artifact.ID `json:"model_definition,omitzero"`
	RuntimeRecipe   artifact.ID `json:"runtime_recipe,omitzero"`
	CodeCommit      string      `json:"code_commit,omitzero"`
	Environment     artifact.ID `json:"environment,omitzero"`
}

type transcriptionResourceManifest struct {
	Suite string      `json:"suite"`
	Model artifact.ID `json:"model,omitzero"`
	transcriptionAuthority
	MemoryBytes uint64                                  `json:"memory_bytes"`
	Options     evaluation.TranscriptionResourceOptions `json:"options"`
	Inputs      []transcriptionResourceManifestInput    `json:"inputs"`
}

type transcriptionResourceManifestInput struct {
	Name   string                        `json:"name"`
	Path   string                        `json:"path"`
	Origin dataset.AudioPayloadOrigin    `json:"origin"`
	Policy dataset.AudioInspectionPolicy `json:"policy"`
}

func evaluateTranscriptionManifest(ctx context.Context, repository, path string) error {
	if ctx == nil {
		return errors.New("evaluate: transcription context is absent")
	}
	var manifest transcriptionManifest
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(path), &manifest); err != nil {
		return fmt.Errorf("evaluate: decode transcription manifest: %w", err)
	}
	base, err := filepath.Abs(filepath.Dir(path))
	if err != nil {
		return err
	}
	manifest.Suite = resolveEvaluationPath(base, manifest.Suite)
	manifest.Predictions = resolveEvaluationPath(base, manifest.Predictions)
	if manifest.Suite == "" || manifest.Predictions == "" {
		return errors.New("evaluate: transcription suite or predictions are absent")
	}
	var suite evaluation.TranscriptionSuite
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(manifest.Suite), &suite); err != nil {
		return fmt.Errorf("evaluate: decode transcription suite: %w", err)
	}
	var predictions []evaluation.TranscriptionPrediction
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(manifest.Predictions), &predictions); err != nil {
		return fmt.Errorf("evaluate: decode transcription predictions: %w", err)
	}
	compiled, err := evaluation.CompileTranscription(suite)
	if err != nil {
		return err
	}
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	plan, err := manifest.bind(ctx, store, compiled, suite.Prompt)
	if err != nil {
		return err
	}
	report, err := evaluation.EvaluateTranscription(ctx, store, compiled, plan, predictions)
	if err != nil {
		return err
	}
	fmt.Printf("transcription report %s plan=%s utterances=%d wer=%.6f cer=%.6f admission_failures=%d inference_failures=%d silent_control_failures=%d\n",
		report.ID, report.Plan, report.Overall.Utterances, report.Overall.WordErrorRate, report.Overall.CharacterErrorRate,
		report.Overall.AdmissionFailures, report.Overall.InferenceFailures, report.Overall.SilentControlFailures,
	)
	return nil
}

// evaluateTranscriptionResourceManifest executes the corpus the manifest at path names. A manifest that names no
// model is run by the recognizer directory given, on the device ordinal where its recipe runs on a card (bindRecognizer);
// one that names its model takes no recognizer.
func evaluateTranscriptionResourceManifest(ctx context.Context, repository, path, recognizer string, ordinal int) error {
	if ctx == nil {
		return errors.New("evaluate: transcription resource context is absent")
	}
	var manifest transcriptionResourceManifest
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(path), &manifest); err != nil {
		return fmt.Errorf("evaluate: decode transcription resource manifest: %w", err)
	}
	base, err := filepath.Abs(filepath.Dir(path))
	if err != nil {
		return err
	}
	var suite evaluation.TranscriptionSuite
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(resolveEvaluationPath(base, manifest.Suite)), &suite); err != nil {
		return fmt.Errorf("evaluate: decode transcription resource suite: %w", err)
	}
	if unbound := !manifest.RuntimeRecipe.Valid(); unbound != (recognizer != "") || unbound && suite.Prompt != "" {
		return errors.New("evaluate: a transcription manifest names its model, or names none and is run with -model-path <recognizer directory>; a projected one names its own")
	}
	if suite.Prompt != "" {
		revision, err := modelintake.CleanRevision(ctx)
		if err != nil {
			return err
		}
		if manifest.CodeCommit != revision {
			return errors.New("evaluate: transcription execution commit differs from clean producer")
		}
	}
	inputs := manifestInputs(base, manifest.Inputs, suite.Cases)
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	if recognizer != "" {
		source, err := discovery.Identified(ctx, store, recognizer, mediacapability.Catalog()[recipe.TaskTranscription].Resolve)
		if err != nil {
			return fmt.Errorf("evaluate: %s is no transcription model: %w", recognizer, err)
		}
		commit, err := modelintake.CleanRevision(ctx)
		if err != nil {
			return err
		}
		if err := bindRecognizer(ctx, store, &manifest, source.Inventory.Manifest.ID, commit, ordinal, processReading()); err != nil {
			return err
		}
	}
	if err := prepareTranscriptionSelection(ctx, store, &suite, inputs, manifest.MemoryBytes); err != nil {
		return err
	}
	compiled, err := evaluation.CompileTranscription(suite)
	if err != nil {
		return err
	}
	plan, err := manifest.bind(ctx, store, compiled, suite.Prompt)
	if err != nil {
		return err
	}
	report, err := evaluation.EvaluateTranscriptionResources(
		ctx, store, compiled, plan, manifest.Model, inputs, manifest.Options,
		manifest.MemoryBytes, loadTranscriptionRuntime,
	)
	if err != nil {
		return err
	}
	fmt.Printf("transcription resource report %s plan=%s quality=%s runs=%d audio_seconds=%.6f wall_seconds=%.6f rtf=%.6f process_allocations=%d peak_host_bytes=unavailable admission_failures=%d inference_failures=%d\n",
		report.ID, report.Plan, report.Quality, report.Summary.Runs, report.Summary.AudioSeconds,
		report.Summary.WallSeconds, report.Summary.RealTimeFactor, report.Summary.ProcessAllocations,
		report.Summary.AdmissionFailures, report.Summary.InferenceFailures,
	)
	return nil
}

// manifestInputs is the inputs a manifest names as a run reads them: each at its path, resolved against the
// manifest's directory, with the audio the suite's case of its name binds.
func manifestInputs(base string, named []transcriptionResourceManifestInput, cases []evaluation.TranscriptionCase) []evaluation.TranscriptionResourceInput {
	inputs := make([]evaluation.TranscriptionResourceInput, len(named))
	for index, input := range named {
		var audio artifact.ID
		for _, testCase := range cases {
			if testCase.Name == input.Name {
				audio = testCase.Source.Audio
				break
			}
		}
		inputs[index] = evaluation.TranscriptionResourceInput{
			Name: input.Name, Policy: input.Policy,
			Reference: dataset.AudioPayloadReference{Path: resolveEvaluationPath(base, input.Path), Audio: audio, Origin: input.Origin},
		}
	}
	return inputs
}

// bindRecognizer names, in a manifest that names no model, the recognizer model is: the transcription recipe active
// for it, which its scorecard row is, the definition that binds the two, the committed source the run executes, and
// the environment that recipe's work is done in, the host's or the card ordinal's with the libraries reading names,
// published. So every recognizer reads one corpus, each under its own recipe and nothing a manifest's author chose.
func bindRecognizer(ctx context.Context, store artifact.Repository, manifest *transcriptionResourceManifest, model artifact.ID, commit string, ordinal int, reading deviceReading) error {
	activation, _, err := modelrecipe.ResolveActiveCapability(ctx, store, model, recipe.TaskTranscription)
	if err != nil {
		return fmt.Errorf("evaluate: the recognizer %s has no active transcription recipe: %w", model, err)
	}
	definition := activation.Definition
	environment, err := capabilityEnvironment(recipe.TaskTranscription, definition, ordinal)
	if err != nil {
		return err
	}
	if environment, err = reading.named(environment, ordinal); err != nil {
		return err
	}
	if err := environment.Publish(ctx, store, "transcription-evaluation"); err != nil {
		return err
	}
	modelDefinition, err := modelrecipe.PublishTaskModelDefinition(ctx, store, definition.ID)
	if err != nil {
		return err
	}
	manifest.Model, manifest.ModelDefinition, manifest.RuntimeRecipe = model, modelDefinition, definition.ID
	manifest.CodeCommit, manifest.Environment = commit, environment.ID
	return nil
}

func (a transcriptionAuthority) bind(ctx context.Context, store artifact.Repository, compiled evaluation.TranscriptionPlan, prompt string) (evaluation.Plan, error) {
	environment, err := runrecord.RequireEnvironment(ctx, store, a.Environment)
	if err != nil {
		return evaluation.Plan{}, err
	}
	if !a.ModelDefinition.Valid() {
		a.ModelDefinition, err = modelrecipe.PublishTaskModelDefinition(ctx, store, a.RuntimeRecipe)
		if err != nil {
			return evaluation.Plan{}, err
		}
	}
	prompting := evaluation.PromptingRawCompletion
	if prompt != "" {
		prompting = evaluation.PromptingChatTemplate
	}
	return evaluation.BindTranscription(compiled, evaluation.ExactAuthorities{
		ModelDefinition: a.ModelDefinition, RuntimeRecipe: a.RuntimeRecipe,
		CodeCommit: strings.TrimSpace(a.CodeCommit), Environment: environment,
		Execution: evaluation.ExecutionPolicy{Lifecycle: evaluation.LifecycleResident, Prompting: prompting},
	})
}

func resolveEvaluationPath(base, value string) string {
	value = strings.TrimSpace(value)
	if value == "" || filepath.IsAbs(value) {
		return value
	}
	return filepath.Join(base, value)
}
