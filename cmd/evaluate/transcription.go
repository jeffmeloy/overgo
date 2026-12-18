package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
)

// transcriptionManifest deliberately keeps target-bearing suite data and
// target-free prediction data in separate files. The manifest binds both to
// the exact execution authorities expected on every stored prediction run.
type transcriptionManifest struct {
	Suite           string      `json:"suite"`
	Predictions     string      `json:"predictions"`
	ModelDefinition artifact.ID `json:"model_definition"`
	RuntimeRecipe   artifact.ID `json:"runtime_recipe"`
	CodeCommit      string      `json:"code_commit"`
	Environment     artifact.ID `json:"environment"`
}

type transcriptionResourceManifest struct {
	Suite           string                                  `json:"suite"`
	Model           artifact.ID                             `json:"model"`
	ModelDefinition artifact.ID                             `json:"model_definition"`
	RuntimeRecipe   artifact.ID                             `json:"runtime_recipe"`
	CodeCommit      string                                  `json:"code_commit"`
	Environment     artifact.ID                             `json:"environment"`
	MemoryBytes     uint64                                  `json:"memory_bytes"`
	Options         evaluation.TranscriptionResourceOptions `json:"options"`
	Inputs          []transcriptionResourceManifestInput    `json:"inputs"`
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
	manifestData, err := os.ReadFile(dataroot.ReadPath(path))
	if err != nil {
		return err
	}
	var manifest transcriptionManifest
	if err = strictjson.DecodeBytes(manifestData, &manifest); err != nil {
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
	suiteData, err := os.ReadFile(dataroot.ReadPath(manifest.Suite))
	if err != nil {
		return err
	}
	var suite evaluation.TranscriptionSuite
	if err = strictjson.DecodeBytes(suiteData, &suite); err != nil {
		return fmt.Errorf("evaluate: decode transcription suite: %w", err)
	}
	predictionData, err := os.ReadFile(dataroot.ReadPath(manifest.Predictions))
	if err != nil {
		return err
	}
	var predictions []evaluation.TranscriptionPrediction
	if err = strictjson.DecodeBytes(predictionData, &predictions); err != nil {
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
	prompting := evaluation.PromptingRawCompletion
	if suite.Prompt != "" {
		prompting = evaluation.PromptingChatTemplate
	}
	environment, err := runrecord.RequireEnvironment(ctx, store, manifest.Environment)
	if err != nil {
		return err
	}
	plan, err := bindTranscriptionPlan(ctx, store, compiled, evaluation.ExactAuthorities{
		ModelDefinition: manifest.ModelDefinition, RuntimeRecipe: manifest.RuntimeRecipe,
		CodeCommit: strings.TrimSpace(manifest.CodeCommit), Environment: environment,
		Execution: evaluation.ExecutionPolicy{Lifecycle: evaluation.LifecycleResident, Prompting: prompting},
	})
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

func evaluateTranscriptionResourceManifest(ctx context.Context, repository, path string) error {
	if ctx == nil {
		return errors.New("evaluate: transcription resource context is absent")
	}
	manifestData, err := os.ReadFile(dataroot.ReadPath(path))
	if err != nil {
		return err
	}
	var manifest transcriptionResourceManifest
	if err = strictjson.DecodeBytes(manifestData, &manifest); err != nil {
		return fmt.Errorf("evaluate: decode transcription resource manifest: %w", err)
	}
	base, err := filepath.Abs(filepath.Dir(path))
	if err != nil {
		return err
	}
	suiteData, err := os.ReadFile(dataroot.ReadPath(resolveEvaluationPath(base, manifest.Suite)))
	if err != nil {
		return err
	}
	var suite evaluation.TranscriptionSuite
	if err = strictjson.DecodeBytes(suiteData, &suite); err != nil {
		return fmt.Errorf("evaluate: decode transcription resource suite: %w", err)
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
	inputs := make([]evaluation.TranscriptionResourceInput, len(manifest.Inputs))
	for index, input := range manifest.Inputs {
		var audio artifact.ID
		for _, testCase := range suite.Cases {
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
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	if err := prepareTranscriptionSelection(ctx, store, &suite, inputs, manifest.MemoryBytes); err != nil {
		return err
	}
	compiled, err := evaluation.CompileTranscription(suite)
	if err != nil {
		return err
	}
	prompting := evaluation.PromptingRawCompletion
	if suite.Prompt != "" {
		prompting = evaluation.PromptingChatTemplate
	}
	environment, err := runrecord.RequireEnvironment(ctx, store, manifest.Environment)
	if err != nil {
		return err
	}
	plan, err := bindTranscriptionPlan(ctx, store, compiled, evaluation.ExactAuthorities{
		ModelDefinition: manifest.ModelDefinition, RuntimeRecipe: manifest.RuntimeRecipe,
		CodeCommit: strings.TrimSpace(manifest.CodeCommit), Environment: environment,
		Execution: evaluation.ExecutionPolicy{Lifecycle: evaluation.LifecycleResident, Prompting: prompting},
	})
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

func bindTranscriptionPlan(ctx context.Context, store artifact.Repository, compiled evaluation.TranscriptionPlan, authority evaluation.ExactAuthorities) (evaluation.Plan, error) {
	if !authority.ModelDefinition.Valid() {
		id, err := modelrecipe.PublishTaskModelDefinition(ctx, store, authority.RuntimeRecipe)
		if err != nil {
			return evaluation.Plan{}, err
		}
		authority.ModelDefinition = id
	}
	return evaluation.BindTranscription(compiled, authority)
}

func resolveEvaluationPath(base, value string) string {
	value = strings.TrimSpace(value)
	if value == "" || filepath.IsAbs(value) {
		return value
	}
	return filepath.Join(base, value)
}
