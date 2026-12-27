package enhancerchat

import (
	"context"
	"errors"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/hfconvert"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelartifact"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
)

// OpenRunner opens the language model at path, a GGUF file or a Hugging Face directory, that another model reads through,
// its weights on the card, whether or not a recipe is published for it. claims name a file's bytes without reading them.
func OpenRunner(ctx context.Context, store artifact.Reader, path string, claims ...modelartifact.Claimer) (*inference.Runner, error) {
	candidate, err := modelintake.PrepareInferenceCandidate(ctx, store, path, modelintake.SessionOverride{}, recipe.ResidencyDeviceNative, claims...)
	if err != nil {
		return nil, err
	}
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

// Open opens the chat model the folder at directory serves, as overgo serves a Hugging Face directory it has not
// published (modelintake.PrepareInferenceCandidate), and the chat its runner answers with: the request in the chat
// template under the system prompt with thinking off, sampled by config with a sampler of its own for each answer,
// decoded without its special tokens and trimmed of the runes trim names; close closes the runner.
func Open(ctx context.Context, store artifact.Reader, directory string, config sampling.Config, trim func(rune) bool) (chat Chat, close func() error, err error) {
	runner, err := OpenRunner(ctx, store, directory)
	if err != nil {
		return nil, nil, err
	}
	return Bind(runner, config, trim), runner.Close, nil
}

// Bind uses an open runner with a fresh sampler for each answer.
// The caller retains ownership of the runner.
func Bind(runner *inference.Runner, config sampling.Config, trim func(rune) bool) Chat {
	return func(ctx context.Context, system, request string, maxTokens int) (string, error) {
		text, err := runner.FormatChatWithOptions([]modelapi.ChatMessage{
			{Role: modelapi.ChatRoleSystem, Content: system}, {Role: modelapi.ChatRoleUser, Content: request},
		}, modelapi.ChatFormatOptions{AddGenerationPrompt: true, EnableThinking: false})
		if err != nil {
			return "", err
		}
		prompt, err := runner.TokenizeText(text, false, true)
		if err != nil {
			return "", err
		}
		sampler, err := sampling.New(config)
		if err != nil {
			return "", err
		}
		ids, _, err := runner.Generate(ctx, "", modelapi.GenerateOptions{PromptTokenIDs: prompt, PenaltiesFrom: len(prompt), MaxNewTokens: maxTokens, Sampler: sampler})
		if err != nil {
			return "", err
		}
		answer, err := runner.Vocab().Decode(ids[len(prompt):], false)
		if err != nil {
			return "", err
		}
		return strings.TrimFunc(answer, trim), nil
	}
}
