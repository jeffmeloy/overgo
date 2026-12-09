// Package evaluation owns compiled native evaluation.
package evaluation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/inference"
	"overgo/internal/processmeasure"
	"overgo/internal/sampling"
	"overgo/internal/tokenizer"
)

type ExactCase struct {
	Name            string  `json:"name"`
	Prompt          string  `json:"prompt"`
	MaxTokens       int     `json:"max_tokens"`
	Text            string  `json:"text"`
	PromptTokens    int     `json:"prompt_tokens"`
	GeneratedTokens int     `json:"generated_tokens"`
	DecodeMedianMS  float64 `json:"decode_median_ms,omitzero"`
	DecodeTokPerSec float64 `json:"decode_tok_per_sec,omitzero"`
	ServingPath     string  `json:"serving_path,omitzero"`
	DecodeMode      string  `json:"decode_mode,omitzero"`
}

type ExactSuite struct {
	Schema   string      `json:"schema"`
	Source   string      `json:"source"`
	ModelDir string      `json:"model_dir,omitzero"`
	Date     string      `json:"date,omitzero"`
	Cases    []ExactCase `json:"cases"`
}

// ProjectionFile is a repository file a projection case reads, by its path and exact identity.
type ProjectionFile struct {
	Kind     string      `json:"kind"`
	Path     string      `json:"path"`
	Artifact artifact.ID `json:"artifact"`
}

// ProjectionInput is a projection case's prompt: the JSON of its mode, the files it reads and its text.
type ProjectionInput struct {
	Kind  string           `json:"kind"`
	Files []ProjectionFile `json:"files"`
	Text  []string         `json:"text"`
	FPS   float64          `json:"fps,omitzero"`
}

// ProjectionFiles are the repository files the suite's projection cases read, by the paths their prompts name: what a
// run of the suite reads beside it, wherever they stand (a suite reads another's pictures). A case whose prompt is text
// and no JSON reads none.
func (suite ExactSuite) ProjectionFiles() ([]string, error) {
	var files []string
	for _, exact := range suite.Cases {
		if !json.Valid([]byte(exact.Prompt)) {
			continue
		}
		var input ProjectionInput
		if err := json.Unmarshal([]byte(exact.Prompt), &input); err != nil {
			return nil, fmt.Errorf("evaluation: exact case %s: %w", exact.Name, err)
		}
		for _, file := range input.Files {
			files = append(files, file.Path)
		}
	}
	return files, nil
}

type ExactPlan struct {
	identity artifact.ID
	dataset  artifact.ID
	split    artifact.ID
	suite    ExactSuite
}

const (
	exactDatasetMediaType = "application/vnd.overgo.exact-dataset+json"
	exactDatasetSchema    = "overgo/exact-dataset/v1"
	exactSplitMediaType   = "application/vnd.overgo.exact-split+json"
	exactSplitSchema      = "overgo/exact-split/v1"
)

var (
	errExactMismatch = errors.New("evaluation: exact mismatch")

	exactDatasetContract = artifact.DocumentContract{
		Kind: artifact.KindDataset, MediaType: exactDatasetMediaType, Schema: exactDatasetSchema,
	}
	exactSplitContract = artifact.DocumentContract{
		Kind: artifact.KindDatasetShard, MediaType: exactSplitMediaType, Schema: exactSplitSchema,
	}
)

type ExactResult struct {
	Name            string      `json:"name"`
	PromptTokens    int         `json:"prompt_tokens"`
	GeneratedTokens int         `json:"generated_tokens"`
	Text            string      `json:"text"`
	WallNS          uint64      `json:"wall_ns,omitzero"`
	Producer        artifact.ID `json:"producer,omitzero"`
}

type Generator interface {
	Generate(context.Context, string, inference.GenerateOptions) ([]tokenizer.TokenID, string, error)
}

func CompileExact(suite ExactSuite) (ExactPlan, error) {
	if strings.TrimSpace(suite.Schema) == "" || strings.TrimSpace(suite.Source) == "" || len(suite.Cases) == 0 {
		return ExactPlan{}, errors.New("evaluation: incomplete exact suite")
	}
	suite.Cases = slices.Clone(suite.Cases)
	for index, testCase := range suite.Cases {
		if strings.TrimSpace(testCase.Name) == "" || testCase.MaxTokens <= 0 ||
			testCase.PromptTokens <= 0 || testCase.GeneratedTokens <= 0 {
			return ExactPlan{}, fmt.Errorf("evaluation: exact case %d is invalid", index)
		}
	}
	identity, dataset, split, err := suiteIdentities(suite, suite.Cases)
	if err != nil {
		return ExactPlan{}, err
	}
	return ExactPlan{identity: identity, dataset: dataset, split: split, suite: suite}, nil
}

func (p ExactPlan) contents() ([]artifact.Content, error) {
	return datasetContents(p.dataset, p.split, p.suite.Cases, exactDatasetContract, exactSplitContract)
}

// evaluateExactCase is the one exact-case evaluator; the sharded campaign
// (EvaluateExactSharded) is its only driver — the unsharded loop it
// displaced is deleted, not kept as a second authority.
func evaluateExactCase(ctx context.Context, generator Generator, testCase ExactCase) (ExactResult, error) {
	result, err := Record(ctx, generator, testCase.Name, testCase.Prompt, testCase.MaxTokens)
	if err != nil {
		return ExactResult{}, err
	}
	if result.PromptTokens != testCase.PromptTokens ||
		result.GeneratedTokens != testCase.GeneratedTokens || result.Text != testCase.Text {
		return result, fmt.Errorf(
			"%w: case %q got tokens=%d/%d text=%q; want %d/%d %q",
			errExactMismatch, testCase.Name, result.PromptTokens, result.GeneratedTokens, result.Text,
			testCase.PromptTokens, testCase.GeneratedTokens, testCase.Text,
		)
	}
	return result, nil
}

// Record generates one case greedily and returns its complete text and token
// counts. Exact replay and model intake share this execution path.
func Record(
	ctx context.Context,
	generator Generator,
	name, prompt string,
	maxTokens int,
) (ExactResult, error) {
	greedy, err := sampling.New(sampling.Config{Temperature: 0})
	if err != nil {
		return ExactResult{}, err
	}
	return record(ctx, generator, name, prompt, inference.GenerateOptions{MaxNewTokens: maxTokens, Sampler: greedy, DeviceGreedy: true})
}

// record generates one case under options and returns its complete text and token counts.
func record(ctx context.Context, generator Generator, name, prompt string, options inference.GenerateOptions) (ExactResult, error) {
	var generated strings.Builder
	promptTokens := 0
	started := processmeasure.NewStopwatch()
	// What the caller reads of each token, a choice's first logits, it still reads.
	read := options.OnToken
	options.OnToken = func(event inference.TokenEvent) error {
		generated.WriteString(event.Piece)
		if read != nil {
			return read(event)
		}
		return nil
	}
	options.OnPromptEvaluated = func(result inference.PromptEvaluation) {
		promptTokens = result.Tokens
	}
	ids, _, err := generator.Generate(ctx, prompt, options)
	if err != nil {
		return ExactResult{}, fmt.Errorf("evaluation: generated case %q: %w", name, err)
	}
	wall, err := started.Elapsed()
	if err != nil {
		return ExactResult{}, err
	}
	// A generation cut inside a character holds bytes that are no text; kept as produced it is written
	// as the replacement character's escape and read back as the character, which encodes
	// differently, so a retained generation or report would be refused on its next read.
	result := ExactResult{
		Name: name, PromptTokens: promptTokens,
		GeneratedTokens: len(ids) - promptTokens, Text: strings.ToValidUTF8(generated.String(), string(utf8.RuneError)),
		WallNS:   wall,
		Producer: producingRun(generator),
	}
	return result, nil
}

// producingRun retains a workflow-backed answer's original producer.
func producingRun(generator Generator) artifact.ID {
	if producer, ok := generator.(interface{ ProducingRun() artifact.ID }); ok {
		return producer.ProducingRun()
	}
	return artifact.ID{}
}

// recordInstruction applies declared conversation framing once before recording
// generated instruction answers. Raw generators retain their original prompt.
func recordInstruction(ctx context.Context, generator Generator, name, prompt string, maxTokens int) (ExactResult, error) {
	prompt, err := shapeInstruction(generator, prompt)
	if err != nil {
		return ExactResult{}, err
	}
	return Record(ctx, generator, name, prompt, maxTokens)
}

// shapeInstruction frames a prompt as the runtime's chat template frames an instruction, where the runtime has one.
func shapeInstruction(generator Generator, prompt string) (string, error) {
	if chat, ok := generator.(chatChoiceRuntime); ok {
		return chat.ShapeChatPrompt(prompt)
	}
	return prompt, nil
}
