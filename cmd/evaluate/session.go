package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/remoteprovider"
	"overgo/internal/runrecord"
	"overgo/internal/sequencescore"
	"overgo/internal/tokenizer"
)

type evaluationSession interface {
	Evaluate(context.Context, string) error
	Close() error
}

type sessionOpener func(context.Context, manifest, modelRequest) (evaluationSession, error)

func executeModel(ctx context.Context, value manifest, request modelRequest, open sessionOpener) error {
	if ctx == nil || open == nil || len(request.Suites) == 0 && request.Family == "" {
		return errors.New("evaluate: incomplete model worker")
	}
	return runSession(ctx, value, request, open)
}

// runSession also serves -all, where a request without suites or a family
// asks for all derived suites. Manifest requests are checked by executeModel.
func runSession(ctx context.Context, value manifest, request modelRequest, open sessionOpener) (err error) {
	if err := ctx.Err(); err != nil {
		return err
	}
	session, err := open(ctx, value, request)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, session.Close()) }()
	for _, suite := range request.Suites {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := session.Evaluate(ctx, suite); err != nil {
			return err
		}
	}
	if len(request.Suites) > 0 && request.Family == "" {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	derived, ok := session.(derivedEvaluator)
	if !ok {
		return errors.New("evaluate: this model's session campaigns no derived suites")
	}
	return derived.EvaluateDerived(ctx, request.Family)
}

type campaignSession struct {
	store    *overgodb.Store
	campaign *evaluation.Campaign
	model    artifact.ID
}

type nativeSession struct {
	campaignSession
	runner *inference.Runner
}

func openEvaluationSession(ctx context.Context, value manifest, request modelRequest) (evaluationSession, error) {
	if request.Recipe != nil && (request.Recipe.Kind() != artifact.KindRecipe || request.Task != string(recipe.TaskSpeech)) {
		return nil, errors.New("evaluate: explicit recipe requires the speech task and a recipe identity")
	}
	store, err := overgodb.OpenContext(ctx, value.Repository)
	if err != nil {
		return nil, err
	}
	session, err := openModelSession(ctx, store, value, request)
	if err != nil {
		return nil, errors.Join(err, store.Close())
	}
	return session, nil
}

func openModelSession(ctx context.Context, store *overgodb.Store, value manifest, request modelRequest) (evaluationSession, error) {
	if remoteprovider.IsRemoteLocation(request.Path) {
		return openHostedSession(ctx, store, value, request.Path)
	}
	if session, thoughtBank, err := openThoughtBankSession(ctx, store, value, request.Path); err != nil || thoughtBank {
		return session, err
	}
	switch {
	case request.Task != "":
		open, known := capabilitySessions()[request.Task]
		if !known {
			return nil, fmt.Errorf("evaluate: task %q has no capability session", request.Task)
		}
		return open(ctx, store, value, request)
	case request.Encoder != "":
		return openCompositionSession(ctx, store, value, request)
	case request.Projector != "":
		return openProjectionInto(ctx, store, store, value, request)
	}
	runner, err := modelcli.OpenRunner(ctx, value.Repository, request.Path, inference.OpenOptions{DeviceOrdinal: value.Device})
	if err != nil {
		return nil, err
	}
	description, err := runner.RecipeRuntimeDescription(recipe.TaskInference)
	if err != nil {
		return nil, errors.Join(err, runner.Close())
	}
	identity := description.Identity
	environment, err := processReading().onCard(value.Device)
	if err != nil {
		return nil, errors.Join(err, runner.Close())
	}
	campaign, err := nativeCampaign(store, identity, value, environment, func(chatShaped bool) evaluation.Runtime {
		if chatShaped {
			return chatShapedRuntime{runner}
		}
		return runner
	})
	if err != nil {
		return nil, errors.Join(err, runner.Close())
	}
	return &nativeSession{campaignSession: campaignSession{store, campaign, identity.Model}, runner: runner}, nil
}

// nativeCampaign is the campaign a local model's session answers under: environment, the prompting the manifest
// names and the runtime that prompting takes, and the runner's code as what answers every case, whose answers are
// kept under its identity where this build counted one. A session names its environment once its runner has loaded,
// with the libraries of its card (deviceReading.onCard). A preflight builds it before the weights load, with a runtime
// that answers nothing (unloadedRuntime), over a store it only reads, and derives the session's suites under its
// prompting: it asks, keeps and looks up no answer, so it reads no card to name its environment's libraries.
func nativeCampaign(store *overgodb.Store, identity modelrecipe.ProgramIdentity, value manifest, environment runrecord.Environment, runtime func(chatShaped bool) evaluation.Runtime) (*evaluation.Campaign, error) {
	prompting, err := evaluation.PromptingNamed(cmp.Or(value.Protocol, evaluation.PromptingRawCompletion.Label()))
	if err != nil {
		return nil, err
	}
	campaign, err := evaluation.NewIsolatedCampaign(store, runtime(prompting != evaluation.PromptingRawCompletion), identity, environment, value.CodeCommit)
	if err != nil {
		return nil, err
	}
	campaign.WithPrompting(prompting)
	return evaluation.AnsweredBy[inference.Runner](campaign), nil
}

// chatShapedRuntime scores multiple-choice prompts through the model's
// own declared conversation framing: an instruct-tuned model measures
// the format it was trained to answer in, and a model without any chat
// declaration scores the raw prompt unchanged. Pure-sequence scoring —
// the empty prompt — stays raw, because shaping would corrupt
// full-sequence likelihoods.
type chatShapedRuntime struct {
	*inference.Runner
}

// ShapeChatPrompt renders the prompt as the user turn the evaluation asks
// every chat-template question in, thinking off: the protocol asks for the
// answer letter, not a reasoning trace.
func (r chatShapedRuntime) ShapeChatPrompt(prompt string) (string, error) {
	return modelapi.FormatUserTurn(r.Runner, prompt, false)
}

// ShapeChatTurn renders the prompt as one user turn with the model turn
// opened and thinking as the reasoning protocol asks.
func (r chatShapedRuntime) ShapeChatTurn(prompt string, thinking bool) (string, error) {
	return modelapi.FormatUserTurn(r.Runner, prompt, thinking)
}

// AfterThought is what a generation said after its thought closed, by the
// reasoning markers the model's template declares.
//   - closed = false <=> no marker closed a thought in the text, a thought it ended inside among them
//     (modelapi.ErrReasoningUnterminated)
//   - err <=> the text does not parse by the template's markers otherwise
func (r chatShapedRuntime) AfterThought(text string) (string, bool, error) {
	message, err := r.Runner.ParseChatOutput(text, nil)
	if errors.Is(err, modelapi.ErrReasoningUnterminated) {
		return "", false, nil
	}
	if err != nil {
		return "", false, err
	}
	return message.Content, message.ReasoningClosed, nil
}

// Generate parses the template's special tokens out of the shaped
// prompt, as serving does: a turn marker split into its characters is
// text the model never saw in training.
func (r chatShapedRuntime) Generate(
	ctx context.Context, prompt string, options modelapi.GenerateOptions,
) ([]tokenizer.TokenID, string, error) {
	options.ParseSpecial = true
	return r.Runner.Generate(ctx, prompt, options)
}

// ScoreContinuations shapes a non-empty prompt through the declared
// chat template before scoring; see the type comment for the contract.
// A shaped prompt ends at the assistant turn opener, so candidates
// score as that turn's opening tokens: the raw-completion leading space
// belongs to the base-style "Answer:" continuation and mis-tokenizes
// after the opener's newline, measured as below-random letter scores.
func (r chatShapedRuntime) ScoreContinuations(
	ctx context.Context,
	prompt string,
	candidates []string,
) ([]sequencescore.Score, error) {
	if prompt != "" {
		shaped, err := modelapi.FormatUserTurn(r.Runner, prompt, false)
		if err != nil {
			return nil, err
		}
		opening := make([]string, len(candidates))
		for index, candidate := range candidates {
			opening[index] = cmp.Or(strings.TrimPrefix(candidate, " "), candidate)
		}
		return r.Runner.ScoreContinuationsParsed(ctx, shaped, opening, true)
	}
	return r.Runner.ScoreContinuations(ctx, prompt, candidates)
}

// Evaluate compiles the suite file under the campaign's
// authorities and campaigns it; every session evaluates named suites
// this way. It prints the evaluation record it committed for the suite,
// which a readings campaign reads (evaluatedRecord).
func (s *campaignSession) Evaluate(ctx context.Context, path string) error {
	data, err := os.ReadFile(dataroot.ReadPath(path))
	if err != nil {
		return err
	}
	compiled, err := s.campaign.CompileSuite(ctx, data)
	if err != nil {
		return fmt.Errorf("evaluate: compile suite %q: %w", path, err)
	}
	result, err := s.campaign.Evaluate(evaluation.WithProgress(ctx, printProgress), compiled)
	if err != nil {
		return err
	}
	fmt.Printf("%s%s%s%s\n", evaluatedLine, result.Evaluation, evaluatedOf, path)
	return nil
}

// Report each completed case; geometric sampling hides progress on long suites.
func printProgress(value evaluation.Progress) {
	if value.Sample != "" {
		fmt.Printf("  sample %s: %s\n", value.Suite, value.Sample)
		return
	}
	perCase := value.Elapsed / time.Duration(value.Done)
	remaining := perCase * time.Duration(value.Total-value.Done)
	score := "-"
	if value.Scored {
		// The printed precision resolves one case of the suite: as many
		// decimals as the case count has digits.
		score = fmt.Sprintf("%.*f", len(strconv.Itoa(value.Total)), value.Score)
	}
	fmt.Printf("  progress %s: %d/%d score=%s elapsed=%s per-case=%s remaining=%s\n",
		value.Suite, value.Done, value.Total, score,
		value.Elapsed.Round(time.Second), perCase.Round(time.Millisecond), remaining.Round(time.Second))
}

func (s *nativeSession) Close() error {
	if s == nil {
		return nil
	}
	var runnerErr error
	if s.runner != nil {
		runnerErr = s.runner.Close()
		s.runner = nil
	}
	storeErr := s.store.Close()
	s.store = nil
	return errors.Join(runnerErr, storeErr)
}
