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
	"overgo/internal/evaluation"
	"overgo/internal/inference"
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
	session, err := open(ctx, value, request)
	if err != nil {
		return err
	}
	for _, suite := range request.Suites {
		if err := session.Evaluate(ctx, suite); err != nil {
			return errors.Join(err, session.Close())
		}
	}
	if request.Family != "" {
		derived, ok := session.(derivedEvaluator)
		if !ok {
			return errors.Join(errors.New("evaluate: this model's session campaigns no derived suites"), session.Close())
		}
		if err := derived.EvaluateDerived(ctx, request.Family); err != nil {
			return errors.Join(err, session.Close())
		}
	}
	return session.Close()
}

type nativeSession struct {
	store    *overgodb.Store
	runner   *inference.Runner
	campaign *evaluation.Campaign
	model    artifact.ID
	commit   string
}

func openEvaluationSession(ctx context.Context, value manifest, request modelRequest) (evaluationSession, error) {
	if request.Recipe != nil && (request.Recipe.Kind() != artifact.KindRecipe || request.Task != string(recipe.TaskSpeech)) {
		return nil, errors.New("evaluate: explicit recipe requires the speech task and a recipe identity")
	}
	store, err := overgodb.OpenContext(ctx, value.Repository)
	if err != nil {
		return nil, err
	}
	fail := func(cause error) (evaluationSession, error) {
		return nil, errors.Join(cause, store.Close())
	}
	if remoteprovider.IsRemoteLocation(request.Path) {
		session, err := openHostedSession(ctx, store, value, request.Path)
		if err != nil {
			return fail(err)
		}
		return session, nil
	}
	session, thoughtBank, err := openThoughtBankSession(ctx, store, value, request.Path)
	if err != nil {
		return fail(err)
	}
	if thoughtBank {
		return session, nil
	}
	if request.Task != "" {
		open, known := capabilitySessions()[request.Task]
		if !known {
			return fail(fmt.Errorf("evaluate: task %q has no capability session", request.Task))
		}
		session, err := open(ctx, store, value, request)
		if err != nil {
			return fail(err)
		}
		return session, nil
	}
	if request.Encoder != "" {
		session, err := openCompositionSession(ctx, store, value, request)
		if err != nil {
			return fail(err)
		}
		return session, nil
	}
	if request.Projector != "" {
		session, err := openProjectionInto(ctx, store, store, value, request)
		if err != nil {
			return fail(err)
		}
		return session, nil
	}
	runner, err := modelcli.OpenRunner(ctx, value.Repository, request.Path, inference.OpenOptions{DeviceOrdinal: value.Device})
	if err != nil {
		return fail(err)
	}
	description, err := runner.RecipeRuntimeDescription(recipe.TaskInference)
	if err != nil {
		_ = runner.Close()
		return fail(err)
	}
	identity := description.Identity
	environment, err := processReading().onCard(value.Device)
	if err != nil {
		_ = runner.Close()
		return fail(err)
	}
	campaign, err := nativeCampaign(store, identity, value, environment, func(chatShaped bool) evaluation.Runtime {
		if chatShaped {
			return chatShapedRuntime{runner}
		}
		return runner
	})
	if err != nil {
		_ = runner.Close()
		return fail(err)
	}
	return &nativeSession{store: store, runner: runner, campaign: campaign, model: identity.Model, commit: value.CodeCommit}, nil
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

// chatFormatter renders a conversation through a model's chat template: a
// loaded model's runner, or a reader of the template its file carries.
type chatFormatter interface {
	FormatChatWithOptions(messages []inference.ChatMessage, options inference.ChatFormatOptions) (string, error)
}

// userTurn renders the prompt as one user turn with the model turn
// opened, thinking switched on or off where the template offers the switch.
//   - off for the chat-template protocol because it asks for the answer letter, not a reasoning trace
func userTurn(formatter chatFormatter, prompt string, thinking bool) (string, error) {
	return formatter.FormatChatWithOptions(
		[]inference.ChatMessage{{Role: inference.ChatRoleUser, Content: prompt}},
		inference.ChatFormatOptions{AddGenerationPrompt: true, EnableThinking: thinking},
	)
}

// ShapeChatPrompt renders the prompt as the user turn the evaluation asks
// every chat-template question in.
func (r chatShapedRuntime) ShapeChatPrompt(prompt string) (string, error) {
	return userTurn(r.Runner, prompt, false)
}

// ShapeChatTurn renders the prompt as one user turn with the model turn
// opened and thinking as the reasoning protocol asks.
func (r chatShapedRuntime) ShapeChatTurn(prompt string, thinking bool) (string, error) {
	return userTurn(r.Runner, prompt, thinking)
}

// AfterThought is what a generation said after its thought closed, by the
// reasoning markers the model's template declares.
//   - closed = false <=> no marker closed a thought in the text, or the markers do not parse.
func (r chatShapedRuntime) AfterThought(text string) (string, bool) {
	message, err := r.Runner.ParseChatOutput(text, nil)
	if err != nil {
		return "", false
	}
	return message.Content, message.ReasoningClosed
}

// Generate parses the template's special tokens out of the shaped
// prompt, as serving does: a turn marker split into its characters is
// text the model never saw in training.
func (r chatShapedRuntime) Generate(
	ctx context.Context, prompt string, options inference.GenerateOptions,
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
		shaped, err := r.Runner.FormatChatWithOptions(
			[]inference.ChatMessage{{Role: inference.ChatRoleUser, Content: prompt}},
			inference.ChatFormatOptions{AddGenerationPrompt: true},
		)
		if err == nil {
			opening := make([]string, len(candidates))
			for index, candidate := range candidates {
				opening[index] = cmp.Or(strings.TrimPrefix(candidate, " "), candidate)
			}
			return r.Runner.ScoreContinuationsParsed(ctx, shaped, opening, true)
		}
	}
	return r.Runner.ScoreContinuations(ctx, prompt, candidates)
}

func (s *nativeSession) Evaluate(ctx context.Context, path string) error {
	return evaluateSuiteFile(ctx, s.campaign, path)
}

// evaluateSuiteFile compiles the suite file under the campaign's
// authorities and campaigns it; every session evaluates named suites
// this way. It prints the evaluation record it committed for the suite,
// which a readings campaign reads (evaluatedRecord).
func evaluateSuiteFile(ctx context.Context, campaign *evaluation.Campaign, path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	compiled, err := campaign.CompileSuite(ctx, data)
	if err != nil {
		return fmt.Errorf("evaluate: compile suite %q: %w", path, err)
	}
	result, err := campaign.Evaluate(evaluation.WithProgress(ctx, printProgress), compiled)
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
