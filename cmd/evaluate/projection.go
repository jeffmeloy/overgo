package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	_ "image/png"
	"io"
	"os"
	"path/filepath"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/cuda/cublas"
	"overgo/internal/devicelibraries"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/media"
	"overgo/internal/modelcli"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/projector"
	"overgo/internal/recipe"
	"overgo/internal/sequencescore"
	"overgo/internal/tokenizer"
)

// projectionRuntime is a model and its multimodal projector as an evaluation
// runtime: a case whose prompt names a video of the media root is asked of the
// model with that video's frames projected into its prompt, and answers
// generatively; the projection recipe frames the conversation itself, so the
// prompt is not shaped again. What it answers as and how it reads a clip are
// read before the model opens (readAnswerer); the model opens on the first
// question put to it (answeringModel).
type projectionRuntime struct {
	projected *answeringModel
	*mediaFiles
	ffmpeg   string
	identity evaluation.MediaRuntime
	policy   modelrecipe.RuntimePolicy
}

// Answerer names the model that answers, by its model, recipe and projection: what the judge's answers are kept by,
// whether it answers as a generator's judge (judgedRuntime) or about fixed media as itself (evaluation.Answerer).
func (r projectionRuntime) Answerer() string {
	id, _ := artifact.JSONID(artifact.KindProfile, r.identity)
	return id.String()
}

// ShapeChatPrompt returns the prompt itself: the projector shapes it.
func (projectionRuntime) ShapeChatPrompt(prompt string) (string, error) { return prompt, nil }

// ScoreContinuations refuses: a projection suite scores generated answers.
func (projectionRuntime) ScoreContinuations(context.Context, string, []string) ([]sequencescore.Score, error) {
	return nil, errors.New("evaluate: a projection evaluation scores generated answers, not continuation likelihoods")
}

// ChoiceTokens names the one token each choice is generated as, by the model opened to answer.
func (r projectionRuntime) ChoiceTokens(choices []string) ([]tokenizer.TokenID, error) {
	opened, err := r.projected.answering()
	if err != nil {
		return nil, err
	}
	return opened.ChoiceTokens(choices)
}

// Generate asks the question of the video or image the prompt names, of the model opened to answer.
func (r projectionRuntime) Generate(ctx context.Context, prompt string, options inference.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	opened, err := r.projected.answering()
	if err != nil {
		return nil, "", err
	}
	return opened.Generate(ctx, prompt, options)
}

// answering is a vision-language model opened to answer: it names the token each choice is generated as, answers a
// question about the media a prompt names, and gives the card back when it closes.
type answering interface {
	ChoiceTokens(choices []string) ([]tokenizer.TokenID, error)
	Generate(ctx context.Context, prompt string, options inference.GenerateOptions) ([]tokenizer.TokenID, string, error)
	Close() error
}

// answeringModel is the model a projection runtime asks, opened by open on the first question put to it (lazy-judge):
// a judge's calibration, or a generator's judged session, whose every answer was kept before asks nothing and opens
// nothing, where a 27B judge's weights and projector had loaded each cycle a change reached cmd/evaluate, to be asked
// nothing.
type answeringModel struct {
	open   func() (answering, error)
	mu     sync.Mutex
	opened answering
}

// openedModel is an answeringModel already open, for a session that opens its model with its parts (a composite).
func openedModel(opened answering) *answeringModel {
	return &answeringModel{opened: opened}
}

// answering is the model opened, opening it now where nothing has asked it before.
func (m *answeringModel) answering() (answering, error) {
	if m == nil {
		return nil, errors.New("evaluate: the projection runtime names no model to answer")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.opened == nil {
		opened, err := m.open()
		if err != nil {
			return nil, err
		}
		m.opened = opened
	}
	return m.opened, nil
}

// Close gives back what was opened, nothing where nothing was asked.
func (m *answeringModel) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.opened == nil {
		return nil
	}
	err := m.opened.Close()
	m.opened = nil
	return err
}

// projectedModel is a vision-language model and its projector open on the card, answering about the media files its
// runtime bound.
type projectedModel struct {
	runner *inference.Runner
	vision projector.Session
	files  *mediaFiles
	ffmpeg string
}

// ChoiceTokens names the one token each choice is generated as, so the logits of an answer's first token give the
// probability of each; a choice of more than one token is refused.
func (m projectedModel) ChoiceTokens(choices []string) ([]tokenizer.TokenID, error) {
	tokens := make([]tokenizer.TokenID, len(choices))
	for index, choice := range choices {
		encoded, err := m.runner.TokenizeSamplingText(choice)
		if err != nil {
			return nil, err
		}
		if len(encoded) != 1 {
			return nil, fmt.Errorf("evaluate: choice %q is %d tokens, where its probability is read from one", choice, len(encoded))
		}
		tokens[index] = encoded[0]
	}
	return tokens, nil
}

// Generate asks the question of the video or image the prompt names.
func (m projectedModel) Generate(ctx context.Context, prompt string, options inference.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	kind, name, question, named := evaluation.ParseMediaPrompt(prompt)
	if !named {
		return nil, "", errors.New("evaluate: a projection case names the video or image its question asks about")
	}
	// A question's time is named by stage (judge-speed/gemma-split): its media read and decoded, the projector's
	// encode, the prompt read and the answer written.
	decoded := processmeasure.Stage(ctx, "media decode")
	raw, err := m.files.read(name)
	if err != nil {
		decoded()
		return nil, "", err
	}
	var built projector.MultimodalPrompt
	switch kind {
	case evaluation.MediaVideo:
		video := m.runner.RuntimePolicy().Interactive.Video
		if expected := m.files.files[name].input.Decode.Tool; expected.Valid() {
			path, err := media.ResolveFFmpeg(m.ffmpeg)
			if err != nil {
				return nil, "", err
			}
			actual, err := artifact.IdentifyFile(artifact.KindFile, path)
			if err != nil || actual != expected {
				return nil, "", errors.Join(err, errors.New("evaluate: video decoder changed after binding"))
			}
		}
		frames, decodeErr := media.DecodeEncodedVideo(ctx, raw, m.ffmpeg, video.FPS, video.MaxFrames)
		decoded()
		if decodeErr != nil {
			return nil, "", fmt.Errorf("evaluate: decode video %s: %w", name, decodeErr)
		}
		projected := processmeasure.Stage(ctx, "vision tower")
		built, err = m.vision.BuildVideoPrompt(ctx, m.runner, frames, "", question, video.FPS, false)
		projected()
	case evaluation.MediaImage:
		picture, _, decodeErr := image.Decode(bytes.NewReader(raw))
		decoded()
		if err := decodeErr; err != nil {
			return nil, "", fmt.Errorf("evaluate: decode image %s: %w", name, err)
		}
		projected := processmeasure.Stage(ctx, "vision tower")
		built, err = m.vision.BuildImagePrompt(ctx, m.runner, picture, "", question, false)
		projected()
	}
	if err != nil {
		return nil, "", fmt.Errorf("evaluate: project %s %s: %w", kind, name, err)
	}
	promptIDs, projected, err := inference.CompileProjectedInputs(built, m.runner.Spec().EmbeddingLength)
	if err != nil {
		return nil, "", err
	}
	options.PromptTokenIDs, options.ProjectedInputs = promptIDs, &projected
	read, answered := processmeasure.Stage(ctx, "prompt"), func() {}
	evaluated := options.OnPromptEvaluated
	options.OnPromptEvaluated = func(prompt inference.PromptEvaluation) {
		read()
		answered = processmeasure.Stage(ctx, "answer")
		if evaluated != nil {
			evaluated(prompt)
		}
	}
	ids, text, err := m.runner.Generate(ctx, question, options)
	answered()
	return ids, text, err
}

// Close gives back the projector, then the model.
func (m projectedModel) Close() error { return errors.Join(m.vision.Close(), m.runner.Close()) }

// answerer is what a vision-language model answers as, read from the store and its file's active recipes before any
// of its weights load: the identity of its inference program, its request policy, its active projection recipe, and
// the media runtime its answers are kept by (evaluation.Answerer), its model, inference recipe and projection.
type answerer struct {
	program    modelrecipe.ProgramIdentity
	policy     modelrecipe.RuntimePolicy
	projection modelrecipe.Activation
	media      evaluation.MediaRuntime
}

// readAnswerer reads what the vision-language model at path answers as, its active recipe resolved as its runner's
// open resolves it, through the store's identity memo and without hashing or loading its weights
// (modelcli.ResolveProgram), and refuses one with no active projection recipe.
func readAnswerer(ctx context.Context, store *overgodb.Store, path string) (answerer, error) {
	description, policy, err := modelcli.ResolveProgram(ctx, store, path)
	if err != nil {
		return answerer{}, err
	}
	projection, active, err := modelrecipe.ActiveRecord(ctx, store, description.Identity.Model, recipe.TaskProjection)
	if err != nil || !active {
		return answerer{}, errors.Join(err, fmt.Errorf("evaluate: %s has no active projection recipe", path))
	}
	return answerer{program: description.Identity, policy: policy, projection: projection,
		media: evaluation.MediaRuntime{Model: description.Identity.Model, Recipe: description.Identity.Recipe, Projection: projection.Definition.ID}}, nil
}

// lazyProjection is the runtime of the vision-language model at modelPath, answering as it answers (readAnswerer),
// over the media under mediaRoot, whose projector at projectorPath and weights open on device on the first question
// put to it, under ctx, the projector first, so the model's expert cache takes the device memory it leaves; a model
// whose program differs from the one read before it opened is refused.
func lazyProjection(ctx context.Context, store *overgodb.Store, repository, modelPath, projectorPath, mediaRoot string, device int, read answerer) projectionRuntime {
	files := &mediaFiles{root: mediaRoot}
	open := func() (answering, error) {
		reserve, bind := modelcli.ModelReserve(ctx)
		vision, err := projector.OpenActiveSession(ctx, store, read.media.Model, projectorPath, projector.OpenOptions{CUDA: true, DeviceOrdinal: device, MemoryReserve: reserve})
		if err != nil {
			return nil, err
		}
		runner, err := modelcli.OpenRunner(ctx, repository, modelPath, inference.OpenOptions{DeviceOrdinal: device})
		if err != nil {
			return nil, errors.Join(err, vision.Close())
		}
		bind(runner)
		opened := projectedModel{runner: runner, vision: vision, files: files}
		description, err := runner.RecipeRuntimeDescription(recipe.TaskInference)
		if err == nil && description.Identity != read.program {
			err = fmt.Errorf("evaluate: %s opened as another program than its answers were looked up under", modelPath)
		}
		if err != nil {
			return nil, errors.Join(err, opened.Close())
		}
		return opened, nil
	}
	return projectionRuntime{projected: &answeringModel{open: open}, mediaFiles: files, identity: read.media, policy: read.policy}
}

// defaultCaptionCases and defaultCaptionSeed are the clips a caption-matching
// suite asks about, and the seed that picks them, unless a run names others: the
// suite the scorecard's held-out quality reads.
const (
	defaultCaptionCases = 64
	defaultCaptionSeed  = 17
)

// captionFile is the caption file a VidGen clip directory holds beside its
// clips.
const captionFile = "VidGen_1M_video_caption.json"

// writeCaptionMatching builds the video caption-matching suite of a clip
// directory and writes it to out, the suite file a projection evaluation runs.
// With a frames directory it builds the suite of the clips' middle frames, for
// a model that reads one image and answers in a description, and cuts those
// frames to the directory.
func writeCaptionMatching(ctx context.Context, clips, captions, out, frames string, cases int, seed uint64) error {
	if captions == "" {
		captions = filepath.Join(clips, captionFile)
	}
	spec := evaluation.CaptionMatchingSpec{Clips: clips, Captions: captions, Cases: cases, Seed: seed}
	if frames != "" {
		suite, err := evaluation.BuildFrameDescriptionMatching(spec)
		if err != nil {
			return err
		}
		if err := writeFrames(ctx, suite, clips, frames, ""); err != nil {
			return err
		}
		return writeSuite(out, suite, len(suite.Cases), "frame description-matching")
	}
	suite, err := evaluation.BuildCaptionMatching(spec)
	if err != nil {
		return err
	}
	return writeSuite(out, suite, len(suite.Cases), "caption-matching")
}

// mediaPath resolves a case's media name inside the media root: a name that
// climbs out of the root names no media of it.
func mediaPath(root, name string) (string, error) {
	if root == "" || !filepath.IsLocal(name) {
		return "", fmt.Errorf("evaluate: media %q is outside the media root %q", name, root)
	}
	path := filepath.Join(root, name)
	if _, err := os.Stat(path); err != nil {
		return "", err
	}
	return path, nil
}

// projectionSession evaluates a model under its active projection recipe: the
// records it publishes bind that recipe, so the scorecard reads them as the
// projection recipe's held-out quality.
type projectionSession struct {
	nativeSession
	// projected is the vision-language model and its projector, open once a question was put to it.
	projected *answeringModel
	// source is a composite's image encoder on the card, which the session releases; a projector's session holds none.
	source io.Closer
}

// openProjectionInto opens the vision-language model at request.Path with the models and recipes store holds, its
// answers kept and its runs published in answers. The evaluator keeps both in one store, so a judge's calibration
// (-build-judge-calibration) lands on the judge's own row; a test that opens the judge over media of its own keeps its
// answers apart, so its readings join no quality cell of the store. The model answers as itself, its answers kept by
// what it is and the code that answers (keepJudgedAnswers), so a model, code and media unchanged are asked nothing
// again, and its weights and projector open on the first question asked (lazyProjection).
func openProjectionInto(ctx context.Context, store, answers *overgodb.Store, value manifest, request modelRequest) (*projectionSession, error) {
	read, err := readAnswerer(ctx, store, request.Path)
	if err != nil {
		return nil, err
	}
	runtime := lazyProjection(ctx, store, value.Repository, request.Path, request.Projector, request.MediaRoot, value.Device, read)
	return judgeSession(store, answers, value, read, runtime, cublas.CardLibraries)
}

// judgeSession binds the campaign of the judge that runtime opens on the card value.Device at the first question put to
// it (lazyProjection), answering as read says, under the environment of that card: named before the judge opens, as
// its answers are looked up under it before anything is asked, so it names the libraries a reading of the card gives
// (libraries; cublas.CardLibraries), the ones the judge's load runs on. It had named what the process had loaded,
// nothing, so a judge's answers and runs were kept under an environment no driver or cuBLAS upgrade changed
// (libraries-everywhere/named-after-load).
func judgeSession(store, answers *overgodb.Store, value manifest, read answerer, runtime projectionRuntime,
	libraries func(ordinal int) (devicelibraries.Libraries, error),
) (*projectionSession, error) {
	identity := read.program
	identity.Recipe, identity.RecipeVersion = read.projection.Definition.ID, read.projection.Definition.Version
	environment, err := cudaEnvironment(value.Device)
	if err != nil {
		return nil, err
	}
	card, err := libraries(value.Device)
	if err != nil {
		return nil, fmt.Errorf("evaluate: the libraries of the card the judge opens on: %w", err)
	}
	if environment, err = environment.On(card); err != nil {
		return nil, err
	}
	campaign, err := evaluation.NewIsolatedCampaign(answers, runtime, identity, environment, value.CodeCommit)
	if err != nil {
		return nil, err
	}
	keepJudgedAnswers(campaign)
	return &projectionSession{
		nativeSession: nativeSession{store: store, campaign: campaign, model: identity.Model, commit: value.CodeCommit},
		projected:     runtime.projected,
	}, nil
}

// Close releases the projector and the model where a question opened them, then the store.
func (s *projectionSession) Close() error {
	if s == nil {
		return nil
	}
	closing := errors.Join(s.projected.Close(), s.nativeSession.Close())
	if s.source != nil {
		closing = errors.Join(closing, s.source.Close())
	}
	return closing
}
