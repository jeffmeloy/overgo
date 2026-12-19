package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"syscall"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/device"
	"overgo/internal/dataroot"
	"overgo/internal/devicelibraries"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/mediacapability"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/seq2seq"
	"overgo/internal/sequencescore"
	"overgo/internal/seriesforecast"
	"overgo/internal/tabularicl"
	"overgo/internal/textgeneration"
	"overgo/internal/thoughtbank"
	"overgo/internal/tokenizer"
)

// thoughtBankRuntime is the Fractale generator as an evaluation runtime: its
// greedy generation answers a generation suite, and its sequence likelihood
// answers a sequence-scoring suite.
type thoughtBankRuntime struct {
	generator *thoughtbank.Generator
}

// Generate decodes up to the options' bound of new tokens greedily.
func (r thoughtBankRuntime) Generate(_ context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	generation, err := r.generator.Generate(textgeneration.Request{Text: prompt, MaxTokens: options.MaxNewTokens})
	if err != nil {
		return nil, "", err
	}
	tokens := make([]tokenizer.TokenID, len(generation.Tokens))
	for index, token := range generation.Tokens {
		tokens[index] = tokenizer.TokenID(token)
	}
	return tokens, generation.Text, nil
}

// ScoreContinuations scores each candidate as one sequence from the empty bank.
func (r thoughtBankRuntime) ScoreContinuations(ctx context.Context, prompt string, candidates []string) ([]sequencescore.Score, error) {
	return r.generator.ScoreContinuations(ctx, prompt, candidates)
}

// ScoreCarried scores a document's deferred turn with the notes its chunks
// wrote and with a fresh bank.
func (r thoughtBankRuntime) ScoreCarried(ctx context.Context, text string, chunks, opening int) (carried, reset sequencescore.Score, err error) {
	return r.generator.ScoreCarried(ctx, text, chunks, opening)
}

// seq2seqRuntime is an encoder-decoder generator as an evaluation runtime: it
// answers a request with the text its decoder selects, and reports no
// likelihoods, so its suites score what it writes.
type seq2seqRuntime struct {
	generator *seq2seq.Generator
}

// Generate decodes up to the options' bound of new tokens.
func (r seq2seqRuntime) Generate(_ context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	text, err := r.generator.Generate(textgeneration.Request{Text: prompt, MaxTokens: options.MaxNewTokens})
	return nil, text, err
}

// ScoreContinuations refuses: the suites of an encoder-decoder model score
// the text it generates.
func (seq2seqRuntime) ScoreContinuations(context.Context, string, []string) ([]sequencescore.Score, error) {
	return nil, errors.New("evaluate: an encoder-decoder evaluation scores generated text, not continuation likelihoods")
}

// forecastRuntime is a forecasting model as an evaluation runtime: it
// forecasts the steps after a series, as its point channel, and generates and
// scores no text.
type forecastRuntime struct {
	model *seriesforecast.Model
}

// Forecast is the point forecast of the steps after series, as many as asked
// of the model's horizon.
func (r forecastRuntime) Forecast(series []float32, steps int) ([]float32, error) {
	if steps <= 0 || steps > r.model.Dims.Horizon {
		return nil, fmt.Errorf("evaluate: %d steps asked of a model that forecasts %d", steps, r.model.Dims.Horizon)
	}
	forecast, err := r.model.Forecast(series)
	if err != nil {
		return nil, err
	}
	points := make([]float32, steps)
	for step := range points {
		points[step] = forecast[step*r.model.Dims.Quantiles]
	}
	return points, nil
}

// Generate refuses: a forecasting model writes no text.
func (forecastRuntime) Generate(context.Context, string, modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	return nil, "", errors.New("evaluate: a forecasting model generates no text")
}

// ScoreContinuations refuses: a forecasting model scores no text.
func (forecastRuntime) ScoreContinuations(context.Context, string, []string) ([]sequencescore.Score, error) {
	return nil, errors.New("evaluate: a forecasting model scores no continuation")
}

// tabularRuntime is a tabular model's classification head as an evaluation runtime: it classes rows after labelled ones,
// and generates and scores no text.
type tabularRuntime struct {
	forecastRuntime
	model *tabularicl.Model
}

// PredictClasses is the most likely class of each row after the labelled ones, the one the head scores highest, as the
// tabular objective judges it (cmd/train predictQueryRows). The head reads a label for every row and is given zero for
// those asked about.
func (r tabularRuntime) PredictClasses(rows [][]float32, labels, categorical []int) ([]int, error) {
	if len(rows) <= len(labels) || len(labels) == 0 {
		return nil, errors.New("evaluate: a table names its labelled rows and at least one to class")
	}
	request := tabularicl.Request{Task: tabularicl.TaskClassification, X: slices.Concat(rows...), Y: make([]float32, len(rows)),
		Rows: len(rows), Cols: len(rows[0]), TrainRows: len(labels), CatCols: categorical}
	for index, label := range labels {
		request.Y[index] = float32(label)
	}
	outputs, width, err := r.model.Predict(request)
	if err != nil {
		return nil, err
	}
	classes := make([]int, 0, len(rows)-len(labels))
	for row := len(labels); row < len(rows); row++ {
		scores := outputs[row*width : (row+1)*width]
		if !checked.AllFinite32(scores) {
			return nil, fmt.Errorf("evaluate: the table model scored row %d with no finite value", row)
		}
		classes = append(classes, slices.Index(scores, slices.Max(scores)))
	}
	return classes, nil
}

// openTabularSession opens the tabular model at the request's path under its active tabular recipe, its classification
// head loaded.
func openTabularSession(ctx context.Context, store *overgodb.Store, value manifest, request modelRequest) (evaluationSession, error) {
	return openPathCapability(ctx, store, value, request, recipe.TaskTabular, func(path string) (evaluation.Runtime, error) {
		model, err := tabularicl.LoadTask(path, tabularicl.TaskClassification)
		return tabularRuntime{model: model}, err
	})
}

// capabilitySession evaluates a capability model under its active recipe:
// the records it publishes bind that recipe, so the scorecard reads them as
// the recipe's held-out quality.
type capabilitySession struct {
	store    *overgodb.Store
	release  func(context.Context) error
	campaign *evaluation.Campaign
}

// openCapabilitySession binds a campaign over the runtime load opens to the
// model's active recipe for task, over the definition that binds that recipe
// to the model's manifest.
func openCapabilitySession(
	ctx context.Context, store *overgodb.Store, value manifest, source mediacapability.Source, task recipe.Task,
	requested *artifact.ID, reading deviceReading,
	load func(recipe.Definition) (evaluation.Runtime, func(context.Context) error, error),
) (evaluationSession, error) {
	modelID := source.Inventory.Manifest.ID
	var definition recipe.Definition
	var err error
	if requested == nil {
		activation, _, resolveErr := modelrecipe.ResolveActiveCapability(ctx, store, modelID, task)
		definition, err = activation.Definition, resolveErr
	} else {
		eligibility, resolveErr := modelrecipe.RecipeEligibility(ctx, store, *requested)
		if resolveErr != nil || !eligibility.Published || eligibility.Refusal != "" {
			return nil, errors.Join(errors.New("evaluate: explicit recipe must be published and unrefused"), resolveErr)
		}
		definition, err = recipe.RequireDefinition(ctx, store, *requested)
	}
	if err != nil || definition.Model != modelID || definition.Task != task {
		return nil, errors.Join(errors.New("evaluate: recipe does not match requested model and task"), err)
	}
	environment, err := capabilityEnvironment(task, definition, value.Device)
	if err != nil {
		return nil, err
	}
	// A capability model has no language-model spec to define it: its
	// definition binds the recipe it executes to its model and tensors.
	modelDefinition, err := modelrecipe.PublishTaskModelDefinition(ctx, store, definition.ID)
	if err != nil {
		return nil, err
	}
	runtime, release, err := load(definition)
	if err != nil {
		return nil, err
	}
	// The environment was named before the load, so a card the work cannot run on is refused before anything loads;
	// once the load has run, it names the libraries the work runs on, read from the card where the load left them
	// unnamed, as a runtime that opens its card at its first question leaves them (deviceReading.named).
	if environment, err = reading.named(environment, value.Device); err != nil {
		return nil, errors.Join(err, release(ctx))
	}
	campaign, err := evaluation.NewIsolatedCampaign(store, runtime, modelrecipe.ProgramIdentity{
		Model: modelID, Definition: modelDefinition, Recipe: definition.ID, RecipeVersion: definition.Version,
		Placement: recipe.PlacementHost, Runtime: modelrecipe.RuntimeInference,
	}, environment, value.CodeCommit)
	if err != nil {
		return nil, errors.Join(err, release(ctx))
	}
	campaign.WithPrompting(evaluation.PromptingRawCompletion)
	return &capabilitySession{store: store, release: release, campaign: campaign}, nil
}

// capabilityEnvironment names where a capability session of task does its
// work, so its records are compared only with work done in the same place. An
// image or video generator is answered for by a judge loaded on the card the
// manifest names. Any other recipe placed wholly on the host runs there; one
// with a node off the host is loaded on the default card and no other, so
// another ordinal is refused rather than recorded over the default card's work.
func capabilityEnvironment(task recipe.Task, definition recipe.Definition, ordinal int) (runrecord.Environment, error) {
	if task != recipe.TaskImageGen && task != recipe.TaskVideoGen {
		if place, backend := runrecord.RecipeDevice(definition); place == "host" {
			return runrecord.CurrentEnvironment(place, backend)
		}
		if ordinal != device.DefaultOrdinal() {
			return runrecord.Environment{}, fmt.Errorf("evaluate: a %s model is loaded on CUDA device %d only, and the manifest names device %d", task, device.DefaultOrdinal(), ordinal)
		}
	}
	return cudaEnvironment(ordinal)
}

// cudaBackend is the backend an environment of work on a CUDA card names.
const cudaBackend = "cuda"

// cudaEnvironment is the environment of work done on the CUDA device ordinal, naming the libraries the process has
// loaded so far: a campaign binds it once it names the card's (deviceReading.onCard).
func cudaEnvironment(ordinal int) (runrecord.Environment, error) {
	return runrecord.CurrentEnvironment(fmt.Sprintf("cuda:%d", ordinal), cudaBackend)
}

// deviceReading is what a session names the libraries its work runs on from: what the process's device work has
// loaded (devicelibraries.Loaded), and a reading of a card that loads nothing on it (cublas.CardLibraries). A session
// opens with the process's (processReading); a test hands it fixtures, so naming one touches no card.
type deviceReading struct {
	loaded func() devicelibraries.Libraries
	card   func(ordinal int) (devicelibraries.Libraries, error)
}

// processReading is this process's reading of the libraries its work runs on.
func processReading() deviceReading {
	return deviceReading{loaded: devicelibraries.Loaded, card: cublas.CardLibraries}
}

// named is environment, a campaign's, once it names the libraries the campaign's work runs on, as a campaign binds it
// (evaluation.NewIsolatedCampaign): what the process has loaded by then (runrecord.Environment.Ran), and for work on the
// CUDA card ordinal where that names no card or no cuBLASLt build (devicelibraries.Libraries.Partial), what a reading of
// the card names besides. A judge or a vqa model opens its card at its first question, after its campaign binds, and
// an autoencoder had loaded cuDNN and cuBLAS at its first clip, where it now loads them as it opens
// (mediacapability.OpenAutoencoder); their campaigns had named no libraries, or the card with no cuBLASLt or cuDNN, so
// their answers were kept under an environment no driver, cuBLAS or cuDNN upgrade changed, and looked up there after
// one (evaluators-name-libraries). Every CUDA campaign evaluate binds is named here.
func (reading deviceReading) named(environment runrecord.Environment, ordinal int) (runrecord.Environment, error) {
	environment, err := environment.On(reading.loaded())
	if err != nil || environment.Backend != cudaBackend || !environment.Libraries.Partial() {
		return environment, err
	}
	card, err := reading.card(ordinal)
	if err != nil {
		return environment, fmt.Errorf("evaluate: the libraries of CUDA device %d: %w", ordinal, err)
	}
	return environment.On(card)
}

// onCard is the environment of work on the CUDA device ordinal, naming the libraries that work runs on (named).
func (reading deviceReading) onCard(ordinal int) (runrecord.Environment, error) {
	environment, err := cudaEnvironment(ordinal)
	if err != nil {
		return environment, err
	}
	return reading.named(environment, ordinal)
}

// capabilitySessions opens a model a manifest names by its task, under the
// model's active recipe for that task.
var capabilitySessions = sync.OnceValue(func() map[string]func(context.Context, *overgodb.Store, manifest, modelRequest) (evaluationSession, error) {
	return map[string]func(context.Context, *overgodb.Store, manifest, modelRequest) (evaluationSession, error){
		string(recipe.TaskSeq2Seq):        openSeq2SeqSession,
		string(recipe.TaskForecast):       openForecastSession,
		string(recipe.TaskTabular):        openTabularSession,
		string(recipe.TaskVQA):            openVQASession,
		string(recipe.TaskSpeech):         openSpeechSession,
		string(recipe.TaskImageGen):       judgedSession(recipe.TaskImageGen),
		string(recipe.TaskVideoGen):       judgedSession(recipe.TaskVideoGen),
		string(recipe.TaskImageEmbedding): openEmbeddingSession,
		string(recipe.TaskReconstruction): openReconstructionSession,
	}
})

// openThoughtBankSession opens the model at path when it is a Fractale
// generation model, a directory holding its files (thoughtBankFiles), and
// reports false, opening nothing, when it is not one; a Fractale model it
// cannot open is an error.
func openThoughtBankSession(ctx context.Context, store *overgodb.Store, value manifest, path string) (evaluationSession, bool, error) {
	for _, name := range thoughtBankFiles {
		// The asking is a read of the data root, whether or not the file is there: a folder found to be no Fractale
		// model is held by the file it lacks (SQA-928).
		if _, err := os.Stat(dataroot.ReadPath(filepath.Join(path, name))); errors.Is(err, fs.ErrNotExist) || errors.Is(err, syscall.ENOTDIR) {
			return nil, false, nil
		} else if err != nil {
			return nil, false, err
		}
	}
	source, err := discovery.Identified(ctx, store, path, mediacapability.Catalog()[recipe.TaskGeneration].Resolve)
	if err != nil {
		return nil, false, fmt.Errorf("evaluate: the Fractale generation model at %s: %w", path, err)
	}
	session, err := openCapabilitySession(ctx, store, value, source, recipe.TaskGeneration, nil, processReading(), func(recipe.Definition) (evaluation.Runtime, func(context.Context) error, error) {
		generator, err := thoughtbank.LoadGenerator(path)
		return thoughtBankRuntime{generator}, generator.Close, err
	})
	return session, true, err
}

// thoughtBankFiles are the files a Fractale generation model's directory holds, as its inventory reads them.
var thoughtBankFiles = []string{"model.pt", "tokenizer.json", "generation_config.json"}

// openSeq2SeqSession opens the encoder-decoder model at path under its active
// seq2seq recipe.
func openSeq2SeqSession(ctx context.Context, store *overgodb.Store, value manifest, request modelRequest) (evaluationSession, error) {
	return openPathCapability(ctx, store, value, request, recipe.TaskSeq2Seq, func(path string) (evaluation.Runtime, error) {
		generator, err := seq2seq.LoadGenerator(path)
		return seq2seqRuntime{generator}, err
	})
}

// openForecastSession opens the forecasting model at path under its active
// forecast recipe.
func openForecastSession(ctx context.Context, store *overgodb.Store, value manifest, request modelRequest) (evaluationSession, error) {
	return openPathCapability(ctx, store, value, request, recipe.TaskForecast, func(path string) (evaluation.Runtime, error) {
		model, err := seriesforecast.Load(path)
		return forecastRuntime{model}, err
	})
}

// openPathCapability opens the model at the request's path, identified as a model of task, under its active recipe for
// task, over the runtime load loads from the path, which holds nothing to release.
func openPathCapability(ctx context.Context, store *overgodb.Store, value manifest, request modelRequest, task recipe.Task, load func(path string) (evaluation.Runtime, error)) (evaluationSession, error) {
	source, err := discovery.Identified(ctx, store, request.Path, mediacapability.Catalog()[task].Resolve)
	if err != nil {
		return nil, fmt.Errorf("evaluate: %s is no %s model: %w", request.Path, task, err)
	}
	return openCapabilitySession(ctx, store, value, source, task, nil, processReading(), func(recipe.Definition) (evaluation.Runtime, func(context.Context) error, error) {
		runtime, err := load(request.Path)
		return runtime, func(context.Context) error { return nil }, err
	})
}

// Evaluate campaigns the suite file under the recipe's authorities.
func (s *capabilitySession) Evaluate(ctx context.Context, path string) error {
	return evaluateSuiteFile(ctx, s.campaign, path)
}

// Close releases the runtime and the session's store.
func (s *capabilitySession) Close() error {
	if s == nil {
		return nil
	}
	return errors.Join(s.release(context.Background()), s.store.Close())
}
