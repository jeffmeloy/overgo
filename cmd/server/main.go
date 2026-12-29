package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"

	"overgo/internal/clioptions"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/export"
	"overgo/internal/heldfile"
	"overgo/internal/hfconvert"
	"overgo/internal/inference"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/projector"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	llamaserver "overgo/internal/server"
	"overgo/internal/tensor"
	"overgo/internal/trainingworkflow"
)

const (
	// generationCatalogLimit bounds the activated models the generation workspace lists.
	generationCatalogLimit = 256

	defaultAnalysisTensorSamples = 4096
	defaultAnalysisTensorBytes   = 64 << 20
	defaultAnalysisPositions     = 64
	defaultAnalysisMDSIterations = 1000
	defaultAnalysisMDSTolerance  = 1e-6
)

func main() {
	clioptions.Main(func() error { return deviceStartupError(run()) })
}

// deviceStartupError types a device allocation failure so the supervising
// launcher classifies the exit without reading error text.
func deviceStartupError(err error) error {
	if driver.IsOutOfMemory(err) {
		return fmt.Errorf("%w: %v", processcontrol.ErrDeviceMemory, err)
	}
	return err
}

// rewardTrainer is how the training workspace runs a reward session: in the
// training command at path, a child process over the store at store whose
// output goes to the server's standard error. With no file at path it is
// nil, and the workspace lists reward training with the reason it cannot
// run: a missing command is no reason to stop the server.
func rewardTrainer(path, store string) func(context.Context, trainingworkflow.Request) (trainingworkflow.Result, error) {
	if _, err := os.Stat(path); errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	return func(ctx context.Context, request trainingworkflow.Request) (trainingworkflow.Result, error) {
		request.Progress = os.Stderr
		return trainingworkflow.ExecuteInCommand(ctx, path, store, request)
	}
}

func run() error {
	if len(os.Args) > 1 && (os.Args[1] == "check" || os.Args[1] == "connect") {
		return runAgentCommand(os.Args[1:], os.Stdout)
	}
	var o serverCommand
	o.flags()
	clioptions.AddModeFlags(flag.CommandLine, os.Args[1:], o.localFlags, o.workspaceFlags)
	flag.Parse()
	o.explicit = clioptions.ExplicitOverrides(flag.CommandLine)
	if flag.NArg() != 1 {
		return errors.New("usage: server [options] <model-reference> | server check -budget duration [options] | server connect <claude-code|opencode|codex> [options]")
	}
	if err := o.checkAccess(); err != nil {
		return err
	}
	ctx, stop := processcontrol.SignalContext(context.Background())
	defer stop()
	return o.start(ctx, flag.Arg(0))
}

// One operator budget covers discovery and all turns, including response reads.
func probeContext(ctx context.Context, budget time.Duration) (context.Context, context.CancelFunc) {
	return context.WithTimeoutCause(ctx, budget, errors.New("server probe exhausted -budget"))
}

// serverCommand holds the startup flags and the local workspaces used by its handler.
type serverCommand struct {
	serveOptions
	modelFlags          *modelcli.ModelFlags
	explicit            clioptions.Overrides
	config              llamaserver.Config
	workflows           llamaserver.WorkflowWorkspaceSet
	transcriptionPolicy *llamaserver.TranscriptionPolicy

	apiKeyFile, projectorPath, draftPath, mediaPolicyPath, resourcePolicyPath string
	transcriptionPolicyPath, trainer, evaluationCommit                        string
	evaluationSuites                                                          []string
	promptCacheEntries                                                        int
	loraDisabled, projectorCUDA, trainingEnabled, modelBuilderEnabled         bool
}

func (o *serverCommand) flags() {
	o.config.Analysis = llamaserver.AnalysisPolicy{
		TensorSamples: defaultAnalysisTensorSamples, TensorReadBytes: defaultAnalysisTensorBytes,
		StatePositions: defaultAnalysisPositions, MDSIterations: defaultAnalysisMDSIterations,
		MDSTolerance: defaultAnalysisMDSTolerance,
	}
	flag.StringVar(&o.address, "listen", "127.0.0.1:8080", "HTTP listen address")
	flag.StringVar(&o.modelID, "model-id", "", "API model identifier; unset uses recipe policy")
	o.modelFlags = modelcli.AddModelFlags(flag.CommandLine, "load GGUF LoRA adapter at global scale 1; repeatable")
	flag.IntVar(&o.maxTokens, "max-tokens", 0, "maximum max_tokens accepted per request; unset uses recipe policy")
	flag.IntVar(&o.maxConcurrent, "max-concurrent", 0, "maximum admitted generation requests; unset uses recipe policy")
	flag.DurationVar(&o.requestTimeout, "request-timeout", 0, "maximum end-to-end request duration; zero disables")
	flag.IntVar(&o.storedResponses, "response-store-entries", 0, "maximum Responses continuation histories retained in memory; unset uses recipe policy")
	flag.IntVar(&o.responseStoreBytes, "response-store-bytes", 0, "maximum aggregate bytes retained for Responses continuation; unset uses recipe policy")
	flag.StringVar(&o.apiKeyFile, "api-key-file", "", "read the /v1 bearer token from this file (or OVERGO_API_KEY)")
	flag.StringVar(&o.transcriptionPolicyPath, "transcription-policy", "", "strict CPU transcription resource policy; unset discovers transcription_policy.json beside the store")
	flag.StringVar(&o.webuiDir, "webui-dir", "", "serve the workbench client from this directory with caching disabled (development); empty serves the embedded client")
}

// localFlags binds options for the local generator and its media inputs.
func (o *serverCommand) localFlags(flags *flag.FlagSet) {
	flags.BoolVar(&o.loraDisabled, "lora-init-without-apply", false, "load adapters with global scale 0")
	flags.BoolVar(&o.config.ContextShift, "context-shift", false, "discard oldest attention KV entries when generation reaches model context")
	flags.BoolVar(&o.config.SPMInfill, "spm-infill", false, "use suffix/prefix/middle instead of prefix/suffix/middle for FIM")
	flags.IntVar(&o.promptCacheEntries, "prompt-cache-entries", 0, "maximum independently reusable prompt states retained by the Runner; unset uses recipe policy")
	flags.IntVar(&o.config.MaxEmbeddingInputs, "max-embedding-inputs", 0, "maximum strings accepted by one embedding request; unset uses recipe policy")
	flags.StringVar(&o.projectorPath, "mmproj", "", "multimodal projector GGUF")
	flags.StringVar(&o.draftPath, "draft", "", "draft layer GGUF the model speculates its greedy requests through (Flash-Next's MTP layer); a request with \"speculative\": false decodes a token a step")
	flags.BoolVar(&o.projectorCUDA, "mmproj-cuda", false, "offload projector operations to CUDA; unset follows active inference placement")
	flags.StringVar(&o.mediaPolicyPath, "media-policy", "", "remote-media JSON policy; empty (the default) disables URLs")
	flags.StringVar(&o.resourcePolicyPath, "resource-policy", "", "Responses file-ID JSON policy; empty (the default) disables file IDs")
	flags.Float64Var(&o.config.VideoFPS, "video-fps", 0, "video frame sampling rate; unset uses recipe policy")
	flags.IntVar(&o.config.VideoMaxFrames, "video-max-frames", 0, "maximum decoded video frames; unset uses recipe policy")
}

// workspaceFlags binds optional workbench controls.
func (o *serverCommand) workspaceFlags(flags *flag.FlagSet) {
	flags.BoolVar(&o.trainingEnabled, "training", false, "enable active recipe-bound training workspace")
	flags.StringVar(&o.trainer, "trainer", artifact.ExecutableName("bin/overgo-train"), "with -training: the built training command a reward run executes in, on the device in its own process; with no file there, reward training is listed with the reason it cannot run")
	flags.BoolVar(&o.modelBuilderEnabled, "model-builder", false, "enable corpus-derived model builder workspace")
	flags.Func("evaluation-suite", "compiled evaluation suite JSON; repeatable", func(value string) error {
		value = strings.TrimSpace(value)
		if value == "" {
			return errors.New("evaluation suite path is empty")
		}
		o.evaluationSuites = append(o.evaluationSuites, value)
		return nil
	})
	flags.StringVar(&o.evaluationCommit, "evaluation-commit", "", "source commit bound to evaluation evidence")
	flags.Uint64Var(&o.config.Analysis.TensorSamples, "analysis-tensor-samples", o.config.Analysis.TensorSamples, "samples retained per analyzed tensor")
	flags.Uint64Var(&o.config.Analysis.TensorReadBytes, "analysis-tensor-bytes", o.config.Analysis.TensorReadBytes, "aggregate tensor bytes read per analysis")
	flags.IntVar(&o.config.Analysis.StatePositions, "analysis-state-positions", o.config.Analysis.StatePositions, "maximum positions retained by state analysis")
	flags.IntVar(&o.config.Analysis.MDSIterations, "analysis-mds-iterations", o.config.Analysis.MDSIterations, "state-layout convergence iteration bound")
	flags.Float64Var(&o.config.Analysis.MDSTolerance, "analysis-mds-tolerance", o.config.Analysis.MDSTolerance, "state-layout relative convergence tolerance")
}

// checkAccess validates explicit transcription and exposure policies before opening a store.
func (o *serverCommand) checkAccess() error {
	if o.transcriptionPolicyPath != "" {
		policy, err := llamaserver.LoadTranscriptionPolicy(o.transcriptionPolicyPath)
		if err != nil {
			return fmt.Errorf("load transcription policy: %w", err)
		}
		o.transcriptionPolicy = &policy
	}
	var err error
	o.apiKey, err = serverKey(o.apiKeyFile)
	if err != nil {
		return err
	}
	if err := clioptions.RequireLoopbackWithoutCredential(o.address, o.apiKey); err != nil {
		return fmt.Errorf("%w (set -api-key-file or OVERGO_API_KEY)", err)
	}
	return nil
}

func serverKey(path string) (string, error) {
	if path != "" {
		data, readErr := os.ReadFile(path)
		if readErr != nil {
			return "", fmt.Errorf("read API key: %w", readErr)
		}
		key := strings.TrimSpace(string(data))
		if key == "" {
			return "", errors.New("API key file is empty")
		}
		return key, nil
	}
	return strings.TrimSpace(os.Getenv("OVERGO_API_KEY")), nil
}

// start resolves all serving modes through the same read-only store.
func (o *serverCommand) start(ctx context.Context, modelReference string) error {
	// A reference the store declares as a remote model serves through the
	// relay; every other reference is a local model path the runner opens.
	repositoryPath, err := o.modelFlags.RepositoryPath()
	if err != nil {
		return err
	}
	o.repository = repositoryPath
	// One read-only open of the store serves each resolution of the start, and the runner's open closes it before the
	// weights load; each resolution opening its own cost a start four opens of the store.
	store, err := overgodb.OpenReadOnly(repositoryPath)
	if err != nil {
		return fmt.Errorf("open model recipe repository: %w", err)
	}
	defer store.Close()
	remote, err := resolveRemoteServing(ctx, store, modelReference)
	if err != nil {
		return err
	}
	if remote != nil {
		return o.remote(ctx, store, remote)
	}
	native, err := resolveTranscriptionServing(ctx, store, modelReference)
	if err != nil {
		return err
	}
	if native != nil {
		if err := store.Close(); err != nil {
			return err
		}
		return serveTranscription(ctx, *native, o.transcriptionPolicy, o.serveOptions)
	}
	return o.local(ctx, store, modelReference)
}

// defaults applies the active serving policy only to omitted overrides.
func (o *serverCommand) defaults(model string, policy modelrecipe.RuntimePolicy) {
	serving := policy.Serving
	clioptions.ApplyDefault(o.explicit, "model-id", &o.modelID, model)
	clioptions.ApplyDefault(o.explicit, "max-concurrent", &o.maxConcurrent, serving.MaxConcurrent)
	clioptions.ApplyDefault(o.explicit, "response-store-entries", &o.storedResponses, serving.StoredResponses)
	clioptions.ApplyDefault(o.explicit, "response-store-bytes", &o.responseStoreBytes, serving.ResponseStoreBytes)
}

// remote hands the relay its declared provider and releases the startup store.
func (o *serverCommand) remote(ctx context.Context, store *overgodb.Store, remote *remoteServing) error {
	o.defaults(remote.provider.Model, remote.policy)
	// Remote requests keep the provider ceiling. For local models New
	// distinguishes an operator limit from the ordinary recipe default.
	clioptions.ApplyDefault(o.explicit, "max-tokens", &o.maxTokens, remote.policy.Serving.MaxTokens)
	// What serves holds its own stores; the start's read-only one closes before it does.
	if err := store.Close(); err != nil {
		return err
	}
	return serveRemote(ctx, remote, o.serveOptions)
}

// local opens the declared projector and draft before binding the local runner.
func (o *serverCommand) local(ctx context.Context, store *overgodb.Store, modelReference string) error {
	var loraScale float32
	if !o.loraDisabled {
		loraScale = tensor.UnitScale
	}
	openOptions := o.modelFlags.OpenOptions(loraScale)
	openOptions.Draft = o.draftPath
	// A served model decodes through Strata's round where its facts are the round's (inference.OpenOptions.StrataRound),
	// and drafts through its own next-token layer by default only where drafting is faster (JudgeOwnDrafts), by the verdict
	// the store records for its model, build and card where one is.
	openOptions.StrataRound, openOptions.JudgeOwnDrafts = true, true
	if _, set := o.explicit["prompt-cache-entries"]; set {
		openOptions.PromptCacheEntries = o.promptCacheEntries
	}
	var err error
	// The projector and the draft come from the command line or from the store: with
	// no -mmproj or -draft, the model's active projection and speculation recipes name
	// their bytes, so every launcher serves the modalities and the draft the store
	// declares, read over the one open of the store. The projector opens before the
	// model, whose hybrid expert cache takes the device memory it leaves.
	var vision, audio modelapi.ProjectorSession
	reserve, bind := modelcli.ModelReserve(ctx)
	{
		model, resolvedRecipe, identityErr := modelcli.ResolveModel(ctx, store, modelReference)
		if identityErr != nil {
			return errors.Join(identityErr, store.Close())
		}
		clioptions.ApplyDefault(o.explicit, "mmproj-cuda", &o.projectorCUDA, slices.ContainsFunc(resolvedRecipe.Stages, func(stage recipe.Stage) bool {
			return stage.Node.Placement == recipe.PlacementDevice || stage.Node.Placement == recipe.PlacementHybrid
		}))
		memo := discovery.LoadMemo(ctx, store)
		heldfile.Session.Use(memo.IdentifyHeld)
		if openOptions.Draft == "" {
			draft, _, draftErr := discovery.ActiveDraft(ctx, store, model, memo)
			if draftErr != nil {
				return errors.Join(fmt.Errorf("resolve declared draft: %w", draftErr), store.Close())
			}
			openOptions.Draft = draft
		}
		resolved := o.projectorPath
		if resolved == "" {
			declared, ok, resolveErr := discovery.ActiveProjector(ctx, store, model, memo)
			if resolveErr != nil {
				return errors.Join(fmt.Errorf("resolve declared projector: %w", resolveErr), store.Close())
			}
			if ok {
				resolved = declared
				log.Printf("serving the declared projector %s", resolved)
			}
		}
		if resolved != "" {
			vision, err = projector.OpenActiveSession(ctx, store, model, resolved, projector.OpenOptions{
				Claim: memo.Claim, CUDA: o.projectorCUDA, DeviceOrdinal: *o.modelFlags.DeviceOrdinal, MemoryReserve: reserve, Directory: hfconvert.OpenProjectorDirectory,
			})
		}
		if err != nil {
			return fmt.Errorf("open multimodal projector: %w", err)
		}
		if vision != nil {
			defer vision.Close()
			if vision.Capabilities().Audio {
				audio = vision
			}
		}
	}
	loading, stages := processmeasure.WithStages(ctx)
	before, _ := driver.ProcessTransferBytes()
	started := time.Now()
	runner, err := o.modelFlags.OpenRunnerFromStore(loading, store, modelReference, openOptions)
	if err != nil {
		return err
	}
	defer runner.Close()
	// Swap's readiness also pays for starting a process and opening the
	// workbench. Report the runner and its weight load separately.
	load := time.Since(started)
	after, _ := driver.ProcessTransferBytes()
	parts, measureErr := stages.Parts()
	host, hostErr := processmeasure.SelfPeakWorkingSet()
	if err := errors.Join(measureErr, hostErr); err != nil {
		log.Printf("load measurement unavailable: %v", err)
	} else {
		for _, part := range parts {
			if part.Name == "weights" {
				log.Printf("runner load %s including weights %s, %d bytes uploaded, peak host %d device %d bytes",
					load, part.Wall, after-before, host, driver.ProcessPeakBytes())
			}
		}
	}
	bind(runner)
	description, err := runner.RecipeRuntimeDescription(recipe.TaskInference)
	if err != nil {
		return err
	}
	policy := runner.RuntimePolicy()
	serving := policy.Serving
	o.defaults(serving.ModelID, policy)
	clioptions.ApplyDefault(o.explicit, "max-embedding-inputs", &o.config.MaxEmbeddingInputs, serving.MaxEmbeddingInputs)
	clioptions.ApplyDefault(o.explicit, "video-fps", &o.config.VideoFPS, serving.Video.FPS)
	clioptions.ApplyDefault(o.explicit, "video-max-frames", &o.config.VideoMaxFrames, serving.Video.MaxFrames)
	o.config.RuntimePolicy = policy
	o.config.ImageProjector, o.config.AudioProjector = vision, audio
	return o.workbench(ctx, runner, description.Identity, modelReference)
}

// workbench keeps the local store and transcription workspace open until the server drains.
func (o *serverCommand) workbench(ctx context.Context, runner *inference.Runner, identity modelrecipe.ProgramIdentity, modelReference string) error {
	var err error
	// Browse roots remain optional unless training is enabled.
	roots, rootsErr := dataroot.Resolve()
	repoPath := o.repository
	if rootsErr == nil && repoPath == "" {
		repoPath = roots.Store
	}
	o.config.OvergoDBPath = repoPath
	if o.config.OvergoDBPath != "" {
		o.config.Repository, err = overgodb.Create(o.config.OvergoDBPath)
		if err != nil {
			return fmt.Errorf("open workspace repository: %w", err)
		}
		defer o.config.Repository.Close()
		if torn := o.config.Repository.TornTail(); torn != 0 {
			log.Printf("store: cut %d bytes from the journal's end that held no whole commit", torn)
		}
	}
	transcription, err := o.transcription(ctx)
	if err != nil {
		return err
	}
	if transcription != nil {
		defer transcription.Close()
		o.workflows = append(o.workflows, transcription)
	}
	if o.trainingEnabled {
		if rootsErr != nil {
			return rootsErr
		}
		if err := o.training(ctx, roots, runner.ModelID()); err != nil {
			return err
		}
	}
	// Fine-tuning on conversations rides the store alone, as exports do: it trains
	// the served model, so it needs only that model and the roots it writes under.
	if o.config.Repository != nil && rootsErr == nil {
		workspace, err := llamaserver.NewSFTWorkspace(o.config.Repository, roots, llamaserver.SFTTrainer{
			Model: runner.ModelID(), File: roots.ResolveModelPath(modelReference),
			Render: conversationRenderer(runner),
		})
		if err != nil {
			log.Printf("conversation fine-tuning unavailable: %v", err)
		} else {
			o.workflows = append(o.workflows, workspace)
		}
	}
	if o.modelBuilderEnabled {
		if err := o.modelBuilder(ctx); err != nil {
			return err
		}
	}
	if o.config.Repository != nil {
		o.generation(roots, rootsErr)
	}
	if len(o.workflows) > 0 {
		o.config.Workflows = o.workflows
	}
	if err := o.evaluation(identity); err != nil {
		return err
	}
	return o.listen(ctx, runner)
}

// transcription honors an explicit policy and tolerates an unavailable discovered one.
func (o *serverCommand) transcription(ctx context.Context) (*llamaserver.TranscriptionWorkspace, error) {
	transcriptionPolicy := o.transcriptionPolicy
	// A transcription policy declared beside the store (the data root's
	// transcription_policy.json) serves without the flag, so a server the
	// swap proxy launches offers the store's active transcription recipe;
	// its refusal (the recipe retired) is logged, not fatal.
	discovered := false
	if transcriptionPolicy == nil && o.config.OvergoDBPath != "" {
		candidate := dataroot.Roots{Store: o.config.OvergoDBPath}.File(dataroot.TranscriptionPolicy)
		_, present, statErr := pathidentity.Present(candidate)
		if statErr != nil {
			return nil, fmt.Errorf("load transcription policy: %w", statErr)
		}
		if present {
			policy, err := llamaserver.LoadTranscriptionPolicy(candidate)
			if err != nil {
				return nil, fmt.Errorf("load transcription policy: %w", err)
			}
			transcriptionPolicy, discovered = &policy, true
		}
	}
	if transcriptionPolicy != nil {
		if o.config.Repository == nil {
			return nil, errors.New("transcription workspace requires a repository")
		}
		// A policy found beside the store serves transcription where it can (a build of a committed tree); one named
		// on the command line must.
		var workspace *llamaserver.TranscriptionWorkspace
		commit, err := runrecord.ExecutableCodeCommit(".")
		if err != nil {
			err = fmt.Errorf("bind transcription source: %w", err)
		} else {
			workspace, err = llamaserver.NewTranscriptionWorkspace(ctx, o.config.Repository, *transcriptionPolicy, commit)
		}
		switch {
		case err != nil && discovered:
			log.Printf("transcription workspace unavailable under the declared policy: %v", err)
		case err != nil:
			return nil, fmt.Errorf("open transcription workspace: %w", err)
		default:
			return workspace, nil
		}
	}
	return nil, nil
}

// training opens the optional reward workspace without requiring a training recipe.
func (o *serverCommand) training(ctx context.Context, roots dataroot.Roots, model artifact.ID) error {
	workspace, err := llamaserver.NewTrainingWorkspace(ctx, o.config.Repository, roots, model, rewardTrainer(o.trainer, o.config.OvergoDBPath))
	switch {
	case errors.Is(err, llamaserver.ErrNoTrainingRecipe):
		log.Printf("training: %v; conversation fine-tuning stays open", err)
	case err != nil:
		return fmt.Errorf("open training workspace: %w", err)
	default:
		o.workflows = append(o.workflows, workspace)
	}
	return nil
}

// modelBuilder prepares corpus-derived model building.
func (o *serverCommand) modelBuilder(ctx context.Context) error {
	workspace, err := llamaserver.NewModelBuilderWorkspace(ctx, o.config.Repository)
	if err != nil {
		return fmt.Errorf("open model builder workspace: %w", err)
	}
	o.workflows = append(o.workflows, workspace)
	return nil
}

// generation enables store-backed generation, exports and merges.
func (o *serverCommand) generation(roots dataroot.Roots, rootsErr error) {
	o.config.StillDepth = mediacapability.StillDepth
	o.config.FinishStill = mediacapability.FinishStill
	o.config.FinishClip = mediacapability.FinishClip
	o.workflows = append(o.workflows, llamaserver.NewStoreGenerationWorkspace(o.config.Repository,
		llamaserver.BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent), generationCatalogLimit))
	// GGUF exports and merges ride the store too, written under the models root.
	// Their runs bind the executable's source when it names a clean commit.
	if rootsErr != nil {
		log.Printf("server: GGUF exports and merges are not offered: the data root is unresolved: %v", rootsErr)
	} else {
		sourceCommit, commitErr := runrecord.ExecutableCodeCommit(".")
		if commitErr != nil {
			log.Printf("server: GGUF exports and merges bind no source commit: %v", commitErr)
		}
		o.workflows = append(o.workflows, llamaserver.NewGGUFWorkspace(o.config.Repository, roots.Models, generationCatalogLimit,
			llamaserver.GGUFWriters{Types: export.GGUFTypes(), Export: export.GGUF, Merge: export.MergeGGUF,
				ExportSize: export.GGUFSize, MergeSize: export.MergeGGUFSize}, sourceCommit))
	}
}

// evaluation binds the selected suites to their serving identity and revision.
func (o *serverCommand) evaluation(identity modelrecipe.ProgramIdentity) error {
	// The workspace opens whenever a trustworthy commit identity exists:
	// suite files bind explicitly, and with none named the suites derive
	// from the store's benchmark catalog, so the workbench evaluates out
	// of the box. Without -evaluation-commit the clean worktree HEAD
	// stands in; a dirty tree leaves evaluation off rather than binding
	// evidence to a commit that differs from executed source.
	workspaceCommit := strings.TrimSpace(o.evaluationCommit)
	if workspaceCommit == "" {
		if head, headErr := runrecord.VerifyingCommit("."); headErr == nil {
			workspaceCommit = head
		} else if len(o.evaluationSuites) > 0 {
			return fmt.Errorf("open evaluation workspace: %w", headErr)
		}
	}
	if workspaceCommit != "" {
		environment, err := runrecord.CurrentEnvironment(fmt.Sprintf("cuda:%d", *o.modelFlags.DeviceOrdinal), "cuda")
		if err != nil {
			return err
		}
		evaluationWorkspace, err := llamaserver.NewEvaluationWorkspace(
			o.config.Repository, identity, environment,
			workspaceCommit, o.storedResponses, o.evaluationSuites,
		)
		if err != nil && len(o.evaluationSuites) > 0 {
			return fmt.Errorf("open evaluation workspace: %w", err)
		}
		if err != nil {
			log.Printf("evaluation workspace unavailable: %v", err)
			return nil
		}
		o.config.Evaluation = evaluationWorkspace
	}
	return nil
}

// listen applies intake policies and starts the local HTTP handler.
func (o *serverCommand) listen(ctx context.Context, runner *inference.Runner) error {
	var err error
	var mediaPolicy *llamaserver.RemoteMediaPolicy
	if o.mediaPolicyPath != "" {
		mediaPolicy, err = llamaserver.LoadRemoteMediaPolicy(o.mediaPolicyPath)
		if err != nil {
			return err
		}
	}
	var resourcePolicy *llamaserver.ResponseFilePolicy
	if o.resourcePolicyPath != "" {
		resourcePolicy, err = llamaserver.LoadResponseFilePolicy(o.resourcePolicyPath)
		if err != nil {
			return err
		}
	}
	// The intake decodes video with the FFmpeg the clip runtime writes and
	// reads clips with, so an MP4 is accepted exactly when one can be served.
	ffmpegPath, ffmpegErr := media.FFmpeg()
	if ffmpegErr != nil {
		log.Printf("MP4 is not accepted: %v", ffmpegErr)
	}
	servingEnvironment, err := budgetedEnvironment(*o.modelFlags.DeviceOrdinal)
	if err != nil {
		return err
	}
	libraryIntake, err := serverLibraryIntake()
	if err != nil {
		return err
	}
	o.config.Environment = servingEnvironment
	o.config.ModelID = o.modelID
	o.config.MaxTokens = o.maxTokens
	o.config.MaxConcurrent = o.maxConcurrent
	o.config.APIKey = o.apiKey
	o.config.RequestTimeout = o.requestTimeout
	o.config.RemoteMediaPolicy = mediaPolicy
	o.config.ResponseFiles = resourcePolicy
	o.config.MaxStoredResponses = o.storedResponses
	o.config.ResponseStoreBytes = o.responseStoreBytes
	o.config.FFmpegPath = ffmpegPath
	o.config.HubToken = os.Getenv("OVERGO_HF_TOKEN")
	o.config.WebUIDir = o.webuiDir
	o.config.LibraryIntake = libraryIntake
	o.config.Loop = serverLoop(ctx)
	o.config.Scorecard = serverScorecard
	o.config.ScorecardHistory = scorecardHistory(o.config.OvergoDBPath)
	o.config.ProviderKeys = providerIntake.Keys
	handler, err := llamaserver.New(o.config, runner)
	if err != nil {
		return err
	}
	log.Printf("serving model %q on http://%s", o.modelID, o.address)
	return serve(ctx, o.address, handler, o.requestTimeout)
}

// serve binds the address, announces the bound listener, and runs the handler under the recorded exposure limits
// until the context ends; the drain then ends the subscriptions pages hold open (exposedServer) and waits for every
// other request in flight, each already bounded by the declared request timeout when one is set, and a further
// interrupt abandons it. It owns the handler from the call on and closes it once the drain is over, in every mode.
func serve(ctx context.Context, address string, handler *llamaserver.Handler, requestTimeout time.Duration) error {
	defer handler.Close()
	httpServer, err := exposedServer(handler, exposureRecord)
	if err != nil {
		return err
	}
	listener, err := net.Listen("tcp", address)
	if err != nil {
		return err
	}
	// The announcement follows the bind: a launcher reading it may connect at once.
	log.Printf("%s%s", processcontrol.ListeningAnnouncement, listener.Addr())
	serverError := make(chan error, 1)
	go func() {
		serverError <- httpServer.Serve(listener)
	}()
	select {
	case err := <-serverError:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	case <-ctx.Done():
	}
	log.Print("shutting down; a second interrupt abandons the drain")
	drain, stop := processcontrol.SignalContext(context.Background())
	defer stop()
	if requestTimeout > 0 {
		var cancel context.CancelFunc
		drain, cancel = context.WithTimeoutCause(drain, requestTimeout, errors.New("server: the drain outlived the request timeout"))
		defer cancel()
	}
	if err := httpServer.Shutdown(drain); err != nil {
		return fmt.Errorf("server shutdown: %w", err)
	}
	err = <-serverError
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}
