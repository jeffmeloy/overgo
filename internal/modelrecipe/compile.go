package modelrecipe

import (
	"errors"
	"fmt"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/model"
	"overgo/internal/recipe"
	"overgo/internal/workflowrecipe"
)

const (
	ModuleCompileModelPlan  recipe.ModuleID = "model.compile-plan"
	ModuleCompileDecodePlan recipe.ModuleID = "model.compile-decode-plan"
	ModuleForwardTokens     recipe.ModuleID = "model.forward-tokens"
	// ModuleCaptureRepresentation identifies the model-boundary representation capture stage.
	ModuleCaptureRepresentation recipe.ModuleID = "model.capture-representation"
	// ModuleInjectRepresentation identifies the model-boundary representation injection stage.
	ModuleInjectRepresentation recipe.ModuleID = "model.inject-representation"
	// moduleDraftTokens drafts the tokens a model's decoding verifies with the draft layer the speculation recipe binds.
	moduleDraftTokens         recipe.ModuleID = "model.draft-tokens"
	moduleStateAdapter        recipe.ModuleID = "model.state-adapter"
	ModuleThoughtBankGenerate recipe.ModuleID = "model.thoughtbank-generate"
	// ModuleForecastSeries: host forward for series-forecast capability
	// packages; input series tensor, output quantile-forecast tensor.
	ModuleForecastSeries recipe.ModuleID = "model.forecast-series"
	// ModuleTabularPredict: host forward for tabular ICL capability
	// packages; input table tensor, output per-row predictions tensor.
	ModuleTabularPredict recipe.ModuleID = "model.tabular-predict"
	ModuleSeq2SeqEncode  recipe.ModuleID = "model.seq2seq-encode"
	ModuleSeq2SeqPrepare recipe.ModuleID = "model.seq2seq-prepare"
	ModuleSeq2SeqSelect  recipe.ModuleID = "model.seq2seq-select"
	ModuleSpeechTokenize recipe.ModuleID = "model.speech-tokenize"
	ModuleSpeechGenerate recipe.ModuleID = "model.speech-generate"
	ModuleSpeechDecode   recipe.ModuleID = "model.speech-decode"
	// ModuleCodecSpeechSpeak and ModuleCodecSpeechDecode are speech whose language model draws the codes of an audio codec.
	ModuleCodecSpeechSpeak  recipe.ModuleID = "model.codec-speech-speak"
	ModuleCodecSpeechDecode recipe.ModuleID = "model.codec-speech-decode"

	ModuleLatentImagePrepare       recipe.ModuleID = "model.latent-image-prepare"
	ModuleLatentImageIntegrate     recipe.ModuleID = "model.latent-image-integrate"
	ModuleLatentImageDecode        recipe.ModuleID = "model.latent-image-decode"
	ModuleOscillatorImagePrepare   recipe.ModuleID = "model.oscillator-image-prepare"
	ModuleOscillatorImageIntegrate recipe.ModuleID = "model.oscillator-image-integrate"
	ModuleOscillatorImageDecode    recipe.ModuleID = "model.oscillator-image-decode"
	ModuleDiffusionImagePrepare    recipe.ModuleID = "model.diffusion-image-prepare"
	ModuleDiffusionImageIntegrate  recipe.ModuleID = "model.diffusion-image-integrate"
	ModuleDiffusionImageDecode     recipe.ModuleID = "model.diffusion-image-decode"
	ModuleACEStepEncode            recipe.ModuleID = "model.ace-step-encode"
	ModuleACEStepDenoise           recipe.ModuleID = "model.ace-step-denoise"
	ModuleACEStepDecode            recipe.ModuleID = "model.ace-step-decode"
	ModuleACEStepPlan              recipe.ModuleID = "model.ace-step-plan"
	ModuleOscillatorVideoPrepare   recipe.ModuleID = "model.oscillator-video-prepare"
	ModuleOscillatorVideoIntegrate recipe.ModuleID = "model.oscillator-video-integrate"
	ModuleOscillatorVideoDecode    recipe.ModuleID = "model.oscillator-video-decode"
	ModuleRoutedImagePrepare       recipe.ModuleID = "model.routed-image-prepare"
	ModuleRoutedImageIntegrate     recipe.ModuleID = "model.routed-image-integrate"
	ModuleRoutedImageDecode        recipe.ModuleID = "model.routed-image-decode"
	ModuleLatentVideoPrepare       recipe.ModuleID = "model.latent-video-prepare"
	ModuleLatentVideoIntegrate     recipe.ModuleID = "model.latent-video-integrate"
	ModuleLatentVideoDecode        recipe.ModuleID = "model.latent-video-decode"
	ModuleReferenceVideoPrepare    recipe.ModuleID = "model.reference-video-prepare"
	ModuleReferenceVideoIntegrate  recipe.ModuleID = "model.reference-video-integrate"
	ModuleReferenceVideoDecode     recipe.ModuleID = "model.reference-video-decode"
	ModuleVQAPrepare               recipe.ModuleID = "model.vqa-prepare"
	ModuleVQAGenerate              recipe.ModuleID = "model.vqa-generate"
	// ModuleEmbedImage identifies the host image-embedding forward: an
	// encoded image in, its pooled embedding vector out.
	ModuleEmbedImage recipe.ModuleID = "model.embed-image"
	// ModuleReconstructImage identifies an autoencoder's round trip: an
	// encoded picture in, the picture its latent decodes to out.
	ModuleReconstructImage recipe.ModuleID = "model.reconstruct-image"
	// ModuleReconstructRepresentation identifies a representation
	// autoencoder's round trip, which runs on the host: an encoded picture
	// in, the picture its decoder makes of the encoder's tokens out.
	ModuleReconstructRepresentation recipe.ModuleID = "model.reconstruct-representation"
)

// The host stages of an RAE collection's class-conditional generation:
// seeded noise, the DiT-DH's sampled latent, and the ViT decoder's image.
const (
	// ModuleRAEImagePrepare draws a request's seeded noise.
	ModuleRAEImagePrepare recipe.ModuleID = "model.rae-image-prepare"
	// ModuleRAEImageIntegrate samples the class's latent from the noise.
	ModuleRAEImageIntegrate recipe.ModuleID = "model.rae-image-integrate"
	// ModuleRAEImageDecode decodes the sampled latent to an image.
	ModuleRAEImageDecode recipe.ModuleID = "model.rae-image-decode"
)

// Serving can validate inference without constructing any media modules.
// The full catalog registers the same declarations to check IDs across tasks.
var inferenceCatalog = sync.OnceValue(func() *recipe.Catalog { return checkedCatalog(inferenceModules()) })
var catalog = sync.OnceValue(mustCatalog)

type Plan struct {
	Identity  ProgramIdentity
	Recipe    recipe.Definition
	Model     model.ModelPlan
	Decode    DecodePlan
	Residency recipe.ResidencyPolicy
	Nodes     []recipe.Node
	Evidence  []artifact.ID
}

// Runtime defines compiled execution surface.
type Runtime string

const RuntimeInference Runtime = "inference"

// ProgramIdentity defines exact serving bindings.
type ProgramIdentity struct {
	Model         artifact.ID            `json:"model"`
	Profile       artifact.ID            `json:"profile"`
	Definition    artifact.ID            `json:"definition"`
	Recipe        artifact.ID            `json:"recipe"`
	RecipeVersion uint16                 `json:"recipe_version"`
	Placement     recipe.Placement       `json:"placement"`
	Residency     recipe.ResidencyPolicy `json:"residency"`
	Runtime       Runtime                `json:"runtime"`
}

// DecodeSessionPolicy defines compiled decode-graph lifetime.
type DecodeSessionPolicy = recipe.SessionPolicy

const (
	DecodeSessionRequest  = recipe.SessionRequest
	DecodeSessionCapacity = recipe.SessionCapacity
)

// DecodePlan defines recipe-owned session program.
type DecodePlan struct {
	Session DecodeSessionPolicy
}

func InferenceWithModelDefinition(
	modelID artifact.ID,
	profileID artifact.ID,
	definitionID artifact.ID,
	placement recipe.Placement,
	session DecodeSessionPolicy,
	residency recipe.ResidencyPolicy,
) (recipe.Definition, error) {
	return inference([]recipe.Dependency{
		{Role: recipe.DependencyModel, Artifact: modelID},
		{Role: recipe.DependencyProfile, Artifact: profileID},
		{Role: recipe.DependencyDefinition, Artifact: definitionID},
	}, placement, session, residency)
}

const (
	sourceModelSlot uint32 = iota
	targetModelSlot
)

// RepresentationBridgeCompiler binds the execution and lifetime policies for
// two models that exchange an exact contracted representation through an
// adapter artifact.
type RepresentationBridgeCompiler struct {
	SourcePlacement recipe.Placement
	TargetPlacement recipe.Placement
	SourceResidency recipe.ResidencyPolicy
	TargetResidency recipe.ResidencyPolicy
	SourceSession   recipe.SessionPolicy
	TargetSession   recipe.SessionPolicy
}

// Definition compiles the source capture and target injection stages into one
// content-addressed recipe. Profile slots bind the representation contracts to
// the same source and target ordering as the model slots.
func (compiler RepresentationBridgeCompiler) Definition(
	sourceModel, targetModel artifact.ID,
	sourceContract, targetContract artifact.ID,
	bridge artifact.ID,
) (recipe.Definition, error) {
	if err := validateResidencyPlacement(compiler.SourceResidency, compiler.SourcePlacement); err != nil {
		return recipe.Definition{}, fmt.Errorf("model recipe: source representation component: %w", err)
	}
	if err := validateResidencyPlacement(compiler.TargetResidency, compiler.TargetPlacement); err != nil {
		return recipe.Definition{}, fmt.Errorf("model recipe: target representation component: %w", err)
	}
	if compiler.SourceSession == "" || !compiler.SourceSession.Valid() ||
		compiler.TargetSession == "" || !compiler.TargetSession.Valid() {
		return recipe.Definition{}, errors.New("model recipe: representation component session is invalid")
	}
	capture := recipe.Node{
		ID: "capture", Module: ModuleCaptureRepresentation,
		Placement: compiler.SourcePlacement, Session: compiler.SourceSession,
		Residency: compiler.SourceResidency, ModelSlot: sourceModelSlot,
	}
	inject := recipe.Node{
		ID: "inject", Module: ModuleInjectRepresentation,
		Placement: compiler.TargetPlacement, Session: compiler.TargetSession,
		Residency: compiler.TargetResidency, ModelSlot: targetModelSlot,
	}
	return recipe.NewDefinitionWithDependencies(
		recipe.TaskProjection,
		[]recipe.Dependency{
			{Role: recipe.DependencyModel, Slot: sourceModelSlot, Artifact: sourceModel},
			{Role: recipe.DependencyModel, Slot: targetModelSlot, Artifact: targetModel},
			{Role: recipe.DependencyProfile, Slot: sourceModelSlot, Artifact: sourceContract},
			{Role: recipe.DependencyProfile, Slot: targetModelSlot, Artifact: targetContract},
			{Role: recipe.DependencyAdapter, Artifact: bridge},
		},
		[]recipe.Node{capture, inject},
		[]recipe.Edge{{
			From: recipe.Endpoint{Node: capture.ID, Port: "representation"},
			To:   recipe.Endpoint{Node: inject.ID, Port: "representation"},
		}},
		[]recipe.Input{{
			Name: "input", Data: recipe.DataTensor,
			Target: recipe.Endpoint{Node: capture.ID, Port: "input"},
		}},
		[]recipe.Output{{
			Name: "output", Data: recipe.DataTensor,
			Source: recipe.Endpoint{Node: inject.ID, Port: "output"},
		}},
	)
}

type scalarStage struct {
	node               recipe.NodeID
	module             recipe.ModuleID
	input, output      recipe.PortName
	inputData, outData recipe.DataKind
	session            recipe.SessionPolicy
}

type linearCapability struct {
	placement recipe.Placement
	stages    []scalarStage
}

type projectionStage struct {
	name    string
	media   recipe.DataKind
	tensor  recipe.DataKind
	decode  recipe.ModuleID
	project recipe.ModuleID
}

var projectionStages = map[recipe.DataKind]projectionStage{
	recipe.DataImage: {"image", recipe.DataImage, recipe.DataImageTensor, workflowrecipe.ModuleDecodeImage, workflowrecipe.ModuleProjectImage},
	recipe.DataAudio: {"audio", recipe.DataAudio, recipe.DataAudioTensor, workflowrecipe.ModuleDecodeAudio, workflowrecipe.ModuleProjectAudio},
	recipe.DataVideo: {"video", recipe.DataVideo, recipe.DataVideoTensor, workflowrecipe.ModuleDecodeVideo, workflowrecipe.ModuleProjectVideo},
}

// sessionComponentRoles names the dependency role a session-bearing
// node's module loads when it is not the model slot: projector modules
// load the projector artifact, so their sessions account those bytes.
var sessionComponentRoles = map[recipe.ModuleID]recipe.DependencyRole{
	workflowrecipe.ModuleProjectImage: recipe.DependencyProjector,
	workflowrecipe.ModuleProjectAudio: recipe.DependencyProjector,
	workflowrecipe.ModuleProjectVideo: recipe.DependencyProjector,
}

// DraftDefinition returns the speculation recipe binding a model to the draft layer its decoding drafts through, as a
// projection recipe binds its projector: a launcher that names no draft serves the one the model's active speculation
// recipe binds.
func DraftDefinition(modelID, draftID artifact.ID) (recipe.Definition, error) {
	return recipe.NewDefinitionWithDependencies(
		recipe.TaskSpeculation,
		[]recipe.Dependency{{Role: recipe.DependencyModel, Artifact: modelID}, {Role: recipe.DependencyDraft, Artifact: draftID}},
		[]recipe.Node{{ID: "draft", Module: moduleDraftTokens, Placement: recipe.PlacementDevice}},
		nil,
		[]recipe.Input{{Name: "tokens", Data: recipe.DataTokens, Target: recipe.Endpoint{Node: "draft", Port: "tokens"}}},
		[]recipe.Output{{Name: "drafts", Data: recipe.DataTokens, Source: recipe.Endpoint{Node: "draft", Port: "drafts"}}},
	)
}

var stateAdapter = linearCapability{placement: recipe.PlacementHost, stages: []scalarStage{
	{node: "adapt", module: moduleStateAdapter, input: "state", output: "adapted", inputData: recipe.DataTensor, outData: recipe.DataTensor},
}}

// AdapterDefinition projects saved state for the target. Only a directional
// bridge also names a source model, in slot one.
func AdapterDefinition(target, source, adapter, profile artifact.ID) (recipe.Definition, error) {
	deps := []recipe.Dependency{
		{Role: recipe.DependencyAdapter, Artifact: adapter},
		{Role: recipe.DependencyProfile, Artifact: profile},
	}
	if source.Valid() {
		deps = append(deps, recipe.Dependency{Role: recipe.DependencyModel, Slot: 1, Artifact: source})
	}
	return stateAdapter.definition(recipe.TaskProjection, target, deps...)
}

// ProjectionDefinition returns one exact projector bundle with one branch per supported modality.
func ProjectionDefinition(
	modelID, projectorID, processorProfile artifact.ID,
	media ...recipe.DataKind,
) (recipe.Definition, error) {
	if len(media) == 0 {
		return recipe.Definition{}, errors.New("model recipe: projection bundle is empty")
	}
	media = slices.Clone(media)
	slices.Sort(media)
	media = slices.Compact(media)
	nodes := make([]recipe.Node, 0, 2*len(media))
	edges := make([]recipe.Edge, 0, len(media))
	inputs := make([]recipe.Input, 0, len(media))
	outputs := make([]recipe.Output, 0, len(media))
	for _, kind := range media {
		stage, ok := projectionStages[kind]
		if !ok {
			return recipe.Definition{}, fmt.Errorf("model recipe: unsupported projection media %q", kind)
		}
		decodeID := recipe.NodeID(stage.name + "-decode")
		projectID := recipe.NodeID(stage.name + "-project")
		// The decode node is a pure media transform; the project node loads
		// the projector artifact per request, so it carries the session the
		// component plan accounts for.
		nodes = append(nodes,
			recipe.Node{ID: decodeID, Module: stage.decode, Placement: recipe.PlacementHybrid},
			recipe.Node{ID: projectID, Module: stage.project, Placement: recipe.PlacementHybrid, Session: recipe.SessionRequest},
		)
		edges = append(edges, recipe.Edge{
			From: recipe.Endpoint{Node: decodeID, Port: "tensor"},
			To:   recipe.Endpoint{Node: projectID, Port: "tensor"},
		})
		inputs = append(inputs, recipe.Input{
			Name: recipe.PortName(stage.name), Data: stage.media,
			Target: recipe.Endpoint{Node: decodeID, Port: "media"},
		})
		outputs = append(outputs, recipe.Output{
			Name: recipe.PortName(stage.name + "-embeddings"), Data: recipe.DataEmbeddings,
			Source: recipe.Endpoint{Node: projectID, Port: "embeddings"},
		})
	}
	dependencies := []recipe.Dependency{
		{Role: recipe.DependencyModel, Artifact: modelID},
		{Role: recipe.DependencyProjector, Artifact: projectorID},
	}
	if processorProfile.Valid() {
		dependencies = append(dependencies, recipe.Dependency{
			Role: recipe.DependencyProcessorProfile, Artifact: processorProfile,
		})
	}
	return recipe.NewDefinitionWithDependencies(
		recipe.TaskProjection,
		dependencies,
		nodes, edges, inputs, outputs,
	)
}

func (c linearCapability) definition(task recipe.Task, modelID artifact.ID, dependencies ...recipe.Dependency) (recipe.Definition, error) {
	return c.componentDefinition(task, modelID, nil, dependencies...)
}

// ComponentBinding slots one stage node onto the component model that
// backs it, while the definition keeps the combination-exact composite
// identity as its primary model.
type ComponentBinding struct {
	Node  recipe.NodeID
	Model artifact.ID
}

// componentDefinition compiles the linear topology with each bound
// stage executing against its component model through a slotted model
// dependency; unbound stages stay on the primary composite slot.
func (c linearCapability) componentDefinition(
	task recipe.Task,
	modelID artifact.ID,
	bindings []ComponentBinding,
	dependencies ...recipe.Dependency,
) (recipe.Definition, error) {
	models := make(map[recipe.NodeID]artifact.ID, len(bindings))
	for _, binding := range bindings {
		if _, duplicate := models[binding.Node]; duplicate {
			return recipe.Definition{}, fmt.Errorf("model recipe: node %q has two component bindings", binding.Node)
		}
		models[binding.Node] = binding.Model
	}
	nodes := make([]recipe.Node, len(c.stages))
	edges := make([]recipe.Edge, len(c.stages)-1)
	// Stage order fixes the slots regardless of the order files were discovered.
	slotted := make([]recipe.Dependency, 0, len(bindings))
	for index, stage := range c.stages {
		nodes[index] = recipe.Node{
			ID: stage.node, Module: stage.module, Placement: c.placement,
			Session: stage.session,
		}
		if model, ok := models[stage.node]; ok {
			slot := uint32(len(slotted)) + 1
			nodes[index].ModelSlot = slot
			slotted = append(slotted, recipe.Dependency{Role: recipe.DependencyModel, Slot: slot, Artifact: model})
		}
		if index > 0 {
			prior := c.stages[index-1]
			edges[index-1] = recipe.Edge{
				From: recipe.Endpoint{Node: prior.node, Port: prior.output},
				To:   recipe.Endpoint{Node: stage.node, Port: stage.input},
			}
		}
	}
	if len(slotted) != len(bindings) {
		return recipe.Definition{}, errors.New("model recipe: component binding names an unknown stage")
	}
	first, last := c.stages[0], c.stages[len(c.stages)-1]
	dependencies = append([]recipe.Dependency{{Role: recipe.DependencyModel, Artifact: modelID}}, dependencies...)
	dependencies = append(dependencies, slotted...)
	return recipe.NewDefinitionWithDependencies(
		task, dependencies, nodes, edges,
		[]recipe.Input{{Name: first.input, Data: first.inputData, Target: recipe.Endpoint{Node: first.node, Port: first.input}}},
		[]recipe.Output{{Name: last.output, Data: last.outData, Source: recipe.Endpoint{Node: last.node, Port: last.output}}},
	)
}

func (c linearCapability) modules(task recipe.Task) []recipe.Module {
	modules := make([]recipe.Module, len(c.stages))
	for index, stage := range c.stages {
		modules[index] = recipe.Module{
			ID: stage.module, Tasks: []recipe.Task{task}, Placements: []recipe.Placement{c.placement},
			Inputs:  []recipe.Port{{Name: stage.input, Data: stage.inputData, Cardinality: recipe.CardinalityOne}},
			Outputs: []recipe.Port{{Name: stage.output, Data: stage.outData, Cardinality: recipe.CardinalityOne}},
		}
	}
	return modules
}

var linearCapabilities = map[recipe.Task]linearCapability{
	recipe.TaskGeneration: {placement: recipe.PlacementHost, stages: []scalarStage{
		{node: "generate", module: ModuleThoughtBankGenerate, input: "request", output: "text", inputData: recipe.DataText, outData: recipe.DataText, session: recipe.SessionCapacity},
	}},
	recipe.TaskForecast: {placement: recipe.PlacementHost, stages: []scalarStage{
		{node: "forecast", module: ModuleForecastSeries, input: "series", output: "forecast", inputData: recipe.DataTensor, outData: recipe.DataTensor, session: recipe.SessionCapacity},
	}},
	recipe.TaskTabular: {placement: recipe.PlacementHost, stages: []scalarStage{
		{node: "tabular", module: ModuleTabularPredict, input: "table", output: "predictions", inputData: recipe.DataTensor, outData: recipe.DataTensor, session: recipe.SessionCapacity},
	}},
	recipe.TaskSeq2Seq: {placement: recipe.PlacementHost, stages: []scalarStage{
		{node: "encode", module: ModuleSeq2SeqEncode, input: "source", output: "memory", inputData: recipe.DataText, outData: recipe.DataTensor, session: recipe.SessionCapacity},
		{node: "prepare", module: ModuleSeq2SeqPrepare, input: "memory", output: "session", inputData: recipe.DataTensor, outData: recipe.DataSessionPlan},
		{node: "select", module: ModuleSeq2SeqSelect, input: "session", output: "text", inputData: recipe.DataSessionPlan, outData: recipe.DataText},
	}},
	recipe.TaskSpeech: {placement: recipe.PlacementHost, stages: []scalarStage{
		{node: "tokenize", module: ModuleSpeechTokenize, input: "text", output: "tokens", inputData: recipe.DataText, outData: recipe.DataTokens},
		// The synthesizer is the model-resident component: without a
		// declared session lifetime the component session plan is empty
		// and every speech verify refuses before execution.
		{node: "generate", module: ModuleSpeechGenerate, input: "tokens", output: "latents", inputData: recipe.DataTokens, outData: recipe.DataTensor, session: recipe.SessionCapacity},
		{node: "decode", module: ModuleSpeechDecode, input: "latents", output: "audio", inputData: recipe.DataTensor, outData: recipe.DataAudio},
	}},
	// The detector's classifier stays loaded across requests as the
	// recognizer does; each request brings its own boundary policy.
	recipe.TaskActivityDetection: {placement: recipe.PlacementHost, stages: []scalarStage{
		{node: "detect", module: ModuleDetectActivity, input: "audio", output: "segments", inputData: recipe.DataAudio, outData: recipe.DataActivitySegments, session: recipe.SessionCapacity},
	}},
	// The encoder stays loaded across requests; each request brings one image.
	recipe.TaskImageEmbedding: {placement: recipe.PlacementHost, stages: []scalarStage{
		{node: "embed", module: ModuleEmbedImage, input: "image", output: "embedding", inputData: recipe.DataImage, outData: recipe.DataEmbeddings, session: recipe.SessionCapacity},
	}},
	// The autoencoder's two halves stay on the device across requests; each
	// request brings one picture of its own size.
	recipe.TaskReconstruction: {placement: recipe.PlacementHybrid, stages: []scalarStage{
		{node: "reconstruct", module: ModuleReconstructImage, input: "image", output: "reconstruction", inputData: recipe.DataImage, outData: recipe.DataImage, session: recipe.SessionCapacity},
	}},
}

var latentImageCapability = linearCapability{placement: recipe.PlacementHybrid, stages: []scalarStage{
	{node: "prepare", module: ModuleLatentImagePrepare, input: "condition", output: "session", inputData: recipe.DataPromptConditioning, outData: recipe.DataSessionPlan, session: recipe.SessionCapacity},
	{node: "integrate", module: ModuleLatentImageIntegrate, input: "session", output: "features", inputData: recipe.DataSessionPlan, outData: recipe.DataTensor},
	{node: "decode", module: ModuleLatentImageDecode, input: "features", output: "image", inputData: recipe.DataTensor, outData: recipe.DataImage},
}}

var oscillatorImageCapability = linearCapability{placement: recipe.PlacementHost, stages: []scalarStage{
	{node: "prepare", module: ModuleOscillatorImagePrepare, input: "condition", output: "session", inputData: recipe.DataClassConditioning, outData: recipe.DataSessionPlan, session: recipe.SessionCapacity},
	{node: "integrate", module: ModuleOscillatorImageIntegrate, input: "session", output: "features", inputData: recipe.DataSessionPlan, outData: recipe.DataTensor},
	{node: "decode", module: ModuleOscillatorImageDecode, input: "features", output: "image", inputData: recipe.DataTensor, outData: recipe.DataImage},
}}

var diffusionImageCapability = linearCapability{placement: recipe.PlacementHost, stages: []scalarStage{
	{node: "prepare", module: ModuleDiffusionImagePrepare, input: "condition", output: "session", inputData: recipe.DataImageTensor, outData: recipe.DataSessionPlan, session: recipe.SessionCapacity},
	{node: "integrate", module: ModuleDiffusionImageIntegrate, input: "session", output: "features", inputData: recipe.DataSessionPlan, outData: recipe.DataTensor},
	{node: "decode", module: ModuleDiffusionImageDecode, input: "features", output: "image", inputData: recipe.DataTensor, outData: recipe.DataImage},
}}

// The planner carries the original text alongside the 5 Hz codes. Each
// stage owns its component session even when the composite is only staged.
var aceStepCapability = linearCapability{placement: recipe.PlacementHybrid, stages: []scalarStage{
	{node: "plan", module: ModuleACEStepPlan, input: "condition", output: "plan", inputData: recipe.DataText, outData: recipe.DataPromptConditioning, session: recipe.SessionCapacity},
	{node: "encode", module: ModuleACEStepEncode, input: "plan", output: "conditioning", inputData: recipe.DataPromptConditioning, outData: recipe.DataTensor, session: recipe.SessionCapacity},
	{node: "denoise", module: ModuleACEStepDenoise, input: "conditioning", output: "latent", inputData: recipe.DataTensor, outData: recipe.DataAudioTensor, session: recipe.SessionCapacity},
	{node: "decode", module: ModuleACEStepDecode, input: "latent", output: "audio", inputData: recipe.DataAudioTensor, outData: recipe.DataGeneratedAudio, session: recipe.SessionCapacity},
}}

var oscillatorVideoCapability = linearCapability{placement: recipe.PlacementHost, stages: []scalarStage{
	// The oscillator model is the resident component; without a declared
	// session lifetime the component session plan compiles empty and
	// every verify refuses -- the same defect the scalar tasks carried.
	{node: "prepare", module: ModuleOscillatorVideoPrepare, input: "condition", output: "session", inputData: recipe.DataClassConditioning, outData: recipe.DataSessionPlan, session: recipe.SessionCapacity},
	{node: "integrate", module: ModuleOscillatorVideoIntegrate, input: "session", output: "features", inputData: recipe.DataSessionPlan, outData: recipe.DataVideoTensor},
	{node: "decode", module: ModuleOscillatorVideoDecode, input: "features", output: "video", inputData: recipe.DataVideoTensor, outData: recipe.DataVideo},
}}

var routedImageCapability = linearCapability{placement: recipe.PlacementHybrid, stages: []scalarStage{
	{node: "prepare", module: ModuleRoutedImagePrepare, input: "condition", output: "session", inputData: recipe.DataPromptConditioning, outData: recipe.DataSessionPlan, session: recipe.SessionCapacity},
	{node: "integrate", module: ModuleRoutedImageIntegrate, input: "session", output: "features", inputData: recipe.DataSessionPlan, outData: recipe.DataTensor},
	{node: "decode", module: ModuleRoutedImageDecode, input: "features", output: "image", inputData: recipe.DataTensor, outData: recipe.DataImage},
}}

var raeImageCapability = linearCapability{placement: recipe.PlacementHost, stages: []scalarStage{
	{node: "prepare", module: ModuleRAEImagePrepare, input: "condition", output: "session", inputData: recipe.DataClassConditioning, outData: recipe.DataSessionPlan, session: recipe.SessionCapacity},
	{node: "integrate", module: ModuleRAEImageIntegrate, input: "session", output: "features", inputData: recipe.DataSessionPlan, outData: recipe.DataTensor},
	{node: "decode", module: ModuleRAEImageDecode, input: "features", output: "image", inputData: recipe.DataTensor, outData: recipe.DataImage},
}}

var latentVideoCapability = linearCapability{placement: recipe.PlacementHybrid, stages: []scalarStage{
	{node: "prepare", module: ModuleLatentVideoPrepare, input: "condition", output: "session", inputData: recipe.DataPromptConditioning, outData: recipe.DataSessionPlan, session: recipe.SessionCapacity},
	{node: "integrate", module: ModuleLatentVideoIntegrate, input: "session", output: "features", inputData: recipe.DataSessionPlan, outData: recipe.DataVideoTensor},
	{node: "decode", module: ModuleLatentVideoDecode, input: "features", output: "video", inputData: recipe.DataVideoTensor, outData: recipe.DataVideo},
}}

// representationReconstructionCapability is the reconstruction task on the
// host: a representation autoencoder's encoder and decoder both run there.
var representationReconstructionCapability = linearCapability{placement: recipe.PlacementHost, stages: []scalarStage{
	{node: "reconstruct", module: ModuleReconstructRepresentation, input: "image", output: "reconstruction", inputData: recipe.DataImage, outData: recipe.DataImage, session: recipe.SessionCapacity},
}}

// codecSpeechCapability is the speech task on the card: its language model stays loaded across requests.
var codecSpeechCapability = linearCapability{placement: recipe.PlacementHybrid, stages: []scalarStage{
	{node: "speak", module: ModuleCodecSpeechSpeak, input: "text", output: "codes", inputData: recipe.DataText, outData: recipe.DataTokens, session: recipe.SessionCapacity},
	{node: "decode", module: ModuleCodecSpeechDecode, input: "codes", output: "audio", inputData: recipe.DataTokens, outData: recipe.DataAudio},
}}

// CodecSpeechDefinition returns the topology of speech whose language model draws an audio codec's codes.
func CodecSpeechDefinition(modelID artifact.ID) (recipe.Definition, error) {
	return codecSpeechCapability.definition(recipe.TaskSpeech, modelID)
}

// RepresentationReconstructionDefinition returns the host topology a
// representation autoencoder's round trip executes on.
func RepresentationReconstructionDefinition(modelID artifact.ID) (recipe.Definition, error) {
	return representationReconstructionCapability.definition(recipe.TaskReconstruction, modelID)
}

// CapabilityDefinition returns task-indexed executable topology.
func CapabilityDefinition(task recipe.Task, modelID artifact.ID) (recipe.Definition, error) {
	if task == recipe.TaskVQA {
		return vqaDefinition(modelID)
	}
	capability, ok := linearCapabilities[task]
	if !ok {
		return recipe.Definition{}, fmt.Errorf("model recipe: unsupported capability task %q", task)
	}
	return capability.definition(task, modelID)
}

// AdaptedSpeechDefinition binds a trained surface to the canonical frozen speech base without activation.
func AdaptedSpeechDefinition(base recipe.Definition, checkpoint artifact.ID) (recipe.Definition, error) {
	if err := base.ValidateIdentity(); err != nil {
		return recipe.Definition{}, err
	}
	expected, err := CapabilityDefinition(recipe.TaskSpeech, base.Model)
	if err != nil || expected.ID != base.ID || checkpoint.Kind() != artifact.KindCheckpoint {
		return recipe.Definition{}, errors.Join(err, errors.New("adapted speech: canonical base and checkpoint required"))
	}
	return linearCapabilities[recipe.TaskSpeech].definition(recipe.TaskSpeech, base.Model,
		recipe.Dependency{Role: recipe.DependencyCheckpoint, Artifact: checkpoint})
}

// PackedVideoDefinition binds the video stages and their auxiliary weights for host intake.
// The audio decoder follows the three stage models. The LoRA is the primary adapter.
// A silent recipe omits slot four and retains the primary adapter.
func PackedVideoDefinition(modelID artifact.ID, bindings []ComponentBinding, profile, audioVAE, lora artifact.ID) (recipe.Definition, error) {
	if len(bindings) != len(latentVideoCapability.stages) {
		return recipe.Definition{}, errors.New("model recipe: packed video requires all stage models")
	}
	deps := []recipe.Dependency{{Role: recipe.DependencyProfile, Artifact: profile}, {Role: recipe.DependencyAdapter, Artifact: lora}}
	if audioVAE != (artifact.ID{}) {
		deps = append(deps, recipe.Dependency{Role: recipe.DependencyModel, Slot: uint32(len(bindings) + 1), Artifact: audioVAE})
	}
	return latentVideoCapability.componentDefinition(recipe.TaskVideoGen, modelID, bindings, deps...)
}

// ReferenceVideoEditDefinition returns a prompt and source-video conditioned graph.
func ReferenceVideoEditDefinition(modelID, profileID artifact.ID) (recipe.Definition, error) {
	prepare := recipe.Node{ID: "prepare", Module: ModuleReferenceVideoPrepare, Placement: recipe.PlacementHybrid, Session: recipe.SessionCapacity}
	integrate := recipe.Node{ID: "integrate", Module: ModuleReferenceVideoIntegrate, Placement: recipe.PlacementHybrid}
	decode := recipe.Node{ID: "decode", Module: ModuleReferenceVideoDecode, Placement: recipe.PlacementHybrid}
	return recipe.NewDefinitionWithDependencies(
		recipe.TaskVideoGen,
		[]recipe.Dependency{
			{Role: recipe.DependencyModel, Artifact: modelID},
			{Role: recipe.DependencyProfile, Artifact: profileID},
		},
		[]recipe.Node{prepare, integrate, decode},
		[]recipe.Edge{
			{From: recipe.Endpoint{Node: prepare.ID, Port: "session"}, To: recipe.Endpoint{Node: integrate.ID, Port: "session"}},
			{From: recipe.Endpoint{Node: integrate.ID, Port: "features"}, To: recipe.Endpoint{Node: decode.ID, Port: "features"}},
		},
		[]recipe.Input{
			{Name: "condition", Data: recipe.DataPromptConditioning, Target: recipe.Endpoint{Node: prepare.ID, Port: "condition"}},
			{Name: "source", Data: recipe.DataVideo, Target: recipe.Endpoint{Node: prepare.ID, Port: "source"}},
		},
		[]recipe.Output{{Name: "video", Data: recipe.DataVideo, Source: recipe.Endpoint{Node: decode.ID, Port: "video"}}},
	)
}

func vqaDefinition(modelID artifact.ID) (recipe.Definition, error) {
	prepare := recipe.Node{ID: "prepare", Module: ModuleVQAPrepare, Placement: recipe.PlacementHost}
	generate := recipe.Node{ID: "generate", Module: ModuleVQAGenerate, Placement: recipe.PlacementDevice, Session: recipe.SessionRequest}
	return recipe.NewDefinitionWithDependencies(
		recipe.TaskVQA,
		[]recipe.Dependency{{Role: recipe.DependencyModel, Artifact: modelID}},
		[]recipe.Node{prepare, generate},
		[]recipe.Edge{{
			From: recipe.Endpoint{Node: prepare.ID, Port: "session"},
			To:   recipe.Endpoint{Node: generate.ID, Port: "session"},
		}},
		[]recipe.Input{
			{
				Name: "image", Data: recipe.DataImage,
				Target: recipe.Endpoint{Node: prepare.ID, Port: "image"},
			},
			{
				Name: "question", Data: recipe.DataText,
				Target: recipe.Endpoint{Node: prepare.ID, Port: "question"},
			},
		},
		[]recipe.Output{{
			Name: "answer", Data: recipe.DataText,
			Source: recipe.Endpoint{Node: generate.ID, Port: "answer"},
		}},
	)
}

func inference(
	dependencies []recipe.Dependency,
	placement recipe.Placement,
	session DecodeSessionPolicy,
	residency recipe.ResidencyPolicy,
) (recipe.Definition, error) {
	if err := validateResidencyPlacement(residency, placement); err != nil {
		return recipe.Definition{}, err
	}
	compile := recipe.Node{
		ID: "compile", Module: ModuleCompileModelPlan, Placement: placement, Residency: residency,
	}
	decode := recipe.Node{
		ID: "decode", Module: ModuleCompileDecodePlan, Placement: placement, Session: session,
	}
	forward := recipe.Node{ID: "forward", Module: ModuleForwardTokens, Placement: placement}
	return recipe.NewDefinitionWithDependencies(
		recipe.TaskInference,
		dependencies,
		[]recipe.Node{compile, decode, forward},
		[]recipe.Edge{
			{
				From: recipe.Endpoint{Node: compile.ID, Port: "plan"},
				To:   recipe.Endpoint{Node: decode.ID, Port: "plan"},
			},
			{
				From: recipe.Endpoint{Node: compile.ID, Port: "plan"},
				To:   recipe.Endpoint{Node: forward.ID, Port: "plan"},
			},
			{
				From: recipe.Endpoint{Node: decode.ID, Port: "session"},
				To:   recipe.Endpoint{Node: forward.ID, Port: "session"},
			},
		},
		[]recipe.Input{{
			Name: "tokens", Data: recipe.DataTokens,
			Target: recipe.Endpoint{Node: forward.ID, Port: "tokens"},
		}},
		[]recipe.Output{{
			Name: "logits", Data: recipe.DataLogits,
			Source: recipe.Endpoint{Node: forward.ID, Port: "logits"},
		}},
	)
}

// CompileCapability resolves an executable non-inference model program.
func CompileCapability(definition recipe.Definition) (recipe.Program, error) {
	if definition.Task == recipe.TaskInference {
		return recipe.Program{}, fmt.Errorf("model recipe: unsupported runtime task %q", definition.Task)
	}
	return compileRecipe(definition)
}

// compileRecipe compiles a recipe of any task against the catalog that holds its modules, definitionCatalog.
func compileRecipe(definition recipe.Definition) (recipe.Program, error) {
	return recipe.CompileProgram(definition, definitionCatalog(definition))
}

// definitionCatalog chooses the modules for compilation and validation.
// State adapters and representation bridges project through model modules.
func definitionCatalog(definition recipe.Definition) *recipe.Catalog {
	if definition.Task == recipe.TaskInference {
		return inferenceCatalog()
	}
	modelProjection := slices.ContainsFunc(definition.Nodes, func(node recipe.Node) bool {
		return node.Module == ModuleCaptureRepresentation || node.Module == moduleStateAdapter
	})
	if !modelProjection && (definition.Task == recipe.TaskProjection || definition.Task == recipe.TaskTraining) {
		return workflowrecipe.Catalog()
	}
	return catalog()
}

// inferencePathComplete says a recipe holds the stages an inference program runs, which needs no model file to tell.
func inferencePathComplete(definition recipe.Definition) error {
	foundCompile, foundDecode, foundForward := false, false, false
	for _, node := range definition.Nodes {
		foundCompile = foundCompile || node.Module == ModuleCompileModelPlan
		foundDecode = foundDecode || node.Module == ModuleCompileDecodePlan
		foundForward = foundForward || node.Module == ModuleForwardTokens
	}
	if !foundCompile || !foundDecode || !foundForward {
		return errors.New("model recipe: inference path is incomplete")
	}
	return nil
}

func compileDefinition(
	definition recipe.Definition,
	compileModel func() (model.ModelPlan, error),
) (Plan, error) {
	if err := definition.Validate(definitionCatalog(definition)); err != nil {
		return Plan{}, err
	}
	if definition.Task != recipe.TaskInference {
		return Plan{}, fmt.Errorf("model recipe: unsupported task %q", definition.Task)
	}
	if err := inferencePathComplete(definition); err != nil {
		return Plan{}, err
	}
	modelPlan, err := compileModel()
	if err != nil {
		return Plan{}, err
	}
	decode, residency, err := compileRuntimePolicies(
		definition.Nodes, modelPlan, programIdentity(definition).Placement,
	)
	if err != nil {
		return Plan{}, err
	}
	return compilePlan(definition, definition.Nodes, modelPlan, decode, residency), nil
}

func compilePlan(
	definition recipe.Definition,
	nodes []recipe.Node,
	modelPlan model.ModelPlan,
	decode DecodePlan,
	residency recipe.ResidencyPolicy,
) Plan {
	return Plan{
		Identity: programIdentity(definition), Recipe: definition,
		Model: modelPlan, Decode: decode, Residency: residency,
		Nodes: append([]recipe.Node(nil), nodes...),
	}
}

func compileRuntimePolicies(
	nodes []recipe.Node,
	modelPlan model.ModelPlan,
	placement recipe.Placement,
) (DecodePlan, recipe.ResidencyPolicy, error) {
	var session DecodeSessionPolicy
	var residency recipe.ResidencyPolicy
	for _, node := range nodes {
		if node.Session != "" {
			if node.Module != ModuleCompileDecodePlan || session != "" {
				return DecodePlan{}, "", errors.New("model recipe: misplaced or duplicate session policy")
			}
			session = node.Session
		}
		if node.Residency != "" {
			if node.Module != ModuleCompileModelPlan || residency != "" {
				return DecodePlan{}, "", errors.New("model recipe: misplaced or duplicate residency policy")
			}
			residency = node.Residency
		}
	}
	if session == "" || residency == "" {
		return DecodePlan{}, "", errors.New("model recipe: runtime policy is incomplete")
	}
	if session == DecodeSessionCapacity && !modelPlan.SupportsCapacityCache() {
		return DecodePlan{}, "", errors.New("model recipe: capacity session is incompatible with model plan")
	}
	if err := validateResidencyPlacement(residency, placement); err != nil {
		return DecodePlan{}, "", err
	}
	return DecodePlan{Session: session}, residency, nil
}

func validateResidencyPlacement(policy recipe.ResidencyPolicy, placement recipe.Placement) error {
	if policy == "" || !policy.Valid() {
		return errors.New("model recipe: residency policy is invalid")
	}
	if placement == recipe.PlacementDevice &&
		(policy == recipe.ResidencyStream || policy == recipe.ResidencyHostCache ||
			policy == recipe.ResidencyHybridNative || policy == recipe.ResidencyHostReference) {
		return errors.New("model recipe: residency policy is incompatible with device placement")
	}
	if placement == recipe.PlacementHost && policy != recipe.ResidencyHostReference && policy != recipe.ResidencyHostCache {
		return errors.New("model recipe: residency policy is incompatible with host placement")
	}
	return nil
}

func programIdentity(definition recipe.Definition) ProgramIdentity {
	identity := ProgramIdentity{
		Model: definition.Model, Recipe: definition.ID, RecipeVersion: definition.Version,
		Runtime: RuntimeInference,
	}
	identity.Profile, _ = definition.PrimaryDependency(recipe.DependencyProfile)
	identity.Definition, _ = definition.PrimaryDependency(recipe.DependencyDefinition)
	for _, node := range definition.Nodes {
		if node.Module == ModuleCompileModelPlan {
			identity.Residency = node.Residency
		}
		if node.Module == ModuleForwardTokens {
			identity.Placement = node.Placement
			break
		}
	}
	return identity
}

func validateProgramIdentity(definition recipe.Definition, identity ProgramIdentity) error {
	if err := definition.Validate(definitionCatalog(definition)); err != nil {
		return err
	}
	want := programIdentity(definition)
	if identity != want || identity.Model.Kind() != artifact.KindModel ||
		identity.Profile.Kind() != artifact.KindProfile ||
		identity.Definition.Kind() != artifact.KindModelDefinition ||
		identity.Recipe.Kind() != artifact.KindRecipe ||
		identity.Runtime != RuntimeInference || identity.Placement == "" || identity.Residency == "" {
		return errors.New("model recipe: serving program identity is incomplete")
	}
	for _, node := range definition.Nodes {
		if node.Placement != identity.Placement {
			return errors.New("model recipe: serving program has mixed placement")
		}
	}
	return nil
}

// ValidateServing validates a complete identity-bound inference program.
func (p Plan) ValidateServing() error {
	if err := validateProgramIdentity(p.Recipe, p.Identity); err != nil {
		return err
	}
	if !p.Model.Compiled() || !p.Model.HasCacheSchemas() {
		return errors.New("model recipe: serving model program is incomplete")
	}
	if !slices.Equal(p.Nodes, p.Recipe.Nodes) {
		return errors.New("model recipe: serving node program differs")
	}
	decode, residency, err := compileRuntimePolicies(p.Nodes, p.Model, p.Identity.Placement)
	if err != nil || decode != p.Decode || residency != p.Residency || residency != p.Identity.Residency {
		return errors.Join(err, errors.New("model recipe: serving runtime program differs"))
	}
	return nil
}

var modelPlacements = []recipe.Placement{recipe.PlacementHost, recipe.PlacementDevice, recipe.PlacementHybrid}

func inferenceModules() []recipe.Module {
	return []recipe.Module{
		{
			ID: ModuleCompileModelPlan, Tasks: []recipe.Task{recipe.TaskInference}, Placements: modelPlacements,
			Outputs: []recipe.Port{{Name: "plan", Data: recipe.DataModelPlan, Cardinality: recipe.CardinalityOne}},
		},
		{
			ID: ModuleCompileDecodePlan, Tasks: []recipe.Task{recipe.TaskInference}, Placements: modelPlacements,
			Inputs:  []recipe.Port{{Name: "plan", Data: recipe.DataModelPlan, Cardinality: recipe.CardinalityOne}},
			Outputs: []recipe.Port{{Name: "session", Data: recipe.DataSessionPlan, Cardinality: recipe.CardinalityOne}},
		},
		{
			ID: ModuleForwardTokens, Tasks: []recipe.Task{recipe.TaskInference}, Placements: modelPlacements,
			Inputs: []recipe.Port{
				{Name: "plan", Data: recipe.DataModelPlan, Cardinality: recipe.CardinalityOne},
				{Name: "session", Data: recipe.DataSessionPlan, Cardinality: recipe.CardinalityOne},
				{Name: "tokens", Data: recipe.DataTokens, Cardinality: recipe.CardinalityOne},
			},
			Outputs: []recipe.Port{{Name: "logits", Data: recipe.DataLogits, Cardinality: recipe.CardinalityOne}},
		},
		{
			ID: ModuleRemoteRelay, Tasks: []recipe.Task{recipe.TaskInference},
			Placements: []recipe.Placement{recipe.PlacementHost},
			Inputs:     []recipe.Port{{Name: "prompt", Data: recipe.DataText, Cardinality: recipe.CardinalityOne}},
			Outputs:    []recipe.Port{{Name: "text", Data: recipe.DataText, Cardinality: recipe.CardinalityOne}},
		},
	}
}

func mustCatalog() *recipe.Catalog {
	modules := append(inferenceModules(),
		recipe.Module{
			ID: ModuleCaptureRepresentation, Tasks: []recipe.Task{recipe.TaskProjection}, Placements: modelPlacements,
			Inputs:  []recipe.Port{{Name: "input", Data: recipe.DataTensor, Cardinality: recipe.CardinalityOne}},
			Outputs: []recipe.Port{{Name: "representation", Data: recipe.DataTensor, Cardinality: recipe.CardinalityOne}},
		},
		recipe.Module{
			ID: ModuleInjectRepresentation, Tasks: []recipe.Task{recipe.TaskProjection}, Placements: modelPlacements,
			Inputs:  []recipe.Port{{Name: "representation", Data: recipe.DataTensor, Cardinality: recipe.CardinalityOne}},
			Outputs: []recipe.Port{{Name: "output", Data: recipe.DataTensor, Cardinality: recipe.CardinalityOne}},
		},
		recipe.Module{
			ID: moduleDraftTokens, Tasks: []recipe.Task{recipe.TaskSpeculation}, Placements: []recipe.Placement{recipe.PlacementDevice},
			Inputs:  []recipe.Port{{Name: "tokens", Data: recipe.DataTokens, Cardinality: recipe.CardinalityOne}},
			Outputs: []recipe.Port{{Name: "drafts", Data: recipe.DataTokens, Cardinality: recipe.CardinalityOne}},
		},
	)
	for _, task := range []recipe.Task{
		recipe.TaskGeneration, recipe.TaskForecast, recipe.TaskTabular, recipe.TaskSeq2Seq, recipe.TaskSpeech, recipe.TaskImageEmbedding,
		recipe.TaskReconstruction,
	} {
		modules = append(modules, linearCapabilities[task].modules(task)...)
	}
	modules = append(modules, stateAdapter.modules(recipe.TaskProjection)...)
	modules = append(modules, audioTaskModules()...)
	for _, capability := range []linearCapability{latentImageCapability, oscillatorImageCapability, diffusionImageCapability, routedImageCapability, raeImageCapability} {
		modules = append(modules, capability.modules(recipe.TaskImageGen)...)
	}
	modules = append(modules, representationReconstructionCapability.modules(recipe.TaskReconstruction)...)
	modules = append(modules, codecSpeechCapability.modules(recipe.TaskSpeech)...)
	modules = append(modules, aceStepCapability.modules(recipe.TaskAudioGeneration)...)
	modules = append(modules, oscillatorVideoCapability.modules(recipe.TaskVideoGen)...)
	modules = append(modules, latentVideoCapability.modules(recipe.TaskVideoGen)...)
	modules = append(modules,
		recipe.Module{
			ID: ModuleReferenceVideoPrepare, Tasks: []recipe.Task{recipe.TaskVideoGen}, Placements: []recipe.Placement{recipe.PlacementHybrid},
			Inputs: []recipe.Port{
				{Name: "condition", Data: recipe.DataPromptConditioning, Cardinality: recipe.CardinalityOne},
				{Name: "source", Data: recipe.DataVideo, Cardinality: recipe.CardinalityOne},
			},
			Outputs: []recipe.Port{{Name: "session", Data: recipe.DataSessionPlan, Cardinality: recipe.CardinalityOne}},
		},
		recipe.Module{
			ID: ModuleReferenceVideoIntegrate, Tasks: []recipe.Task{recipe.TaskVideoGen}, Placements: []recipe.Placement{recipe.PlacementHybrid},
			Inputs:  []recipe.Port{{Name: "session", Data: recipe.DataSessionPlan, Cardinality: recipe.CardinalityOne}},
			Outputs: []recipe.Port{{Name: "features", Data: recipe.DataVideoTensor, Cardinality: recipe.CardinalityOne}},
		},
		recipe.Module{
			ID: ModuleReferenceVideoDecode, Tasks: []recipe.Task{recipe.TaskVideoGen}, Placements: []recipe.Placement{recipe.PlacementHybrid},
			Inputs:  []recipe.Port{{Name: "features", Data: recipe.DataVideoTensor, Cardinality: recipe.CardinalityOne}},
			Outputs: []recipe.Port{{Name: "video", Data: recipe.DataVideo, Cardinality: recipe.CardinalityOne}},
		},
	)
	modules = append(modules,
		recipe.Module{
			ID: ModuleVQAPrepare, Tasks: []recipe.Task{recipe.TaskVQA},
			Placements: []recipe.Placement{recipe.PlacementHost},
			Inputs: []recipe.Port{
				{Name: "image", Data: recipe.DataImage, Cardinality: recipe.CardinalityOne},
				{Name: "question", Data: recipe.DataText, Cardinality: recipe.CardinalityOne},
			},
			Outputs: []recipe.Port{{Name: "session", Data: recipe.DataSessionPlan, Cardinality: recipe.CardinalityOne}},
		},
		recipe.Module{
			ID: ModuleVQAGenerate, Tasks: []recipe.Task{recipe.TaskVQA},
			Placements: []recipe.Placement{recipe.PlacementDevice},
			Inputs:     []recipe.Port{{Name: "session", Data: recipe.DataSessionPlan, Cardinality: recipe.CardinalityOne}},
			Outputs:    []recipe.Port{{Name: "answer", Data: recipe.DataText, Cardinality: recipe.CardinalityOne}},
		},
	)
	return checkedCatalog(modules)
}

func checkedCatalog(modules []recipe.Module) *recipe.Catalog {
	catalog, err := recipe.NewCatalog(modules...)
	if err != nil {
		panic(err)
	}
	return catalog
}
