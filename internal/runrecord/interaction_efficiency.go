package runrecord

// InteractionSurface names the system surface a measurement covers.
type InteractionSurface string

// The surfaces the interaction-efficiency and resource-fitness baselines cover; a
// trace on any other surface is refused so surface totals stay
// comparable across campaigns.
const (
	// SurfaceStorage traces OvergoDB session work.
	SurfaceStorage InteractionSurface = "storage"
	// SurfaceAgent traces agent attempt work.
	SurfaceAgent InteractionSurface = "agent"
	// SurfaceTool traces tool invocation work.
	SurfaceTool InteractionSurface = "tool"
	// SurfaceWorkflow traces workflow operation work.
	SurfaceWorkflow InteractionSurface = "workflow"
	// surfacePeer traces peer coordination work.
	surfacePeer InteractionSurface = "peer"
	// SurfaceEvaluation traces evaluation run work.
	SurfaceEvaluation InteractionSurface = "evaluation"
	// surfaceUI traces operator interface work.
	surfaceUI InteractionSurface = "ui"
	// surfaceTraining traces model training work.
	surfaceTraining InteractionSurface = "training"
	// SurfaceServing traces model serving work.
	SurfaceServing InteractionSurface = "serving"
)

var interactionSurfaces = []InteractionSurface{
	SurfaceStorage, SurfaceAgent, SurfaceTool, SurfaceWorkflow,
	surfacePeer, SurfaceEvaluation, surfaceUI,
	surfaceTraining, SurfaceServing,
}

// InteractionWork counts the exact work one traced task performed.
// Counters are exact observations, never estimates: a baseline whose
// counts cannot be reproduced from its task's construction is not
// admissible evidence for an efficiency comparison.
type InteractionWork struct {
	SemanticTransitions uint64 `json:"semantic_transitions,omitzero"`
	Commits             uint64 `json:"commits,omitzero"`
	ArtifactReads       uint64 `json:"artifact_reads,omitzero"`
	BlobReads           uint64 `json:"blob_reads,omitzero"`
	ScannedFacts        uint64 `json:"scanned_facts,omitzero"`
	ReturnedFacts       uint64 `json:"returned_facts,omitzero"`
	Bytes               uint64 `json:"bytes,omitzero"`
	Wakeups             uint64 `json:"wakeups,omitzero"`
	Failures            uint64 `json:"failures,omitzero"`
	Retries             uint64 `json:"retries,omitzero"`
	ModelTurns          uint64 `json:"model_turns,omitzero"`
	ContextBytes        uint64 `json:"context_bytes,omitzero"`
	RepeatedContextIDs  uint64 `json:"repeated_context_ids,omitzero"`
	ToolCalls           uint64 `json:"tool_calls,omitzero"`
	Waits               uint64 `json:"waits,omitzero"`
	CopiedBytes         uint64 `json:"copied_bytes,omitzero"`
	Allocations         uint64 `json:"allocations,omitzero"`
	WallNS              uint64 `json:"wall_ns,omitzero"`
	ResourcePeakBytes   uint64 `json:"resource_peak_bytes,omitzero"`
}
