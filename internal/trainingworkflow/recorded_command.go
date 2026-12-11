package trainingworkflow

// RecordedCommand is a run of cmd/train as the recipe it verified keeps it (RecipeCommand): a route's, or, where Route
// is empty, one of cmd/train's own flags, the dense workflow's or an objective's. validate re-runs any model's training
// proof from it alone, whatever the model or modality (ProofArgs). Proofs had routed by the objective's kind, and a
// route whose inputs were chosen by hand, as the caption projector's are, could prove no checkpoint it trained
// (vision-bridge-9b, 2026-12-09).
type RecordedCommand struct {
	Route string   `json:"route,omitzero"`
	Args  []string `json:"args"`
}
