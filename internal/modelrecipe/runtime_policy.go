package modelrecipe

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/strictjson"
)

const (
	runtimePolicyVersion uint16 = 2
)

//go:embed runtime_policies.json
var runtimePolicyCatalogJSON []byte

type videoInputPolicy struct {
	FPS       float64 `json:"fps"`
	MaxFrames int     `json:"max_frames"`
}

type interactiveRuntimePolicy struct {
	OutputTokens int              `json:"output_tokens"`
	Sampling     sampling.Policy  `json:"sampling"`
	Video        videoInputPolicy `json:"video"`
	Diffusion    diffusionPolicy  `json:"diffusion"`
}

type diffusionPolicy struct {
	Length      int     `json:"length"`
	Steps       int     `json:"steps"`
	Algorithm   int     `json:"algorithm"`
	Temperature float32 `json:"temperature"`
	TopK        int     `json:"top_k"`
	TopP        float32 `json:"top_p"`
}

type requestLimitPolicy struct {
	StopSequences           int `json:"stop_sequences"`
	ResponseFields          int `json:"response_fields"`
	ResponseFieldBytes      int `json:"response_field_bytes"`
	ResponseFieldComponents int `json:"response_field_components"`
}

type servingRuntimePolicy struct {
	ModelID            string          `json:"model_id"`
	OutputTokens       int             `json:"output_tokens"`
	MaxTokens          int             `json:"max_tokens"`
	MaxConcurrent      int             `json:"max_concurrent"`
	PromptCacheEntries int             `json:"prompt_cache_entries"`
	MaxEmbeddingInputs int             `json:"max_embedding_inputs"`
	StoredResponses    int             `json:"stored_responses"`
	ResponseStoreBytes int             `json:"response_store_bytes"`
	Sampling           sampling.Policy `json:"sampling"`
	// ThinkingOff is the sampling a request with thinking off is served, where the model declares a set for that mode
	// apart; none where Sampling serves both modes.
	ThinkingOff *sampling.Policy   `json:"thinking_off_sampling,omitempty"`
	Video       videoInputPolicy   `json:"video"`
	Limits      requestLimitPolicy `json:"limits"`
}

// RuntimePolicy binds request defaults to supported recipe tasks.
type RuntimePolicy struct {
	ID          artifact.ID              `json:"-"`
	Version     uint16                   `json:"version"`
	Tasks       []recipe.Task            `json:"tasks"`
	Interactive interactiveRuntimePolicy `json:"interactive"`
	Serving     servingRuntimePolicy     `json:"serving"`
}

var runtimePolicyCodec = sync.OnceValue(func() artifact.DocumentCodec[RuntimePolicy] {
	return artifact.DocumentCodec[RuntimePolicy]{
		Name: "runtime policy",
		Contract: artifact.DocumentContract{
			Kind:      artifact.KindProfile,
			MediaType: "application/vnd.overgo.runtime-policy+json", Schema: "overgo/runtime-policy/v2",
		},
		Decode:       func(data []byte, value *RuntimePolicy) error { return strictjson.DecodeBytes(data, value) },
		Encode:       func(value RuntimePolicy) ([]byte, error) { return json.Marshal(value) },
		Canonicalize: canonicalizeRuntimePolicy,
		Clone:        artifact.DeepCopy[RuntimePolicy](),
		Identity:     func(value RuntimePolicy) artifact.ID { return value.ID },
		SetIdentity:  func(value *RuntimePolicy, id artifact.ID) { value.ID = id },
	}
})

// These measurements select packed greedy repair panels only. Keep them
// outside the shared task defaults so a new width changes no serving policy
// or frozen worker identity.
//
//go:embed repair_panel_widths.json
var repairPanelWidthsJSON []byte

type repairPanelWidth struct {
	Model       artifact.ID `json:"model"`
	Recipe      artifact.ID `json:"recipe"`
	Policy      artifact.ID `json:"policy"`
	Environment artifact.ID `json:"environment"`
	Width       int         `json:"width"`
}

// RepairPanelWidth defaults to sequential unless this exact worker and
// environment won the development comparison against sequential execution.
func (p RuntimePolicy) RepairPanelWidth(worker ProgramIdentity, environment artifact.ID) (int, error) {
	var entries []repairPanelWidth
	if err := strictjson.DecodeBytes(repairPanelWidthsJSON, &entries); err != nil {
		return 0, fmt.Errorf("model recipe: decode repair panel widths: %w", err)
	}
	width := 1
	for _, entry := range entries {
		if entry.Width < 2 || entry.Model.Kind() != artifact.KindModel || entry.Recipe.Kind() != artifact.KindRecipe ||
			entry.Policy.Kind() != artifact.KindProfile || entry.Environment.Kind() != artifact.KindEvidence {
			return 0, errors.New("model recipe: invalid repair panel measurement")
		}
		if worker.Model == entry.Model && worker.Recipe == entry.Recipe && entry.Policy == p.ID && entry.Environment == environment {
			if width != 1 {
				return 0, errors.New("model recipe: ambiguous repair panel width")
			}
			width = entry.Width
		}
	}
	return width, nil
}

// CatalogRuntimePolicy returns the shared policy for a recipe task.
func CatalogRuntimePolicy(task recipe.Task) (RuntimePolicy, bool, error) {
	var catalog []RuntimePolicy
	if err := strictjson.DecodeBytes(runtimePolicyCatalogJSON, &catalog); err != nil {
		return RuntimePolicy{}, false, fmt.Errorf("model recipe: decode runtime policy catalog: %w", err)
	}
	for _, declared := range catalog {
		policy, err := runtimePolicyCodec().New(declared)
		if err != nil {
			return RuntimePolicy{}, false, err
		}
		if slices.Contains(policy.Tasks, task) {
			return policy, true, nil
		}
	}
	return RuntimePolicy{}, false, nil
}

func runtimePolicyAlias(definition artifact.ID) string {
	return "runtime-policy/v2/" + definition.String()
}

func runtimePolicyBinding(definition recipe.Definition) (artifact.Content, artifact.AliasBinding, bool, error) {
	policy, found, err := CatalogRuntimePolicy(definition.Task)
	if err != nil || !found {
		return artifact.Content{}, artifact.AliasBinding{}, false, err
	}
	content, err := runtimePolicyCodec().Content(policy)
	if err != nil {
		return artifact.Content{}, artifact.AliasBinding{}, false, err
	}
	return content, artifact.AliasBinding{Name: runtimePolicyAlias(definition.ID), Target: policy.ID}, true, nil
}

// runtimePolicyMove records why a recipe left the policy it held for the catalog's.
type runtimePolicyMove struct {
	Version uint16      `json:"version"`
	ID      artifact.ID `json:"-"`
	Recipe  artifact.ID `json:"recipe"`
	From    artifact.ID `json:"from"`
	To      artifact.ID `json:"to"`
	Reason  string      `json:"reason"`
}

var runtimePolicyMoveCodec = sync.OnceValue(func() artifact.DocumentCodec[runtimePolicyMove] {
	return artifact.JSONDocumentCodec(
		"runtime policy move", artifact.KindEvidence,
		"application/vnd.overgo.runtime-policy-move+json", "overgo/runtime-policy-move/v1",
		func(move *runtimePolicyMove) error {
			if move == nil || !move.Recipe.Valid() || !move.From.Valid() || !move.To.Valid() || strings.TrimSpace(move.Reason) == "" {
				return errors.New("model recipe: invalid runtime policy move")
			}
			return nil
		},
		func(move runtimePolicyMove) artifact.ID { return move.ID },
		func(move *runtimePolicyMove, id artifact.ID) { move.ID = id },
	)
})

// MoveRuntimePolicy takes a recipe to the policy the catalog selects for its task and records why, which is how a catalog
// edit reaches a recipe already published. It needs a reason only when it moves one: a recipe that holds that policy, or
// none, is bound as EnsureRuntimePolicy binds it.
func MoveRuntimePolicy(ctx context.Context, store artifact.Repository, definition recipe.Definition, reason string) error {
	content, binding, found, err := runtimePolicyBinding(definition)
	if err != nil || !found {
		return err
	}
	current, bound, err := artifact.ResolveAlias(ctx, store, binding.Name)
	if err != nil || bound && current == binding.Target {
		return err
	}
	if !bound {
		return EnsureRuntimePolicy(ctx, store, definition)
	}
	move, err := runtimePolicyMoveCodec().NewInitial(runtimePolicyMove{Recipe: definition.ID, From: current, To: binding.Target, Reason: reason})
	if err != nil {
		return err
	}
	record, err := runtimePolicyMoveCodec().Content(move)
	if err != nil {
		return err
	}
	binding.Previous = &current
	batch, err := artifact.NewDocumentBatch("runtime-policy/move/"+move.ID.String(), []artifact.Content{content, record}, nil, []artifact.AliasBinding{binding})
	if err != nil {
		return err
	}
	_, err = artifact.Publish(ctx, store, batch)
	return err
}

// EnsureRuntimePolicy binds the policy the catalog selects to a recipe that has none. A bound policy stays: a verification
// of the recipe read it and serving reads it, so an edit of the catalog refuses nothing already published.
func EnsureRuntimePolicy(ctx context.Context, store artifact.Repository, definition recipe.Definition) error {
	content, binding, found, err := runtimePolicyBinding(definition)
	if err != nil || !found {
		return err
	}
	if _, bound, err := artifact.ResolveAlias(ctx, store, binding.Name); err != nil || bound {
		return err
	}
	batch, err := artifact.NewDocumentBatch(
		"runtime-policy/ensure/"+definition.ID.String(), []artifact.Content{content}, nil, []artifact.AliasBinding{binding},
	)
	if err != nil {
		return err
	}
	_, err = artifact.Publish(ctx, store, batch)
	return err
}

// ResolveRuntimePolicy loads the policy bound to a recipe, or the catalog's for its task where none can be read: a recipe
// runs on the shared defaults until one is bound.
func ResolveRuntimePolicy(ctx context.Context, store artifact.Reader, definition recipe.Definition) (RuntimePolicy, error) {
	policy, err := BoundRuntimePolicy(ctx, store, definition)
	if err == nil {
		return policy, nil
	}
	if err := ctx.Err(); err != nil {
		return RuntimePolicy{}, err
	}
	catalog, supported, err := CatalogRuntimePolicy(definition.Task)
	if err != nil {
		return RuntimePolicy{}, err
	}
	if !supported {
		return RuntimePolicy{}, fmt.Errorf("model recipe: no runtime policy covers task %q", definition.Task)
	}
	return catalog, nil
}

// BoundRuntimePolicy loads the exact policy bound to a recipe, which a measurement of it holds to.
func BoundRuntimePolicy(ctx context.Context, store artifact.Reader, definition recipe.Definition) (RuntimePolicy, error) {
	policy, found, err := runtimePolicyCodec().Resolve(ctx, store, runtimePolicyAlias(definition.ID))
	if err != nil || !found {
		return RuntimePolicy{}, errors.Join(errors.New("model recipe: active recipe has no runtime policy"), err)
	}
	if !slices.Contains(policy.Tasks, definition.Task) {
		return RuntimePolicy{}, errors.New("model recipe: runtime policy does not admit recipe task")
	}
	return policy, nil
}

// ValidateIdentity checks policy content and identity.
func (policy RuntimePolicy) ValidateIdentity() error {
	return runtimePolicyCodec().ValidateIdentity(policy)
}

// Content returns the exact effective policy, including declared overrides,
// for atomic publication with a run that references it.
func (policy RuntimePolicy) Content() (artifact.Content, error) {
	return runtimePolicyCodec().Content(policy)
}

func canonicalizeRuntimePolicy(policy *RuntimePolicy) error {
	if policy == nil || policy.Version != runtimePolicyVersion || len(policy.Tasks) == 0 {
		return errors.New("model recipe: invalid runtime policy envelope")
	}
	slices.Sort(policy.Tasks)
	policy.Tasks = slices.Compact(policy.Tasks)
	for _, task := range policy.Tasks {
		if !task.Valid() {
			return errors.New("model recipe: runtime policy has invalid task")
		}
	}
	interactive, serving := policy.Interactive, policy.Serving
	if interactive.OutputTokens <= 0 || interactive.Video.FPS <= 0 || interactive.Video.MaxFrames <= 0 ||
		interactive.Diffusion.Length <= 0 || interactive.Diffusion.Steps <= 0 || interactive.Diffusion.Algorithm < 0 ||
		interactive.Diffusion.Temperature < 0 || interactive.Diffusion.TopK < 0 ||
		interactive.Diffusion.TopP <= 0 || interactive.Diffusion.TopP > 1 ||
		serving.ModelID == "" || serving.OutputTokens <= 0 || serving.MaxTokens < serving.OutputTokens || serving.MaxConcurrent <= 0 ||
		serving.PromptCacheEntries <= 0 || serving.MaxEmbeddingInputs <= 0 ||
		serving.StoredResponses <= 0 || serving.ResponseStoreBytes <= 0 ||
		serving.Video.FPS <= 0 || serving.Video.MaxFrames <= 0 ||
		serving.Limits.StopSequences <= 0 || serving.Limits.ResponseFields <= 0 ||
		serving.Limits.ResponseFieldBytes <= 0 || serving.Limits.ResponseFieldComponents <= 0 {
		return errors.New("model recipe: incomplete runtime policy")
	}
	if err := interactive.Sampling.Validate(); err != nil {
		return fmt.Errorf("model recipe: interactive sampling policy: %w", err)
	}
	if err := serving.Sampling.Validate(); err != nil {
		return fmt.Errorf("model recipe: serving sampling policy: %w", err)
	}
	if serving.ThinkingOff != nil {
		if err := serving.ThinkingOff.Validate(); err != nil {
			return fmt.Errorf("model recipe: thinking-off sampling policy: %w", err)
		}
	}
	return nil
}
