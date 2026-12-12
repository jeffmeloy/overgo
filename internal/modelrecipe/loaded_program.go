package modelrecipe

import (
	"context"
	"errors"
	"reflect"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
)

// LoadedProgram defines sealed verified GGUF ownership.
type LoadedProgram struct {
	state *loadedProgramState
}

type loadedProgramState struct {
	File      *gguf.File
	Path      string
	Spec      model.Spec
	Weights   model.Weights
	Inventory modelartifact.Inventory
	State     ModelState
	Derived   *Derivation
	Program   Plan
	Policy    RuntimePolicy
	// Claims are shard identities taken on trust from a claimer: the bytes
	// have not been hashed, and the program may not serve before they are
	// proved. Empty when every shard was hashed.
	Claims []artifact.ID
	// Hashed is the inventory the resolution proved by hashing every shard, which the open remembers; empty where it
	// claimed any.
	Hashed modelartifact.Inventory
}

// ResolveActiveGGUF compiles the model at path before execution: its active recipe where one stands, else what its own
// file declares, the state it carries saying which; a model directory opens through directory (gguf.OpenThrough).
func ResolveActiveGGUF(
	ctx context.Context,
	store artifact.Reader,
	path string,
	directory gguf.DirectoryOpener,
) (LoadedProgram, error) {
	return ResolveClaimedGGUF(ctx, store, path, directory, nil)
}

// ResolveClaimedGGUF is ResolveActiveGGUF for a file whose identity the
// claimer remembers: shards it claims are not hashed to find the recipe, so
// the program carries their identities as claims, which Take returns and its
// taker must prove before serving. A claimer that claims nothing, or nil,
// hashes every shard and leaves no claims.
func ResolveClaimedGGUF(
	ctx context.Context,
	store artifact.Reader,
	path string,
	directory gguf.DirectoryOpener,
	claimer modelartifact.Claimer,
) (LoadedProgram, error) {
	loaded, err := loadGGUFFacts(ctx, path, directory, claimer)
	if err != nil {
		return LoadedProgram{}, err
	}
	fail := func(cause error) (LoadedProgram, error) {
		return LoadedProgram{}, errors.Join(cause, loaded.Close())
	}
	activation, state, err := ReadModelState(ctx, store, loaded.state.Inventory.Manifest.ID, recipe.TaskInference)
	if err != nil {
		return fail(err)
	}
	loaded.state.State = state
	// A claim is proved by the open, which hashes and comes back here on a mismatch: only bytes hashed can be refused.
	if state.Verification == StateNotVerified && len(loaded.state.Claims) == 0 {
		if err := loaded.refuseReplaced(ctx, store); err != nil {
			return fail(err)
		}
	}
	reads := &observedReader{Reader: store}
	if activation.Definition.ID != (artifact.ID{}) {
		err := loaded.bindActivation(ctx, store, reads, activation)
		switch {
		case reads.failure != nil:
			return fail(reads.failure)
		case err == nil:
			return loaded, nil
		}
		loaded.state.State = ModelState{StateBroken, err.Error()}
	}
	// Nothing the alias names can be bound: the model's own file says what it is.
	if err := loaded.bindDerived(ctx, store); err != nil {
		return fail(err)
	}
	return loaded, nil
}

// bindActivation binds the program of the recipe an activation names, a recipe that stands winning over what its file
// would derive, and one whose evidence is broken still being the recipe chosen for this model. reads is store observed,
// for the reads a failure of which must not pass for a missing record; the declared sampling reads store's typed views.
func (l *LoadedProgram) bindActivation(ctx context.Context, store, reads artifact.Reader, activation Activation) error {
	definition := activation.Definition
	policy, err := ResolveRuntimePolicy(ctx, reads, definition)
	if err != nil {
		return err
	}
	if err := l.declarePolicy(ctx, store, policy); err != nil {
		return err
	}
	definitionID, ok := definition.PrimaryDependency(recipe.DependencyDefinition)
	if !ok {
		return errors.New("model recipe: active recipe has no model definition")
	}
	profile, err := resolveProfileDocumentDependency(ctx, reads, definition, recipe.DependencyProfile)
	if err != nil {
		return err
	}
	resolved, err := resolveModelDefinition(ctx, reads, definitionID, &profile)
	if err != nil {
		return err
	}
	if resolved.Document.Model != l.state.Inventory.Manifest.ID ||
		resolved.Tensors.ID != l.state.Inventory.TensorInventory.ID {
		return errors.New("model recipe: loaded GGUF differs from active model definition")
	}
	if err := l.bindResolved(definition, resolved); err != nil {
		return err
	}
	l.state.Program.Evidence = slices.Clone(activation.Event.Evidence)
	return nil
}

// declarePolicy takes policy as the program's, the model's own declared sampling overlaid on it: its generation config
// or model card as the store records them, else as a directory holds them, else the sampling its file recommends. A
// store without typed document projections cannot hold a declaration, so the files' stands.
func (l *LoadedProgram) declarePolicy(ctx context.Context, store artifact.Reader, policy RuntimePolicy) error {
	declared := fileDeclaredSampling(l.state.File)
	var thinkingOff *modelartifact.GenerationSampling
	if directory := l.state.File.ViewDirectory(); directory != "" {
		_, generation, _, err := modelartifact.ReadModelConfigComponents(directory)
		if err != nil {
			return err
		}
		if generation != nil && generation.Sampling != nil {
			declared, thinkingOff = generation.Sampling, generation.ThinkingOffSampling
		}
	}
	if documents, ok := store.(overgodb.DocumentReader); ok {
		config, found, err := ResolveModelConfig(ctx, documents, l.state.Inventory.Manifest.ID)
		if err != nil {
			return err
		}
		if found && config.Generation != nil && config.Generation.Sampling != nil {
			declared, thinkingOff = config.Generation.Sampling, config.Generation.ThinkingOffSampling
		}
	}
	var err error
	l.state.Policy, err = withDeclaredSampling(policy, declared, thinkingOff)
	return err
}

// ResolveCandidateGGUF verifies one explicit candidate before promotion, under the policy the store binds to it, which is
// the one it will serve. Shards the claimer knows are claimed as ResolveClaimedGGUF claims them: not hashed here, and
// proved by whoever takes the program.
func ResolveCandidateGGUF(
	ctx context.Context,
	store artifact.Reader,
	path string,
	directory gguf.DirectoryOpener,
	definition recipe.Definition,
	resolved ResolvedModelDefinition,
	claimer modelartifact.Claimer,
) (LoadedProgram, error) {
	loaded, err := loadGGUFFacts(ctx, path, directory, claimer)
	if err != nil {
		return LoadedProgram{}, err
	}
	fail := func(cause error) (LoadedProgram, error) {
		return LoadedProgram{}, errors.Join(cause, loaded.Close())
	}
	if definition.Task != recipe.TaskInference || definition.Model != loaded.state.Inventory.Manifest.ID {
		return fail(errors.New("model recipe: candidate does not name the loaded inference model"))
	}
	definitionID, ok := definition.PrimaryDependency(recipe.DependencyDefinition)
	if !ok || definitionID != resolved.Document.ID {
		return fail(errors.New("model recipe: candidate model definition differs"))
	}
	if resolved.Document.Model != loaded.state.Inventory.Manifest.ID ||
		resolved.Tensors.ID != loaded.state.Inventory.TensorInventory.ID {
		return fail(errors.New("model recipe: loaded GGUF differs from candidate model definition"))
	}
	loaded.state.State = ModelState{Verification: StateNotVerified, Reason: "a candidate under verification"}
	if loaded.state.Policy, err = ResolveRuntimePolicy(ctx, store, definition); err != nil {
		return fail(err)
	}
	if err := loaded.bindResolved(definition, resolved); err != nil {
		return fail(err)
	}
	return loaded, nil
}

// Identity returns the compiled authority before transfer.
func (l *LoadedProgram) Identity() (ProgramIdentity, error) {
	if l == nil || l.state == nil || l.state.File == nil {
		return ProgramIdentity{}, errors.New("model recipe: loaded program is unavailable or consumed")
	}
	return l.state.Program.Identity, nil
}

// State returns what the store records of the model's verification before transfer.
func (l *LoadedProgram) State() (ModelState, error) {
	if l == nil || l.state == nil || l.state.File == nil {
		return ModelState{}, errors.New("model recipe: loaded program is unavailable or consumed")
	}
	return l.state.State, nil
}

// Describe returns the resolved program's runtime description before transfer: its stages and their placements.
func (l *LoadedProgram) Describe() (RuntimeDescription, error) {
	if l == nil || l.state == nil || l.state.File == nil {
		return RuntimeDescription{}, errors.New("model recipe: loaded program is unavailable or consumed")
	}
	return Describe(l.state.Program)
}

// RuntimePolicy returns the resolved request policy before transfer.
func (l *LoadedProgram) RuntimePolicy() (RuntimePolicy, error) {
	if l == nil || l.state == nil || l.state.File == nil {
		return RuntimePolicy{}, errors.New("model recipe: loaded program is unavailable or consumed")
	}
	return l.state.Policy, nil
}

func loadGGUFFacts(ctx context.Context, path string, directory gguf.DirectoryOpener, claimer modelartifact.Claimer) (LoadedProgram, error) {
	file, err := gguf.OpenThrough(path, directory)
	if err != nil {
		return LoadedProgram{}, err
	}
	loaded := LoadedProgram{state: &loadedProgramState{File: file, Path: path}}
	fail := func(cause error) (LoadedProgram, error) {
		return LoadedProgram{}, errors.Join(cause, file.Close())
	}
	loaded.state.Inventory, loaded.state.Claims, err = modelartifact.FromGGUFClaimedContext(ctx, file, artifact.KindModel, claimer)
	if err == nil && len(loaded.state.Claims) == 0 {
		loaded.state.Hashed = loaded.state.Inventory
	}
	if err != nil {
		return fail(err)
	}
	return loaded, nil
}

func (l *LoadedProgram) bindResolved(
	definition recipe.Definition,
	resolved ResolvedModelDefinition,
) error {
	if l == nil || l.state == nil || l.state.File == nil {
		return errors.New("model recipe: loaded GGUF is unavailable")
	}
	observed, err := model.ReadSpecWithProfile(l.state.File, resolved.Profile.Policy)
	if err != nil {
		return err
	}
	if !reflect.DeepEqual(observed, resolved.Spec) {
		return errors.New("model recipe: loaded GGUF specification differs from model definition")
	}
	if err := validateProgramIdentity(definition, programIdentity(definition)); err != nil {
		return err
	}
	weights, err := model.ReadWeights(l.state.File, observed)
	if err != nil {
		return err
	}
	program, err := CompileModelDefinition(definition, resolved, weights)
	if err != nil {
		return err
	}
	if err := program.ValidateServing(); err != nil {
		return err
	}
	if observed.Architecture != program.Model.Profile().Name {
		return errors.New("model recipe: loaded program architecture differs")
	}
	l.state.Spec, l.state.Weights, l.state.Program = observed, weights, program
	l.state.Inventory = modelartifact.Inventory{}
	return nil
}

// Take transfers resolved serving ownership exactly once, with the shard
// identities the bytes have not yet proved, in shard order: empty when every
// shard was hashed. The taker must prove each before serving, and refuse with
// artifact.ErrContentMismatch when a shard carries another identity.
func (l *LoadedProgram) Take() (
	*gguf.File, string, model.Spec, model.Weights, Plan, []artifact.ID, error,
) {
	if l == nil || l.state == nil || l.state.File == nil {
		return nil, "", model.Spec{}, model.Weights{}, Plan{}, nil,
			errors.New("model recipe: loaded program is unavailable or consumed")
	}
	state := l.state
	l.state = nil
	return state.File, state.Path, state.Spec, state.Weights, state.Program, state.Claims, nil
}

// Close releases untransferred GGUF ownership.
func (l *LoadedProgram) Close() error {
	if l == nil || l.state == nil || l.state.File == nil {
		return nil
	}
	err := l.state.File.Close()
	l.state = nil
	return err
}
