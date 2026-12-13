package discovery

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/processlock"
	"overgo/internal/recipe"
	"overgo/internal/remoteprovider"
)

// Capability reports one task activation on a catalogued model. Stale
// carries the activation defect when the record cannot be trusted; a
// stale capability is reported and never measured, and it runs when asked.
type Capability struct {
	Task   recipe.Task
	Recipe artifact.ID
	Tier   recipe.EvidenceTier
	Stale  string
}

// CatalogEntry is one model with every task its activation aliases
// declare. Presence is the same recorded-bytes predicate Servable uses.
type CatalogEntry struct {
	Model        artifact.ID
	Location     string
	Present      bool
	Capabilities []Capability
	// State is the model's verification as the store records it: for inference, or where it has no inference recipe for
	// the task it is activated for. It stays off the capability census's published wire.
	State modelrecipe.ModelState `json:"-"`
	// Trained says a training run produced the model, and Measured that its one measurement finished on this machine,
	// after which a run of every model leaves it out. They stay off the census's wire, as State does.
	Trained, Measured bool `json:"-"`
	// Candidates are the recipes the store holds over a present model nothing has activated, as its registration
	// publishes them: what the model would run, unverified. They stay off the census's wire, as State does.
	Candidates []recipe.Definition `json:"-"`
	// KeyEnvironment names the variable a hosted model's provider key
	// lives in (empty for a local model), so a page can take the key when
	// the entry is refused for its absence.
	KeyEnvironment string
}

// CapabilityCatalog lists every model with any active recipe alias,
// across all tasks -- the full serving surface, where Servable is the
// inference slice. Aliases drive enumeration so capability-activated
// models (speech, forecast, tabular, projection) appear beside chat
// models without any per-model knowledge. The truncated result reports
// when the bounded alias listing could not carry every activation: a
// clipped catalog must say so rather than read as complete.
func CapabilityCatalog(ctx context.Context, store *overgodb.Store, limit int, memo *Memo) ([]CatalogEntry, bool, error) {
	return capabilityCatalog(ctx, store, limit, memo, false)
}

// Remembered runs pass over the store's own digest memo and keeps what it hashed (keepMemo), so the next pass, in this
// process or another, answers each file it judged from its stat instead of reading its bytes again; a pass that
// hashed nothing publishes nothing. A catalog or servable listing given no memo runs so: a memo loaded and not kept,
// or none given, had each validate read the registered Safetensors weights again, a dry selection 89.6 GB in two
// minutes and a measurement's preflight 610 GB (catalog-memo, SQA-722).
func Remembered(ctx context.Context, store *overgodb.Store, pass func(memo *Memo) error) error {
	memo := LoadMemo(ctx, store)
	if err := memo.Unread(); err != nil {
		return err
	}
	if err := pass(memo); err != nil {
		return err
	}
	return keepMemo(ctx, store, memo)
}

// Identified is what resolve names the files at path as, each judged through the store's own digest memo, kept
// (Remembered): a file whose size and modification time are those an earlier judging read it under is named by what
// that judging read, and is not read again. A capability model's measurement and evaluation name it so
// (mediacapability.Capability.Resolve): each had read its weights whole to name it, a measurement's preflight some
// 550 GB and its cells as much again (SQA-756).
func Identified[T any](ctx context.Context, store *overgodb.Store, path string, resolve func(context.Context, string, modelartifact.Identifier) (T, error)) (named T, err error) {
	err = Remembered(ctx, store, func(memo *Memo) (err error) {
		named, err = resolve(ctx, path, memo.Identify)
		return err
	})
	return named, err
}

// keepMemo publishes what memo hashed to store (PublishMemo). A store opened for reading keeps it through a writer of
// the same store opened for the keeping alone and closed at once, without waiting for another: one another process
// writes keeps nothing, and the next pass that hashes keeps it. The reading store then reads what was kept, so the
// process's next pass claims it too. A store opened for reading had kept nothing, and validate reads its store so,
// leaving the producers it starts the writer: every phase of a measurement hashed again what its last had hashed, and
// a model directory's files no catalog judges, every binding (SQA-756).
func keepMemo(ctx context.Context, store *overgodb.Store, memo *Memo) error {
	err := PublishMemo(ctx, store, memo)
	if !errors.Is(err, overgodb.ErrReadOnly) {
		return err
	}
	writer, err := overgodb.Open(store.DataRoots().Store)
	if errors.Is(err, processlock.ErrBusy) {
		return nil
	}
	if err != nil {
		return err
	}
	if err := errors.Join(PublishMemo(ctx, writer, memo), writer.Close()); err != nil {
		return err
	}
	return store.Refresh(ctx)
}

// ModelCatalog is the catalog a person reads and picks from: every model whose bytes are here, activated or not, and every
// activated model present or not, each with its state; a hosted model with no activation was retired, and is gone. A
// model nothing verifies is listed and runs when asked; the measured surface stays Servable and CapabilityCatalog, so
// none is measured unasked.
func ModelCatalog(ctx context.Context, store *overgodb.Store, memo *Memo) ([]CatalogEntry, bool, error) {
	entries, truncated, err := RegisteredCatalog(ctx, store, CatalogBound, memo)
	if err != nil {
		return nil, truncated, err
	}
	return slices.DeleteFunc(entries, func(entry CatalogEntry) bool {
		return len(entry.Capabilities) == 0 && (!entry.Present || remoteprovider.IsRemoteLocation(entry.Location))
	}), truncated, nil
}

// RegisteredCatalog includes every registered model identity, even without an
// activation or available bytes. It shares the serving catalog's activation
// and presence checks; callers must refuse a truncated campaign denominator.
func RegisteredCatalog(ctx context.Context, store *overgodb.Store, limit int, memo *Memo) ([]CatalogEntry, bool, error) {
	return capabilityCatalog(ctx, store, limit, memo, true)
}

// CapabilityCatalogForTasks lists models activated for any selected task. An
// empty task selection preserves CapabilityCatalog's full-surface behavior.
// Filtering precedes presence verification to avoid hashing unrelated models.
func CapabilityCatalogForTasks(ctx context.Context, store *overgodb.Store, limit int, memo *Memo, tasks ...recipe.Task) ([]CatalogEntry, bool, error) {
	return capabilityCatalog(ctx, store, limit, memo, false, tasks...)
}

// capabilityCatalog lists the catalog over memo, or, given none, over the store's own, kept (Remembered).
func capabilityCatalog(ctx context.Context, store *overgodb.Store, limit int, memo *Memo, includeInactive bool, tasks ...recipe.Task) (entries []CatalogEntry, truncated bool, err error) {
	if memo != nil {
		return listCapabilities(ctx, store.ReadAtHead(), store.DataRoots(), limit, memo, includeInactive, tasks...)
	}
	err = Remembered(ctx, store, func(memo *Memo) (err error) {
		entries, truncated, err = listCapabilities(ctx, store.ReadAtHead(), store.DataRoots(), limit, memo, includeInactive, tasks...)
		return err
	})
	return entries, truncated, err
}

// listCapabilities reads every alias page, and each model's manifest,
// locations, activation, policy, provider and candidates, through read: the
// catalog is the one at read's head whatever commits beside it. Moved bytes are looked for under roots (presence).
func listCapabilities(ctx context.Context, read *overgodb.HeadRead, roots dataroot.Roots, limit int, memo *Memo, includeInactive bool, tasks ...recipe.Task) ([]CatalogEntry, bool, error) {
	for _, task := range tasks {
		if !task.Valid() {
			return nil, false, fmt.Errorf("capability catalog: invalid task %q", task)
		}
	}
	// The alias projection is paged to its end: one bounded page shares its
	// budget with the recipe artifacts, so a store holding more recipes
	// than the page hid activations (the 27B's inference activation fell
	// outside the first page while its projection activation stayed in).
	// limit bounds the catalog entries, never the activations read.
	query := overgodb.Query{Kind: artifact.KindRecipe, MaxResults: limit, Projection: overgodb.ProjectAliases}
	var aliases []overgodb.AliasView
	for {
		result, err := read.Query(ctx, query)
		if err != nil {
			return nil, false, err
		}
		aliases = append(aliases, result.Aliases...)
		if result.Next == nil {
			break
		}
		query.Cursor = result.Next
	}
	tasksByModel := map[artifact.ID]map[recipe.Task]artifact.ID{}
	if includeInactive {
		registered, err := read.Query(ctx, overgodb.Query{
			Kind: artifact.KindModel, MaxResults: limit, Projection: overgodb.ProjectArtifacts,
		})
		if err != nil || registered.Truncated {
			return nil, registered.Truncated, err
		}
		for _, descriptor := range registered.Artifacts {
			tasksByModel[descriptor.ID] = map[recipe.Task]artifact.ID{}
		}
	}
	trained, measured := map[artifact.ID]bool{}, map[artifact.ID]bool{}
	measuredHere, err := modelrecipe.MeasuredHere()
	if err != nil {
		return nil, false, err
	}
	for _, alias := range aliases {
		if model, marked := modelrecipe.ParseTrainedAlias(alias.Name); marked {
			trained[model] = true
		}
		if model, marked := measuredHere(alias.Name); marked {
			measured[model] = true
		}
		model, task, ok := modelrecipe.ParseActiveAlias(alias.Name)
		if !ok {
			continue
		}
		if len(tasks) > 0 && !slices.Contains(tasks, task) {
			continue
		}
		if tasksByModel[model] == nil {
			if includeInactive {
				return nil, false, fmt.Errorf("discovery: activation names unregistered model %s", model)
			}
			tasksByModel[model] = map[recipe.Task]artifact.ID{}
		}
		tasksByModel[model][task] = alias.Target
	}
	models := slices.Collect(maps.Keys(tasksByModel))
	slices.SortFunc(models, artifact.CompareID)
	// The entry bound alone decides truncation, and a registered census
	// refuses a clipped denominator rather than reading as complete.
	truncated := len(models) > limit
	if truncated {
		if includeInactive {
			return nil, true, nil
		}
		models = models[:limit]
	}
	entries := make([]CatalogEntry, 0, len(models))
	identities := map[string]fileIdentity{}
	for _, model := range models {
		entry := CatalogEntry{
			Model: model, State: modelrecipe.ModelState{Verification: modelrecipe.StateNotVerified},
			Trained: trained[model], Measured: measured[model],
		}
		manifest, found, err := read.Manifest(ctx, model)
		if err != nil {
			return nil, false, err
		}
		if found {
			if entry.Location, entry.Present, err = presence(ctx, read, roots, manifest, identities, memo); err != nil {
				return nil, false, err
			}
		} else {
			// Models recorded through location records rather than piece
			// manifests — safetensors directories and single-file weights —
			// are present when a recorded location still resolves on disk.
			for _, kind := range []artifact.LocationKind{artifact.LocationFile, artifact.LocationDirectory} {
				path, pathErr := artifact.AvailablePath(ctx, read, model, kind)
				if errors.Is(pathErr, artifact.ErrNoAvailablePath) {
					continue
				}
				if pathErr != nil {
					return nil, false, pathErr
				}
				entry.Location, entry.Present = path, true
				break
			}
		}
		tasks := slices.Collect(maps.Keys(tasksByModel[model]))
		slices.Sort(tasks)
		for _, task := range tasks {
			capability := Capability{Task: task, Recipe: tasksByModel[model][task]}
			activation, state, err := modelrecipe.ReadModelState(ctx, read, model, task)
			if err != nil {
				return nil, false, err
			}
			if task == recipe.TaskInference || entry.State.Verification == modelrecipe.StateNotVerified {
				entry.State = state
			}
			switch state.Verification {
			case modelrecipe.StateBroken:
				capability.Stale = fmt.Sprintf("activation cannot be trusted: %s", state.Reason)
			case modelrecipe.StateNotVerified:
				capability.Stale = "declared activation is absent"
			default:
				capability.Recipe, capability.Tier = activation.Definition.ID, activation.Tier
				// A measurement holds to the policy its recipe binds: a recipe with
				// none runs on the catalog's and is reported, so the measured
				// surface leaves it out. Tasks outside the policy catalog carry no
				// policy requirement -- the same optional resolution the capability
				// selector performs, no policy copy.
				if _, supported, err := modelrecipe.CatalogRuntimePolicy(task); err != nil {
					capability.Stale = fmt.Sprintf("runtime policy catalog cannot be read: %v", err)
				} else if supported {
					if _, err := modelrecipe.BoundRuntimePolicy(ctx, read, activation.Definition); err != nil {
						capability.Stale = fmt.Sprintf("not measured: %v (recipe policy <model> binds it)", err)
					}
				}
				// A remote model's inference lists with its provider's
				// refusal: the key its declaration names is absent.
				if task == recipe.TaskInference && found {
					if provider, remote, err := remoteprovider.Resolve(ctx, read, manifest); err != nil {
						capability.Stale = fmt.Sprintf("not servable: %v", err)
					} else if remote {
						entry.KeyEnvironment = provider.KeyEnvironment
						if refusal := remoteprovider.Refusal(provider); refusal != "" {
							capability.Stale = "not servable: " + refusal
						}
					}
				}
			}
			entry.Capabilities = append(entry.Capabilities, capability)
		}
		if len(entry.Capabilities) == 0 && !includeInactive {
			continue
		}
		if len(entry.Capabilities) == 0 && entry.Present {
			if entry.Candidates, err = candidates(ctx, read, model, limit); err != nil {
				return nil, false, err
			}
		}
		entries = append(entries, entry)
	}
	return entries, truncated, nil
}

// candidates reads the recipes the store holds over model, which every recipe names as its model dependency.
func candidates(ctx context.Context, read *overgodb.HeadRead, model artifact.ID, limit int) ([]recipe.Definition, error) {
	contract := recipe.DefinitionDocumentContract()
	found, err := read.Query(ctx, overgodb.Query{
		Artifact: &model, Follow: overgodb.FollowChildren, MaxDepth: 1, Relation: artifact.RelationDependsOn,
		MediaType: contract.MediaType, Schema: contract.Schema, Projection: overgodb.ProjectArtifacts, MaxResults: limit,
	})
	if err == nil && found.Truncated {
		err = fmt.Errorf("discovery: model %s has more recipes than the listing bound %d", model, limit)
	}
	if err != nil {
		return nil, err
	}
	var definitions []recipe.Definition
	for _, descriptor := range found.Artifacts {
		definition, err := recipe.RequireDefinition(ctx, read, descriptor.ID)
		if err != nil {
			return nil, err
		}
		if definition.Model == model {
			definitions = append(definitions, definition)
		}
	}
	return definitions, nil
}
