// Package modelcli binds command flags and recipe storage to model opening.
package modelcli

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync/atomic"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/hfconvert"
	"overgo/internal/inference"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
)

// ModelFlags holds common model-loading flags.
type ModelFlags struct {
	DeviceOrdinal *int
	loraPaths     stringList
}

type stringList []string

// String joins adapter paths for flag help.
func (values *stringList) String() string {
	return strings.Join(*values, ",")
}

// Set appends a nonempty adapter path.
func (values *stringList) Set(value string) error {
	if strings.TrimSpace(value) == "" {
		return errors.New("LoRA path is empty")
	}
	*values = append(*values, value)
	return nil
}

// AddModelFlags registers common model-loading flags.
func AddModelFlags(flags *flag.FlagSet, loraHelp string) *ModelFlags {
	result := &ModelFlags{}
	result.DeviceOrdinal = flags.Int("device", 0, "CUDA device ordinal")
	flags.Var(&result.loraPaths, "lora", loraHelp)
	return result
}

// OpenRunner resolves the active identity-bound recipe before inference.
func (flags *ModelFlags) OpenRunner(
	ctx context.Context,
	path string,
) (*inference.Runner, error) {
	return flags.OpenRunnerWithOptions(ctx, path, flags.OpenOptions(tensor.UnitScale))
}

// OpenRunnerWithOptions resolves the repository and model through OVERGO_DATA_ROOT.
func (flags *ModelFlags) OpenRunnerWithOptions(
	ctx context.Context,
	path string,
	options inference.OpenOptions,
) (*inference.Runner, error) {
	if flags == nil {
		return nil, errors.New("model recipe repository is required")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return nil, err
	}
	return OpenRunner(ctx, roots.Store, roots.ResolveModelPath(path), options)
}

// OpenRunnerFromStore is OpenRunnerWithOptions over a store its caller opened read-only from OVERGO_DATA_ROOT, so
// a start that resolved other things from the store opens it once. It closes the store once the recipe is resolved,
// before the weights load, as an open of its own does.
func (flags *ModelFlags) OpenRunnerFromStore(
	ctx context.Context,
	store *overgodb.Store,
	path string,
	options inference.OpenOptions,
) (*inference.Runner, error) {
	if flags == nil {
		return nil, errors.Join(errors.New("model recipe repository is required"), store.Close())
	}
	roots := store.DataRoots()
	if roots.Store == "" {
		var err error
		if roots, err = dataroot.Resolve(); err != nil {
			return nil, errors.Join(err, store.Close())
		}
	}
	return open(ctx, roots.Store, store, roots.ResolveModelPath(path), options, false)
}

// RepositoryPath returns the store resolved through OVERGO_DATA_ROOT.
func (flags *ModelFlags) RepositoryPath() (string, error) {
	if flags == nil {
		return "", errors.New("model recipe repository is required")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return "", err
	}
	return roots.Store, nil
}

// OpenRunner resolves storage inputs and opens the compiled inference program.
// A weights file the store's identity memo remembers is not hashed before the
// open: its remembered identity finds the recipe, and the open proves that
// identity against the bytes it uploads, in the same pass.
func OpenRunner(
	ctx context.Context,
	repository, path string,
	options inference.OpenOptions,
) (*inference.Runner, error) {
	return open(ctx, repository, nil, path, options, false)
}

// OpenServedRunner opens the model at path as it is served: with the draft its active speculation recipe binds where
// options names none, none when the store declares none, resolved over the one open of the store the recipe is
// resolved from, so a measured request decodes through the model's draft as a server started without -draft does.
// The store opened apart for the draft took as long again as the recipe's open (0.7 s of Carbon-500M's 1.9 s load).
func OpenServedRunner(
	ctx context.Context,
	repository, path string,
	options inference.OpenOptions,
) (*inference.Runner, error) {
	return open(ctx, repository, nil, path, options, true)
}

// open opens the runner over store, or over a read-only open of repository of its own when store is nil.
func open(
	ctx context.Context,
	repository string,
	store *overgodb.Store,
	path string,
	options inference.OpenOptions,
	served bool,
) (*inference.Runner, error) {
	if strings.TrimSpace(repository) == "" {
		return nil, errors.Join(errors.New("model recipe repository is required"), store.Close())
	}
	// A model opened in a process beside a media model's idle sessions finds the card held by them, its layers or its
	// projector's encodes refused room: they give it back first, and load again on their next request.
	if _, err := capabilityruntime.ReleaseIdleSessions(ctx); err != nil {
		return nil, errors.Join(err, store.Close())
	}
	runner, err := openRunner(ctx, repository, store, path, options, true, served)
	if errors.Is(err, artifact.ErrContentMismatch) {
		// The memo was stale: the file changed without a new size or modification
		// time, and nothing was served. Resolve it again by hashing, under the
		// identity its bytes have now.
		fmt.Fprintf(os.Stderr, "model %s: its remembered identity does not match its bytes; hashing the file\n", path)
		return openRunner(ctx, repository, nil, path, options, false, served)
	}
	return runner, err
}

// openRunner opens the runner over store, closing it once the recipe is resolved; a nil store is opened here.
func openRunner(
	ctx context.Context,
	repository string,
	store *overgodb.Store,
	path string,
	options inference.OpenOptions,
	remembered, served bool,
) (*inference.Runner, error) {
	// Serving only READS the store (recipe resolution); a writer open here
	// starved concurrent serves and self-deadlocked the smoke lane against
	// its own child process.
	// The parts of a load name themselves to a request that keeps a ledger of them (processmeasure).
	if store == nil {
		opened := processmeasure.Stage(ctx, "store open")
		var err error
		store, err = overgodb.OpenReadOnly(repository)
		opened()
		if err != nil {
			return nil, fmt.Errorf("open model recipe repository: %w", err)
		}
	}
	resolved := processmeasure.Stage(ctx, "recipe resolve")
	var memo *discovery.Memo
	var claimer modelartifact.Claimer
	if remembered || served {
		memo = discovery.LoadMemo(ctx, store)
	}
	if remembered {
		claimer = memo.Claim
	}
	loaded, resolveErr := modelrecipe.ResolveClaimedGGUF(ctx, store, path, hfconvert.OpenDirectory, claimer)
	// A served model decodes through Strata's round where its facts are the round's (inference.OpenOptions.StrataRound),
	// and drafts through its own next-token layer by default only where drafting is faster, by the verdict the store
	// records for its model, build and card where one is (judgeServedDrafts), never at the runner's own open.
	judge := options.JudgeOwnDrafts || served
	options.StrataRound, options.JudgeOwnDrafts = options.StrataRound || served, false
	var identity modelrecipe.ProgramIdentity
	var verdicts draftVerdicts
	if resolveErr == nil && (judge || served && options.Draft == "") {
		identity, resolveErr = loaded.Identity()
	}
	if resolveErr == nil && served && options.Draft == "" {
		options.Draft, _, resolveErr = discovery.ActiveDraft(ctx, store, identity.Model, memo)
	}
	if judge {
		verdicts = readDraftVerdicts(ctx, store)
	}
	closeErr := store.Close()
	resolved()
	if resolveErr != nil || closeErr != nil {
		return nil, errors.Join(resolveErr, closeErr, loaded.Close())
	}
	if options.ExpertProfile == "" {
		profile, err := heldExpertProfile(path)
		if err != nil {
			return nil, errors.Join(err, loaded.Close())
		}
		options.ExpertProfile = profile
	}
	derivation, derived := loaded.Derived()
	inventory, hashed := loaded.Hashed()
	runner, err := inference.OpenWithProgram(ctx, &loaded, options)
	if err == nil {
		noteModelState(path, runner.ModelState())
	}
	if err == nil && derived {
		// What the store cannot take now, another writer holding it among the causes, it takes at the next open.
		_ = registerDerived(ctx, repository, derivation)
	} else if err == nil && hashed {
		// A file this open hashed is claimed at the next: a registered model's copy, which derives nothing, had been
		// hashed at every start, 7 to 8.5 s of Qwen3.5-9B's 9.5 GB. A refusal waits for the next open, as above.
		_ = rememberHashed(ctx, repository, inventory)
	}
	if err != nil || !judge {
		return runner, err
	}
	if err := judgeServedDrafts(ctx, repository, runner, identity.Model, verdicts); err != nil {
		return nil, errors.Join(err, runner.Close())
	}
	return runner, nil
}

// rememberHashed keeps the identities an open proved by hashing its model's files, so the next open claims them.
func rememberHashed(ctx context.Context, repository string, inventory modelartifact.Inventory) error {
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	return discovery.RememberInventory(ctx, store, inventory)
}

// registerDerived publishes what the records of a derived run name, the model's facts and its recipe, as a candidate and
// no more, and the identities the open already proved, so the next open claims them. The open has proved them by now.
func registerDerived(ctx context.Context, repository string, derivation modelrecipe.Derivation) error {
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	if err := modelrecipe.PublishDerivation(ctx, store, derivation); err != nil {
		return err
	}
	return discovery.RememberInventory(ctx, store, derivation.Inventory)
}

// noteModelState says on the standard error what stands in the way of a model's verification; it runs all the same.
func noteModelState(path string, state modelrecipe.ModelState) {
	switch {
	case state.Verification == modelrecipe.StateVerified:
	case state.Reason == "":
		fmt.Fprintf(os.Stderr, "model %s: %s\n", path, state.Verification)
	default:
		fmt.Fprintf(os.Stderr, "model %s: %s: %s\n", path, state.Verification, state.Reason)
	}
}

// ExpertProfilePath is where the expert profile of the model at path lies, beside it: a load of the model that finds
// one there fills the card from it (cmd/expert-profile writes it).
func ExpertProfilePath(path string) string { return path + ".experts.strp" }

// heldExpertProfile is the expert profile beside the model at path where one lies there, else none. The asking is a
// read of the data root (dataroot.ReadPath): a run that found none is not carried over one's arrival (SQA-929).
func heldExpertProfile(path string) (string, error) {
	profile := ExpertProfilePath(path)
	if _, held, err := pathidentity.Present(dataroot.ReadPath(profile)); err != nil || !held {
		return "", err
	}
	return profile, nil
}

// ModelReserve answers the memory reserve of a projector opened before its model: reserve asks the runner bind binds,
// once it opens, for room as its own allocations do, however much context it holds (a screenshot's 663 MB beside a
// 240,000-token cache was refused); nothing before then.
func ModelReserve(ctx context.Context) (reserve func(bytes uint64) error, bind func(*inference.Runner)) {
	var served atomic.Pointer[inference.Runner]
	return func(bytes uint64) error { return served.Load().ReserveDeviceMemory(ctx, bytes) }, served.Store
}

// CurrentState is the verification an open of the model at path would note (noteModelState), read without loading its
// weights: the state the store records of its active recipe for task.
func CurrentState(ctx context.Context, store *overgodb.Store, path string, task recipe.Task) (modelrecipe.ModelState, error) {
	model, _, err := ResolveModel(ctx, store, path)
	if err != nil {
		return modelrecipe.ModelState{}, err
	}
	_, state, err := modelrecipe.ReadModelState(ctx, store, model, task)
	return state, err
}

// ResolveModel names the model at path as the store resolves it, through its identity memo and without loading its
// weights, with its inference recipe's runtime description: the model a projector opened before it binds to, and the
// placement the projector follows, so a hybrid model's expert cache takes the device memory the projector leaves, as
// the reference engine keeps room for its image encoder.
func ResolveModel(ctx context.Context, store *overgodb.Store, path string) (artifact.ID, modelrecipe.RuntimeDescription, error) {
	description, _, err := ResolveProgram(ctx, store, path)
	return description.Identity.Model, description, err
}

// ResolveProgram is what the model at path runs as, as the store resolves it through its identity memo and without
// loading its weights: its inference recipe's runtime description and its request policy, the program and policy
// OpenRunner's runner then holds. A judge's answers are looked up by them before its weights load (cmd/evaluate
// lazy-judge).
func ResolveProgram(ctx context.Context, store *overgodb.Store, path string) (modelrecipe.RuntimeDescription, modelrecipe.RuntimePolicy, error) {
	loaded, err := modelrecipe.ResolveClaimedGGUF(ctx, store, path, hfconvert.OpenDirectory, discovery.LoadMemo(ctx, store).Claim)
	if err != nil {
		return modelrecipe.RuntimeDescription{}, modelrecipe.RuntimePolicy{}, err
	}
	description, describeErr := loaded.Describe()
	policy, policyErr := loaded.RuntimePolicy()
	return description, policy, errors.Join(describeErr, policyErr, loaded.Close())
}

// OpenOptions returns inference model-loading options.
func (flags *ModelFlags) OpenOptions(loraScale float32) inference.OpenOptions {
	return BuildOpenOptions(*flags.DeviceOrdinal, flags.loraPaths, loraScale)
}

// LoRAPaths returns a copy of the adapter paths.
func (flags *ModelFlags) LoRAPaths() []string {
	return slices.Clone(flags.loraPaths)
}

// BuildOpenOptions builds common inference open options.
func BuildOpenOptions(device int, loraPaths []string, loraScale float32) inference.OpenOptions {
	adapters := make([]inference.LoRAConfig, len(loraPaths))
	for index, path := range loraPaths {
		adapters[index] = inference.LoRAConfig{Path: path, Scale: loraScale}
	}
	return inference.OpenOptions{
		DeviceOrdinal: device, LoRAAdapters: adapters,
	}
}
