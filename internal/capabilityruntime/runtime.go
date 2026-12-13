// Package capabilityruntime executes verified model capabilities: it places
// a selection on the exact local or peer implementation that may run it and
// binds compiled recipe entry modules to their executors.
package capabilityruntime

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/heldfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/strictjson"
	"overgo/internal/workflowruntime"
)

type Executor func(context.Context, artifact.Repository, string, modelrecipe.CapabilityEvidenceSelection, string) (any, error)

// ExecutorCatalog binds compiled entry modules to implementations.
type ExecutorCatalog map[recipe.ModuleID]Executor

// Execute selects execution from the compiled recipe entry module.
func (catalog ExecutorCatalog) Execute(
	ctx context.Context,
	store artifact.Repository,
	path string,
	execution modelrecipe.CapabilityEvidenceSelection,
	raw string,
) (any, error) {
	program := execution.Program
	stages := program.Stages()
	if len(stages) == 0 {
		return nil, errors.New("capability runtime: compiled program has no entry module")
	}
	entry := stages[0].Module.ID
	execute := catalog[entry]
	if execute == nil {
		return nil, fmt.Errorf("capability runtime: entry module %q has no executor", entry)
	}
	return execute(ctx, store, path, execution, raw)
}

// besideContextKey carries the state of the files a model reads beside its
// inventory to the key its run is kept under.
type besideContextKey struct{}

// Beside names, for Reading, what a request's answer reads beside its model's inventory, from the model's path and the
// request: a text encoder, a tokenizer, an image processor, a picture's adapters. It gives what it held for the naming
// back by release once the request is served; a naming it cannot make holds nothing.
type Beside func(ctx context.Context, store artifact.Repository, path string, execution modelrecipe.CapabilityEvidenceSelection, raw string) (named string, release func() error, err error)

// Reading returns an executor whose answers are kept under what its model
// reads beside its inventory as well, as beside names it. A model's identity
// is its inventory's, so a file outside it can change with no identity
// moving, and the answer it shaped would be given again. What beside cannot
// name authorizes no reuse: the request is executed, and its answer answers
// no other (FreshRun). A file it reads that is absent refuses the request
// (absentFile). A request beside names nothing for is kept as it would be
// without it.
func Reading(execute Executor, beside Beside) Executor {
	return func(ctx context.Context, store artifact.Repository, path string, execution modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
		naming := processmeasure.Stage(ctx, "files beside the model named")
		named, release, err := beside(ctx, store, path, execution, raw)
		naming()
		if absent := (absentFile{}); errors.As(err, &absent) {
			return nil, err
		}
		if err != nil {
			return execute(FreshRun(ctx), store, path, execution, raw)
		}
		if named != "" {
			ctx = context.WithValue(ctx, besideContextKey{}, named)
		}
		output, err := execute(ctx, store, path, execution, raw)
		return output, errors.Join(err, release())
	}
}

// besideName is how Contents names file beside the model at path: by its path from the model's, where it lies under
// it, so a naming moves with its model, else by its own. A file is named by its name beside its content, so two files
// of one content read as each other's are told apart (SQA-469).
func besideName(path, file string) (string, error) {
	// A file spelled from another root than the model's lies under no part of it.
	if filepath.IsAbs(path) != filepath.IsAbs(file) {
		return filepath.ToSlash(file), nil
	}
	relative, err := filepath.Rel(path, file)
	if err != nil {
		return "", err
	}
	if filepath.IsLocal(relative) {
		return filepath.ToSlash(relative), nil
	}
	return filepath.ToSlash(file), nil
}

// absentFile is a file a request's answer reads beside its model that is not there: the request is refused, naming it,
// so no answer is sought or kept for it (SQA-406). An answer had been kept under a naming that wrote "absent" for it, so
// a draw that found the file installed by the time it opened it was kept, and given again once the file was removed.
type absentFile struct{ path string }

// Error names the absent file as the request's answer reads it.
func (absent absentFile) Error() string {
	return fmt.Sprintf("capability runtime: %s, which the request's answer reads, is absent", absent.path)
}

// Unwrap is fs.ErrNotExist, so a refusal for an absent file reads as one.
func (absentFile) Unwrap() error { return fs.ErrNotExist }

// Contents names files by their bytes for Reading, through held (heldfile.Set): the files a request's answer reads
// beside its model's inventory, which files lists from the model's path and the request. One that is absent refuses the
// request (absentFile); one that cannot be read is not named; a request it lists none for is named nothing. The request
// owns the files it names until it is served (heldfile.Set.Own), each held from its first naming, sharing reading
// alone, so it is read as it was named (a picture's adapter switched between its naming and its reading was answered
// under the earlier adapter's name, SQA-406); a session that owns their directory keeps them held after (adapter-hold),
// so a later request naming them reads nothing, and a request that ends with no session lets them go (held-release,
// SQA-454). With held nil, each request names through a set of its own.
func Contents(held *heldfile.Set, files func(ctx context.Context, store artifact.Repository, path string, execution modelrecipe.CapabilityEvidenceSelection, raw string) ([]string, error)) Beside {
	return func(ctx context.Context, store artifact.Repository, path string, execution modelrecipe.CapabilityEvidenceSelection, raw string) (string, func() error, error) {
		// The files are listed before the request owns any, so a request answered afresh for a listing that failed, to
		// which Reading gives no release, leaves no owner behind (SQA-454).
		listed, err := files(ctx, store, path, execution, raw)
		if err != nil || len(listed) == 0 {
			return "", func() error { return nil }, err
		}
		set := held
		if set == nil {
			set = &heldfile.Set{}
		}
		release, err := set.Own("")
		if err != nil {
			return "", nil, err
		}
		named := sha256.New()
		for _, file := range listed {
			id, err := set.Identity(file)
			if errors.Is(err, fs.ErrNotExist) {
				return "", nil, errors.Join(absentFile{file}, release())
			}
			if err != nil {
				return "", nil, errors.Join(err, release())
			}
			beside, err := besideName(path, file)
			if err != nil {
				return "", nil, errors.Join(err, release())
			}
			fmt.Fprintln(named, beside, id)
		}
		return hex.EncodeToString(named.Sum(nil)), release, nil
	}
}

func JSONScalar[Input, Model, Output any](
	name string,
	validate func(Input) error,
	load func(context.Context, artifact.Repository, string, recipe.Program, Input) (Model, error),
	bind func(*workflowruntime.Runtime, artifact.ID, Model) error,
) Executor {
	return func(
		ctx context.Context,
		store artifact.Repository,
		path string,
		execution modelrecipe.CapabilityEvidenceSelection,
		raw string,
	) (any, error) {
		// The request's own parts are named for a ledger that reads them, as the session director names its
		// (served-parts): the request read, the stored answer sought, the model loaded and closed; its stages are the
		// workflow runtime's.
		modelID, program := execution.Program.Definition().Model, execution.Program
		reading := processmeasure.Stage(ctx, "request read")
		input, content, err := decodeScalarInput(name, validate, modelID, program, raw)
		reading()
		if err != nil {
			return nil, err
		}
		// A request the store already answers is answered from it: no model is loaded.
		inputPort := program.Definition().Inputs[0]
		sought := processmeasure.Stage(ctx, "stored answer sought")
		output, result, held, err := measuredRun[Output](ctx, store, modelID, program, RunKeyOf[Model](program.Definition(), content),
			map[recipe.PortName]workflowruntime.Value{inputPort.Name: workflowruntime.ArtifactValue(inputPort.Data, input, content)}, nil,
		)
		sought()
		if err != nil || held {
			return Measured{Output: output, Run: result.Run.ID, Input: content}, err
		}
		clock := processmeasure.NewStopwatch()
		loading := processmeasure.Stage(ctx, "model loaded")
		model, err := load(ctx, store, path, program, input)
		loading()
		if err != nil {
			return nil, err
		}
		// A wall the clock could not read stays zero: absent, not guessed.
		loaded, _ := clock.Elapsed()
		output, result, executeErr := executeScalar[Input, Model, Output](
			ctx, store, modelID, program, content, input, model, bind,
		)
		measured := Measured{Run: result.Run.ID}
		if executeErr == nil {
			measured = measure(output, model, result, time.Duration(loaded), program)
		}
		measured.Input = content
		closing := processmeasure.Stage(ctx, "model closed")
		executeErr = errors.Join(executeErr, closeModel(context.WithoutCancel(ctx), model))
		closing()
		return measured, executeErr
	}
}

func IgnoreInput[Input, Model any](load func(string) (Model, error)) func(context.Context, artifact.Repository, string, recipe.Program, Input) (Model, error) {
	return func(_ context.Context, _ artifact.Repository, path string, _ recipe.Program, _ Input) (Model, error) {
		return load(path)
	}
}

var (
	errorProgramModelDiffers = errors.New("capability runtime: program model differs from binding")
	errorProgramOutputArity  = errors.New("capability runtime: program requires one output")
)

// ContentDecoder is an output type that rebuilds itself from its recorded
// artifact: a request the store already answered replays from the
// recorded document, and a media output (PNG, GIF, WAV) is not JSON.
type ContentDecoder interface {
	DecodeContent(artifact.Content) error
}

// singleOutput unwraps the program's one output datum into its typed
// value, decoding recorded content when the value is not resident: JSON
// documents by decoding, media documents through the type's own decoder.
func singleOutput[Output any](definition recipe.Definition, result workflowruntime.Result) (Output, error) {
	var zero Output
	output := definition.Outputs[0]
	datum, ok := result.Outputs[output.Name].Single()
	if !ok {
		return zero, fmt.Errorf("capability runtime: output %q is not scalar", output.Name)
	}
	value, ok := datum.Value.(Output)
	if ok {
		return value, nil
	}
	// Recorded content decodes through the type's own decoder or as a JSON document; one that decodes neither way says
	// why each refused it.
	var refused error
	if datum.Content != nil {
		if decoder, ok := any(&zero).(ContentDecoder); ok {
			decodeErr := decoder.DecodeContent(*datum.Content)
			if decodeErr == nil {
				return zero, nil
			}
			refused = decodeErr
		}
		jsonErr := strictjson.DecodeBytes(datum.Content.Data, &zero)
		if jsonErr == nil {
			return zero, nil
		}
		refused = errors.Join(refused, jsonErr)
	}
	return zero, errors.Join(fmt.Errorf("capability runtime: output %q has invalid value type", output.Name), refused)
}
