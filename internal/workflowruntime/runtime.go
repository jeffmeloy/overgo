package workflowruntime

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/operatoraction"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

const (
	executionFailureCode = "execution_failed"
)

// Datum: runtime value plus optional provenance fact.
type Datum struct {
	Artifact artifact.Descriptor
	Content  *artifact.Content
	Value    any
}

// Value: typed port payload.
type Value struct {
	Kind  recipe.DataKind
	Items []Datum
	// Request is the request an external input was mapped from, where the input's own content is a record derived from
	// it: the run keeps the request among its inputs and names it. A LiveEdit run kept only its conditioning and source
	// records, so nothing it held said which instruction drew its clip, and the judge refused all 64 held-out edits
	// (heldout-intake/edit-request).
	Request *artifact.Content
}

// Single returns the only datum in a scalar value.
func (v Value) Single() (Datum, bool) {
	if len(v.Items) != 1 {
		return Datum{}, false
	}
	return v.Items[0], true
}

// ArtifactValue binds a runtime value to durable content.
func ArtifactValue(kind recipe.DataKind, value any, content artifact.Content) Value {
	return Value{Kind: kind, Items: []Datum{{
		Artifact: content.Descriptor, Content: &content, Value: value,
	}}}
}

// StepRequest: one compiled module invocation.
type StepRequest struct {
	Recipe    artifact.ID
	Operation artifact.ID
	Model     artifact.ID
	Task      recipe.Task
	Node      recipe.NodeID
	Attempts  AttemptRecorder
	Inputs    map[recipe.PortName]Value
}

// AttemptRecorder receives durable execution evidence.
type AttemptRecorder interface {
	Attempt(artifact.ID)
}

// Adapter: module execution boundary.
type Adapter interface {
	Execute(context.Context, StepRequest) (map[recipe.PortName]Value, error)
}

type AdapterFunc func(context.Context, StepRequest) (map[recipe.PortName]Value, error)

func (f AdapterFunc) Execute(ctx context.Context, request StepRequest) (map[recipe.PortName]Value, error) {
	return f(ctx, request)
}

// NodeWall is one executed node measured wall: the observation the
// media report renders as a phase decomposition.
type NodeWall struct {
	Node   recipe.NodeID `json:"node"`
	WallNS uint64        `json:"wall_ns"`
}

// Result: workflow outputs plus durable run identity.
type Result struct {
	Outputs   map[recipe.PortName]Value
	Run       runrecord.Run
	Commit    artifact.CommitID
	NodeWalls []NodeWall
}

// Runtime: registered module adapters plus run repository.
type Runtime struct {
	mu         sync.RWMutex
	store      artifact.Repository
	catalog    *recipe.Catalog
	definition recipe.Definition
	adapters   map[recipe.ModuleID]Adapter
	// entries serializes Execute per adapter: the Adapter contract does
	// not require concurrency safety, so two stages of one module never
	// enter their shared adapter at once.
	entries map[recipe.ModuleID]*sync.Mutex
	slots   chan struct{}
}

func (r *Runtime) adapterEntry(module recipe.ModuleID) *sync.Mutex {
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, found := r.entries[module]
	if !found {
		entry = &sync.Mutex{}
		r.entries[module] = entry
	}
	return entry
}

// NewForProgram binds execution to a compiled program's module authority.
func NewForProgram(store artifact.Repository, program recipe.Program) (*Runtime, error) {
	if store == nil {
		return nil, errors.New("workflow runtime: nil repository")
	}
	catalog := program.Catalog()
	if catalog == nil {
		return nil, errors.New("workflow runtime: nil module catalog")
	}
	parallelism := 0
	for _, ready := range program.ReadySets() {
		parallelism = max(parallelism, len(ready))
	}
	return &Runtime{
		store: store, catalog: catalog, definition: program.Definition(),
		adapters: make(map[recipe.ModuleID]Adapter),
		entries:  make(map[recipe.ModuleID]*sync.Mutex),
		slots:    make(chan struct{}, parallelism),
	}, nil
}

// ModuleModel resolves the model a module's stage executes against: a
// stage slotted onto a component model expects that component, while
// an unslotted or ambiguous module keeps the caller's binding.
func (r *Runtime) ModuleModel(module recipe.ModuleID, fallback artifact.ID) artifact.ID {
	var matched *recipe.Node
	for index := range r.definition.Nodes {
		node := &r.definition.Nodes[index]
		if node.Module != module {
			continue
		}
		if matched != nil {
			return fallback
		}
		matched = node
	}
	if matched == nil || matched.ModelSlot == 0 {
		return fallback
	}
	model, ok := r.definition.Dependency(recipe.DependencyModel, matched.ModelSlot)
	if !ok {
		return fallback
	}
	return model
}

func (r *Runtime) Register(module recipe.ModuleID, adapter Adapter) error {
	if r == nil || r.catalog == nil || adapter == nil {
		return errors.New("workflow runtime: nil runtime or adapter")
	}
	if _, ok := r.catalog.Module(module); !ok {
		return fmt.Errorf("workflow runtime: unknown module %q", module)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, duplicate := r.adapters[module]; duplicate {
		return fmt.Errorf("workflow runtime: duplicate adapter %q", module)
	}
	r.adapters[module] = adapter
	return nil
}

// ExecuteProgram runs a catalog-resolved recipe and records its lineage.
func (r *Runtime) ExecuteProgram(
	ctx context.Context,
	key string,
	operation artifact.ID,
	attempts AttemptRecorder,
	program recipe.Program,
	inputs map[recipe.PortName]Value,
) (Result, error) {
	if r == nil || r.store == nil || r.catalog == nil {
		return Result{}, errors.New("workflow runtime: nil runtime")
	}
	if ctx == nil {
		return Result{}, errors.New("workflow runtime: nil context")
	}
	if operation.Kind() != artifact.KindEvidence {
		return Result{}, errors.New("workflow runtime: invalid operation identity")
	}
	if !program.UsesCatalog(r.catalog) {
		return Result{}, errors.New("workflow runtime: compiled program uses another module catalog")
	}
	return r.executeProgram(ctx, key, operation, attempts, program, inputs, false)
}

// errStagesMustRun ends a replay the store does not hold the whole of.
var errStagesMustRun = errors.New("workflow runtime: the store does not hold the operation's whole answer")

// Replay answers a request from what the store holds of its operation, when
// that is the whole answer: every stage the program's outputs need left its
// outputs durable, so no stage runs and no adapter need be registered. It
// publishes the run as an execution does and reports true. When a stage would
// have to run, or a receipt could not be recovered from, it reports false and
// publishes nothing: that is the execution's to meet and to record.
func (r *Runtime) Replay(
	ctx context.Context,
	key string,
	operation artifact.ID,
	program recipe.Program,
	inputs map[recipe.PortName]Value,
) (Result, bool, error) {
	if r == nil || r.store == nil || r.catalog == nil || ctx == nil || operation.Kind() != artifact.KindEvidence || !program.UsesCatalog(r.catalog) {
		return Result{}, false, errors.New("workflow runtime: invalid replay")
	}
	result, err := r.executeProgram(ctx, key, operation, nil, program, inputs, true)
	if errors.Is(err, errStagesMustRun) {
		return Result{}, false, nil
	}
	return result, err == nil, err
}

// ExecutionID derives one stable operation identity from recipe and caller key.
func ExecutionID(recipeID artifact.ID, key string) (artifact.ID, error) {
	if recipeID.Kind() != artifact.KindRecipe || key == "" {
		return artifact.ID{}, errors.New("workflow runtime: invalid execution identity input")
	}
	return artifact.JSONID(artifact.KindEvidence, struct {
		Recipe artifact.ID `json:"recipe"`
		Key    string      `json:"key"`
	}{Recipe: recipeID, Key: key})
}

func (r *Runtime) executeProgram(
	ctx context.Context,
	key string,
	operation artifact.ID,
	attempts AttemptRecorder,
	program recipe.Program,
	inputs map[recipe.PortName]Value,
	replayOnly bool,
) (Result, error) {
	definition := program.Definition()
	readySets := program.ReadySets()
	// An operation the store holds the whole of has its authority there already.
	if !replayOnly {
		if err := r.publishExecutionAuthority(context.WithoutCancel(ctx), definition, operation); err != nil {
			return Result{}, err
		}
	}
	request, recorded, err := withRequest(inputs)
	if err != nil {
		return Result{}, err
	}
	inputIDs, inputFacts, err := externalFacts(recorded, false)
	if err != nil {
		return Result{}, err
	}
	outputs, nodeWalls, executeErr := r.executePlan(ctx, definition, readySets, operation, attempts, inputs, replayOnly)
	if errors.Is(executeErr, errStagesMustRun) {
		return Result{}, executeErr
	}
	outcome, failure := runrecord.OutcomeSucceeded, ""
	if executeErr != nil {
		outputs = nil
		if errors.Is(executeErr, context.Canceled) || errors.Is(executeErr, context.DeadlineExceeded) {
			outcome = runrecord.OutcomeCancelled
		} else {
			outcome, failure = runrecord.OutcomeFailed, executionFailureCode
		}
	}
	outputIDs, outputFacts, factErr := externalFacts(outputs, outcome == runrecord.OutcomeSucceeded)
	if factErr != nil {
		executeErr = factErr
		outcome, failure, outputs, outputIDs, outputFacts =
			runrecord.OutcomeFailed, executionFailureCode, nil, nil, artifactFacts{}
	}
	run, err := runrecord.NewRunWithRequest(definition.ID, outcome, inputIDs, request, outputIDs, failure)
	if err != nil {
		return Result{}, errors.Join(executeErr, err)
	}
	batch, err := executionBatch(key+"/"+run.ID.String(), definition, run, inputFacts, outputFacts)
	if err != nil {
		return Result{Outputs: outputs}, errors.Join(executeErr, err)
	}
	commitContext := ctx
	if ctx.Err() != nil {
		commitContext = context.WithoutCancel(ctx)
	}
	commit, commitErr := artifact.CommitBatch(commitContext, r.store, batch)
	result := Result{Outputs: outputs, Commit: commit, NodeWalls: nodeWalls}
	if commitErr != nil && !errors.Is(commitErr, artifact.ErrNoChange) {
		return result, errors.Join(executeErr, commitErr)
	}
	// A transaction coordinate alone is not proof of publication: a sync
	// fault can return one. An unchanged accepted batch already holds the run.
	result.Run = run
	return result, executeErr
}

func (r *Runtime) executePlan(
	ctx context.Context,
	definition recipe.Definition,
	readySets [][]recipe.Stage,
	operation artifact.ID,
	attempts AttemptRecorder,
	external map[recipe.PortName]Value,
	replayOnly bool,
) (map[recipe.PortName]Value, []NodeWall, error) {
	var walls []NodeWall
	bound := make(map[recipe.Endpoint][]Value)
	if len(external) != len(definition.Inputs) {
		return nil, nil, errors.New("workflow runtime: external input set differs")
	}
	for _, input := range definition.Inputs {
		value, ok := external[input.Name]
		if !ok || value.Kind != input.Data {
			return nil, nil, fmt.Errorf("workflow runtime: invalid input %q", input.Name)
		}
		bound[input.Target] = append(bound[input.Target], cloneValue(value))
	}
	replay, err := r.planReplay(ctx, definition, readySets, operation)
	if replayOnly && (err != nil || len(replay.run) != 0) {
		return nil, nil, errStagesMustRun
	}
	if err != nil {
		return nil, nil, err
	}
	for _, ready := range readySets {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		completed, err := r.executeReadySet(ctx, definition, ready, operation, attempts, bound, replay)
		if err != nil {
			return nil, nil, err
		}
		for _, stage := range completed {
			if !stage.recovered {
				walls = append(walls, NodeWall{Node: stage.stage.Node.ID, WallNS: stage.wallNS})
			}
			for _, edge := range definition.Edges {
				if edge.From.Node == stage.stage.Node.ID {
					if value, ok := stage.outputs[edge.From.Port]; ok {
						bound[edge.To] = append(bound[edge.To], cloneValue(value))
					}
				}
			}
			for name, value := range stage.outputs {
				bound[recipe.Endpoint{Node: stage.stage.Node.ID, Port: name}] = []Value{value}
			}
		}
	}
	outputs := make(map[recipe.PortName]Value, len(definition.Outputs))
	for _, output := range definition.Outputs {
		values := bound[output.Source]
		value, err := mergeValues(output.Data, values)
		if err != nil || len(value.Items) == 0 {
			if err == nil {
				err = errors.New("output is empty")
			}
			return nil, nil, fmt.Errorf("workflow runtime: output %q: %w", output.Name, err)
		}
		outputs[output.Name] = value
	}
	return outputs, walls, nil
}

// replayPlan is what a store already answers of an operation and what is left
// to do: the outputs of each stage whose completed receipt left them durable,
// and the stages that must run for the program's outputs to be had. A stage
// that only feeds recovered stages is in neither. Nothing asks for what it
// would compute, so it does not run: a request the store holds the answer to
// costs no stage.
type replayPlan struct {
	recovered map[recipe.NodeID]map[recipe.PortName]Value
	run       map[recipe.NodeID]bool
}

// planReplay reads what the store holds of an operation's stages and decides
// which must run. What is asked for is each stage the program's outputs come
// from and each stage no other stage reads; a stage asked for runs unless the
// store holds its outputs, and what it reads is then asked for in turn.
func (r *Runtime) planReplay(ctx context.Context, definition recipe.Definition, readySets [][]recipe.Stage, operation artifact.ID) (replayPlan, error) {
	replay := replayPlan{recovered: map[recipe.NodeID]map[recipe.PortName]Value{}, run: map[recipe.NodeID]bool{}}
	for _, ready := range readySets {
		for _, stage := range ready {
			outputs, recovered, err := r.recoverStage(ctx, definition, stage, operation)
			if err != nil {
				return replay, fmt.Errorf("workflow runtime: step %q: %w", stage.Node.ID, err)
			}
			if recovered {
				replay.recovered[stage.Node.ID] = outputs
			}
		}
	}
	read := map[recipe.NodeID]bool{}
	for _, edge := range definition.Edges {
		read[edge.From.Node] = true
	}
	var ask func(recipe.NodeID)
	ask = func(node recipe.NodeID) {
		if _, held := replay.recovered[node]; held || replay.run[node] {
			return
		}
		replay.run[node] = true
		for _, edge := range definition.Edges {
			if edge.To.Node == node {
				ask(edge.From.Node)
			}
		}
	}
	for _, output := range definition.Outputs {
		ask(output.Source.Node)
	}
	for _, node := range definition.Nodes {
		if !read[node.ID] {
			ask(node.ID)
		}
	}
	return replay, nil
}

type stageExecution struct {
	stage     recipe.Stage
	request   StepRequest
	adapter   Adapter
	base      runrecord.StageReceipt
	outputs   map[recipe.PortName]Value
	recovered bool
	wallNS    uint64
	err       error
}

type stageResult struct {
	index   int
	outputs map[recipe.PortName]Value
	wallNS  uint64
	err     error
}

func (r *Runtime) executeReadySet(
	ctx context.Context,
	definition recipe.Definition,
	ready []recipe.Stage,
	operation artifact.ID,
	attempts AttemptRecorder,
	bound map[recipe.Endpoint][]Value,
	replay replayPlan,
) ([]stageExecution, error) {
	stages := make([]stageExecution, 0, len(ready))
	active := 0
	for _, stage := range ready {
		if outputs, held := replay.recovered[stage.Node.ID]; held {
			stages = append(stages, stageExecution{stage: stage, outputs: outputs, recovered: true})
			continue
		}
		if !replay.run[stage.Node.ID] {
			continue
		}
		execution, err := r.prepareStage(ctx, definition, stage, operation, attempts, bound)
		if err != nil {
			return nil, fmt.Errorf("workflow runtime: step %q: %w", stage.Node.ID, err)
		}
		stages = append(stages, execution)
		active++
	}
	if active != 0 {
		runContext, cancel := context.WithCancelCause(ctx)
		defer cancel(nil)
		results := make(chan stageResult, active)
		for index := range stages {
			if stages[index].recovered {
				continue
			}
			go func() {
				stage := stages[index]
				// Admission before execution: a bounded slot, then the
				// module's entry lock, then the adapter.
				select {
				case r.slots <- struct{}{}:
				case <-runContext.Done():
					results <- stageResult{index: index, err: context.Cause(runContext)}
					return
				}
				defer func() { <-r.slots }()
				entry := r.adapterEntry(stage.stage.Module.ID)
				entry.Lock()
				defer entry.Unlock()
				if err := context.Cause(runContext); err != nil {
					results <- stageResult{index: index, err: err}
					return
				}
				started := processmeasure.NewStopwatch()
				// A step run alone is a part of its request, named by its module; steps run together
				// overlap, which no ledger of parts divides.
				ended := func() {}
				if active == 1 {
					ended = processmeasure.Stage(runContext, string(stage.stage.Module.ID))
				}
				outputs, err := stage.adapter.Execute(runContext, stage.request)
				ended()
				wall, wallErr := started.Elapsed()
				if wallErr != nil {
					err = errors.Join(err, wallErr)
				}
				results <- stageResult{index: index, outputs: outputs, wallNS: wall, err: err}
			}()
		}
		for range active {
			result := <-results
			stage := &stages[result.index]
			stage.outputs, stage.err, stage.wallNS = result.outputs, result.err, result.wallNS
			if stage.err == nil {
				stage.outputs, stage.err = validateOutputs(stage.stage.Module, stage.outputs)
			}
			if err := r.finishStage(ctx, stage.base, stage.outputs, stage.err); err != nil {
				stage.err = errors.Join(stage.err, err)
			}
			if stage.err != nil {
				cancel(stage.err)
			}
		}
	}
	var executeErr error
	for index := range stages {
		stage := &stages[index]
		if stage.recovered {
			continue
		}
		if stage.err != nil && executeErr == nil {
			executeErr = fmt.Errorf("workflow runtime: step %q: %w", stage.stage.Node.ID, stage.err)
		}
	}
	return stages, executeErr
}

func (r *Runtime) prepareStage(
	ctx context.Context,
	definition recipe.Definition,
	stage recipe.Stage,
	operation artifact.ID,
	attempts AttemptRecorder,
	bound map[recipe.Endpoint][]Value,
) (stageExecution, error) {
	step, module := stage.Node, stage.Module
	inputs := make(map[recipe.PortName]Value, len(module.Inputs))
	for _, port := range module.Inputs {
		value, err := mergeValues(port.Data, bound[recipe.Endpoint{Node: step.ID, Port: port.Name}])
		if err != nil || !cardinalityValid(port.Cardinality, len(value.Items)) {
			if err == nil {
				err = fmt.Errorf("cardinality %s rejects %d items", port.Cardinality, len(value.Items))
			}
			return stageExecution{}, fmt.Errorf("input %s.%s: %w", step.ID, port.Name, err)
		}
		inputs[port.Name] = value
	}
	adapter, ok := r.adapter(step.Module)
	if !ok {
		return stageExecution{}, fmt.Errorf("module %q has no adapter", step.Module)
	}
	model, ok := definition.Dependency(recipe.DependencyModel, step.ModelSlot)
	if !ok {
		return stageExecution{}, fmt.Errorf("step %q model slot %d is unbound", step.ID, step.ModelSlot)
	}
	execution := stageExecution{stage: stage, request: StepRequest{
		Recipe: definition.ID, Operation: operation, Model: model,
		Task: definition.Task, Node: step.ID, Attempts: attempts, Inputs: inputs,
	}, adapter: adapter}
	var err error
	execution.base, err = r.beginStage(ctx, definition, stage, operation, execution.request)
	return execution, err
}

func (r *Runtime) publishExecutionAuthority(ctx context.Context, definition recipe.Definition, operation artifact.ID) error {
	content, err := definition.ArtifactContent()
	if err != nil {
		return err
	}
	// One semantic transition, one atomic batch: the recipe content and
	// every not-yet-registered dependency identity publish together. An
	// identity already stored -- possibly with a fuller descriptor --
	// must not be restated, so the batch carries only the missing set
	// and names that set in its key; a later call under different store
	// state takes a different key and reduces to no change.
	identities := make([]artifact.ID, 0, len(definition.Dependencies)+1)
	identities = append(identities, operation)
	for _, dependency := range definition.Dependencies {
		identities = append(identities, dependency.Artifact)
	}
	missing := make([]artifact.Descriptor, 0, len(identities))
	missingKey := sha256.New()
	for _, id := range identities {
		if _, found, loadErr := r.store.Artifact(ctx, id); loadErr != nil {
			return loadErr
		} else if !found {
			missing = append(missing, artifact.Descriptor{ID: id})
			missingKey.Write([]byte(id.String()))
		}
	}
	batch := artifact.Batch{
		Key: "workflow/authority/recipe/" + definition.ID.String() + "/" +
			hex.EncodeToString(missingKey.Sum(nil)),
		Artifacts: missing,
		Contents:  []artifact.Content{content},
	}
	_, err = r.store.Commit(ctx, batch)
	if errors.Is(err, artifact.ErrNoChange) {
		return nil
	}
	return err
}

func (r *Runtime) recoverStage(
	ctx context.Context,
	definition recipe.Definition,
	stage recipe.Stage,
	operation artifact.ID,
) (map[recipe.PortName]Value, bool, error) {
	receipt, found, err := runrecord.ResolveStageReceipt(ctx, r.store, operation, stage.Node.ID)
	if err != nil || !found {
		return nil, false, err
	}
	if receipt.Recipe != definition.ID {
		return nil, false, errors.New("workflow runtime: recovery recipe differs")
	}
	if receipt.State != runrecord.StageCompleted {
		return nil, false, nil
	}
	outputs := make(map[recipe.PortName]Value, len(receipt.Outputs))
	for _, binding := range receipt.Outputs {
		port, found := slices.BinarySearchFunc(stage.Module.Outputs, binding.Port, func(port recipe.Port, name recipe.PortName) int {
			return cmp.Compare(port.Name, name)
		})
		if !found {
			return nil, false, errors.New("workflow runtime: receipt output differs from module")
		}
		if len(binding.Artifacts) == 0 {
			// A value-only output leaves no durable artifacts to revive;
			// the stage executes again instead of failing recovery.
			return nil, false, nil
		}
		value := Value{Kind: stage.Module.Outputs[port].Data, Items: make([]Datum, len(binding.Artifacts))}
		for index, id := range binding.Artifacts {
			content, contentFound, loadErr := artifact.ReadContent(ctx, r.store, id)
			if loadErr != nil {
				return nil, false, loadErr
			}
			if contentFound {
				value.Items[index] = recoveredDatum(content)
				continue
			}
			descriptor, descriptorFound, loadErr := r.store.Artifact(ctx, id)
			if loadErr != nil || !descriptorFound {
				if loadErr == nil {
					loadErr = errors.New("workflow runtime: receipt output artifact is absent")
				}
				return nil, false, loadErr
			}
			value.Items[index].Artifact = descriptor
		}
		outputs[binding.Port] = value
	}
	validated, err := validateOutputs(stage.Module, outputs)
	if errors.Is(err, errOutputsUnsatisfied) {
		// A receipt that no longer satisfies the module contract is not
		// evidence to serve from; the stage executes again.
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	return validated, true, nil
}

func recoveredDatum(content artifact.Content) Datum {
	cloned := content.Clone()
	value := any(slices.Clone(cloned.Data))
	if strings.HasPrefix(cloned.Descriptor.MediaType, "text/") {
		value = string(cloned.Data)
	}
	return Datum{Artifact: cloned.Descriptor, Content: &cloned, Value: value}
}

func (r *Runtime) beginStage(
	ctx context.Context,
	definition recipe.Definition,
	stage recipe.Stage,
	operation artifact.ID,
	request StepRequest,
) (runrecord.StageReceipt, error) {
	previous, found, err := runrecord.ResolveStageReceipt(ctx, r.store, operation, stage.Node.ID)
	if err != nil {
		return runrecord.StageReceipt{}, err
	}
	attempt := previous.Attempt + 1
	if found {
		if previous.Recipe != definition.ID {
			return runrecord.StageReceipt{}, errors.New("workflow runtime: recovery recipe differs")
		}
	}
	inputs, inputFacts, err := stageFacts(request.Inputs)
	if err != nil {
		return runrecord.StageReceipt{}, err
	}
	base := runrecord.StageReceipt{
		Recipe: definition.ID, Node: stage.Node.ID, Operation: operation, Attempt: attempt, Inputs: inputs,
	}
	if _, err = runrecord.PublishStageReceipt(ctx, r.store, withStageState(base, runrecord.StageAdmitted, ""), inputFacts.contents, inputFacts.descriptors); err != nil {
		return runrecord.StageReceipt{}, err
	}
	if _, err = runrecord.PublishStageReceipt(ctx, r.store, withStageState(base, runrecord.StageRunning, ""), nil, nil); err != nil {
		return runrecord.StageReceipt{}, err
	}
	return base, nil
}

func (r *Runtime) finishStage(
	ctx context.Context,
	base runrecord.StageReceipt,
	produced map[recipe.PortName]Value,
	executeErr error,
) error {
	publishContext := ctx
	if ctx.Err() != nil {
		publishContext = context.WithoutCancel(ctx)
	}
	if executeErr != nil {
		state, failure := runrecord.StageFailed, executionFailureCode
		if _, waiting := operatoraction.Recovery(executeErr); waiting {
			state, failure = runrecord.StageWaiting, ""
		}
		_, err := runrecord.PublishStageReceipt(publishContext, r.store, withStageState(base, state, failure), nil, nil)
		return err
	}
	outputs, outputFacts, err := stageFacts(produced)
	if err != nil {
		return err
	}
	base.Outputs = outputs
	_, err = runrecord.PublishStageReceipt(publishContext, r.store, withStageState(base, runrecord.StageCompleted, ""), outputFacts.contents, outputFacts.descriptors)
	return err
}

func withStageState(value runrecord.StageReceipt, state runrecord.StageState, failure string) runrecord.StageReceipt {
	value.State, value.Failure = state, failure
	return value
}

func (r *Runtime) adapter(module recipe.ModuleID) (Adapter, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	adapter, ok := r.adapters[module]
	return adapter, ok
}

// errOutputsUnsatisfied is every failure of validateOutputs: outputs that do not satisfy the module's contract.
var errOutputsUnsatisfied = errors.New("outputs do not satisfy the module")

// validateOutputs keeps the outputs the module declares, refusing one it does not declare or one whose kind or count
// its port does not take (errOutputsUnsatisfied).
func validateOutputs(module recipe.Module, values map[recipe.PortName]Value) (map[recipe.PortName]Value, error) {
	ports := make(map[recipe.PortName]recipe.Port, len(module.Outputs))
	for _, port := range module.Outputs {
		ports[port.Name] = port
	}
	for name := range values {
		if _, ok := ports[name]; !ok {
			return nil, fmt.Errorf("%w: unknown output %q", errOutputsUnsatisfied, name)
		}
	}
	result := make(map[recipe.PortName]Value, len(values))
	for _, port := range module.Outputs {
		value, ok := values[port.Name]
		if !ok {
			value = Value{Kind: port.Data}
		}
		if value.Kind != port.Data || !cardinalityValid(port.Cardinality, len(value.Items)) {
			return nil, fmt.Errorf("%w: invalid output %q: kind %s with %d items does not satisfy %s %s", errOutputsUnsatisfied,
				port.Name, value.Kind, len(value.Items), port.Cardinality, port.Data)
		}
		if ok {
			result[port.Name] = cloneValue(value)
		}
	}
	return result, nil
}

func mergeValues(kind recipe.DataKind, values []Value) (Value, error) {
	result := Value{Kind: kind}
	for _, value := range values {
		if value.Kind != kind {
			return Value{}, fmt.Errorf("cannot merge %s with %s", kind, value.Kind)
		}
		result.Items = append(result.Items, value.Items...)
	}
	return result, nil
}

func cardinalityValid(cardinality recipe.Cardinality, count int) bool {
	switch cardinality {
	case recipe.CardinalityOne:
		return count == 1
	case recipe.CardinalityOptional:
		return count <= 1
	case recipe.CardinalityMany:
		return true
	case recipe.CardinalityOneOrMany:
		return count > 0
	default:
		return false
	}
}

type artifactFacts struct {
	descriptors []artifact.Descriptor
	contents    []artifact.Content
}

func stageFacts(values map[recipe.PortName]Value) ([]runrecord.StageBinding, artifactFacts, error) {
	ports := make([]recipe.PortName, 0, len(values))
	for port := range values {
		ports = append(ports, port)
	}
	slices.Sort(ports)
	bindings := make([]runrecord.StageBinding, 0, len(ports))
	combined := artifactFacts{}
	for _, port := range ports {
		ids, facts, err := externalFacts(map[recipe.PortName]Value{port: values[port]}, false)
		if err != nil {
			return nil, artifactFacts{}, err
		}
		bindings = append(bindings, runrecord.StageBinding{Port: port, Artifacts: ids})
		combined.descriptors = append(combined.descriptors, facts.descriptors...)
		combined.contents = append(combined.contents, facts.contents...)
	}
	return bindings, combined, nil
}

// withRequest adds the request mapped inputs came from to the inputs a run records, under a name no port has, and gives
// its identity; inputs that carry none are recorded as they stand, and their run names no request.
func withRequest(inputs map[recipe.PortName]Value) (artifact.ID, map[recipe.PortName]Value, error) {
	var request *artifact.Content
	for _, value := range inputs {
		if value.Request == nil {
			continue
		}
		if request != nil && request.Descriptor != value.Request.Descriptor {
			return artifact.ID{}, nil, errors.New("workflow runtime: the inputs were mapped from different requests")
		}
		request = value.Request
	}
	if request == nil {
		return artifact.ID{}, inputs, nil
	}
	recorded := maps.Clone(inputs)
	recorded[""] = ArtifactValue("", nil, *request)
	return request.Descriptor.ID, recorded, nil
}

func externalFacts(values map[recipe.PortName]Value, require bool) ([]artifact.ID, artifactFacts, error) {
	descriptors := make(map[artifact.ID]artifact.Descriptor)
	contents := make(map[artifact.ID]artifact.Content)
	for _, value := range values {
		for _, item := range value.Items {
			descriptor, content, ok, err := datumFact(item)
			if err != nil {
				return nil, artifactFacts{}, err
			}
			if !ok {
				if require {
					return nil, artifactFacts{}, errors.New("workflow runtime: final output lacks artifact identity")
				}
				continue
			}
			if current, exists := descriptors[descriptor.ID]; exists && current != descriptor {
				return nil, artifactFacts{}, errors.New("workflow runtime: artifact descriptor conflict")
			}
			descriptors[descriptor.ID] = descriptor
			if content != nil {
				if current, exists := contents[descriptor.ID]; exists &&
					(current.Descriptor != content.Descriptor || !bytes.Equal(current.Data, content.Data)) {
					return nil, artifactFacts{}, errors.New("workflow runtime: artifact content conflict")
				}
				contents[descriptor.ID] = content.Clone()
			}
		}
	}
	ids := make([]artifact.ID, 0, len(descriptors))
	for id := range descriptors {
		ids = append(ids, id)
	}
	slices.SortFunc(ids, func(left, right artifact.ID) int {
		return cmp.Compare(left.String(), right.String())
	})
	facts := artifactFacts{
		descriptors: make([]artifact.Descriptor, 0, len(ids)),
		contents:    make([]artifact.Content, 0, len(contents)),
	}
	for _, id := range ids {
		facts.descriptors = append(facts.descriptors, descriptors[id])
		if content, ok := contents[id]; ok {
			facts.contents = append(facts.contents, content)
		}
	}
	return ids, facts, nil
}

func datumFact(datum Datum) (artifact.Descriptor, *artifact.Content, bool, error) {
	if datum.Content != nil {
		content := datum.Content.Clone()
		if err := content.Validate(); err != nil {
			return artifact.Descriptor{}, nil, false, err
		}
		if datum.Artifact.ID.Valid() && datum.Artifact != content.Descriptor {
			return artifact.Descriptor{}, nil, false, errors.New("workflow runtime: datum content descriptor differs")
		}
		return content.Descriptor, &content, true, nil
	}
	if !datum.Artifact.ID.Valid() {
		return artifact.Descriptor{}, nil, false, nil
	}
	if err := datum.Artifact.Validate(); err != nil {
		return artifact.Descriptor{}, nil, false, err
	}
	return datum.Artifact, nil, true, nil
}

func executionBatch(
	key string,
	definition recipe.Definition,
	run runrecord.Run,
	inputs, outputs artifactFacts,
) (artifact.Batch, error) {
	recipeContent, err := definition.ArtifactContent()
	if err != nil {
		return artifact.Batch{}, err
	}
	runBatch, err := run.Batch(key)
	if err != nil {
		return artifact.Batch{}, err
	}
	runBatch.Contents = append(runBatch.Contents, recipeContent)
	runBatch.Contents = append(runBatch.Contents, inputs.contents...)
	runBatch.Contents = append(runBatch.Contents, outputs.contents...)
	runBatch.Artifacts = append(runBatch.Artifacts, inputs.descriptors...)
	runBatch.Artifacts = append(runBatch.Artifacts, outputs.descriptors...)
	for _, dependency := range definition.Dependencies {
		runBatch.Lineage = append(runBatch.Lineage, artifact.Lineage{
			Child: definition.ID, Parent: dependency.Artifact, Relation: artifact.RelationDependsOn,
		})
	}
	return runBatch, nil
}

func cloneValue(value Value) Value {
	value.Items = slices.Clone(value.Items)
	for index := range value.Items {
		if value.Items[index].Content != nil {
			content := value.Items[index].Content.Clone()
			value.Items[index].Content = &content
		}
	}
	return value
}
