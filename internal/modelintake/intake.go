//overgo:runtime-inputs caller

// Package modelintake owns the steps that take a model file into the
// store's catalog: preparing its inference candidate (the model's facts,
// definition and recipe), registering that candidate, recording and
// replaying an exact suite, and publishing the verification evidence an
// activation binds. cmd/recipe sequences these for the command line and
// the server sequences them as operations behind the GUI's library
// (professional GUI campaign, gui-library); neither carries the logic.
package modelintake

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/evaluation"
	"overgo/internal/gguf"
	"overgo/internal/hfconvert"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

// SessionOverride is an operator-pinned decode session; unset defers to the
// compiled plan (capacity when it supports the capacity cache).
type SessionOverride struct {
	Set   bool
	Value modelrecipe.DecodeSessionPolicy
}

// Candidate is one model file resolved against its registered architecture
// profile: the inventory of its tensors, the resolved definition and the
// inference recipe definition that would serve it.
type Candidate struct {
	Inventory  modelartifact.Inventory
	Resolved   modelrecipe.ResolvedModelDefinition
	Definition recipe.Definition
	// A view named by a memo still needs proof when binding an adapter.
	readSource modelartifact.SourceClaim
}

// PrepareInferenceCandidate reads a GGUF, resolves it against the
// architecture profile this build compiles for it and compiles its plan to
// choose the decode session, returning the candidate without publishing
// anything. Registration publishes the profile with the model's facts, so
// the store is not read. A cancelled ctx stops it once the model's
// specification is read.
func PrepareInferenceCandidate(
	ctx context.Context,
	_ artifact.Reader,
	path string,
	override SessionOverride,
	residency recipe.ResidencyPolicy,
	claims ...modelartifact.Claimer,
) (Candidate, error) {
	file, err := gguf.OpenThrough(path, hfconvert.OpenDirectory)
	if err != nil {
		return Candidate{}, err
	}
	defer file.Close()
	inventory, err := modelartifact.FromGGUFContext(ctx, file, artifact.KindModel, claims...)
	if err != nil {
		return Candidate{}, err
	}
	spec, err := model.ReadSpec(file)
	if err != nil {
		return Candidate{}, err
	}
	if err := ctx.Err(); err != nil {
		return Candidate{}, err
	}
	registered, ok := model.LookupArchitecture(spec.Architecture)
	if !ok {
		return Candidate{}, fmt.Errorf("model intake: architecture %q is not registered", spec.Architecture)
	}
	profileDocument, err := modelrecipe.NewProfileDocument(registered)
	if err != nil {
		return Candidate{}, err
	}
	var session *modelrecipe.DecodeSessionPolicy
	if override.Set {
		session = &override.Value
	}
	definition, resolved, err := modelrecipe.DeriveInference(file, inventory, spec, profileDocument, session, residency)
	if err != nil {
		return Candidate{}, err
	}
	candidate := Candidate{Inventory: inventory, Resolved: resolved, Definition: definition}
	if len(claims) == 0 && len(inventory.Claims) == 1 {
		candidate.readSource = inventory.Claims[0]
	}
	return candidate, nil
}

// RegisterCandidate publishes the model's resolved facts and, when the
// candidate recipe is not yet published, the candidate itself: the model
// is then known to the store as a candidate, not yet servable.
func RegisterCandidate(ctx context.Context, store artifact.Repository, candidate Candidate) error {
	return registerCandidate(ctx, store, candidate, adapterReleases)
}

func registerCandidate(ctx context.Context, store artifact.Repository, candidate Candidate, pins []byte) error {
	adapters, err := prepareAdapters(ctx, candidate, pins)
	if err != nil {
		return err
	}
	if err := modelrecipe.PublishDerivation(ctx, store, modelrecipe.Derivation{
		Inventory: candidate.Inventory, Resolved: candidate.Resolved, Definition: candidate.Definition,
	}); err != nil {
		return err
	}
	for _, adapter := range adapters {
		if err := publishPairCandidate(ctx, store, adapter.batch, adapter.definition); err != nil {
			return err
		}
	}
	return nil
}

// RecordExactSuite generates each prompt greedily and records what the
// model produced as the case's expected text: a fresh model's first
// golden, which a replay then has to reproduce exactly.
func RecordExactSuite(ctx context.Context, generator modelapi.Generator, source string, prompts []string, maxTokens int) (evaluation.ExactSuite, error) {
	if generator == nil || strings.TrimSpace(source) == "" || len(prompts) == 0 || maxTokens <= 0 {
		return evaluation.ExactSuite{}, errors.New("model intake: a generator, a source, prompts and a token bound are required")
	}
	suite := evaluation.ExactSuite{Schema: "overgo/exact-suite/recorded", Source: source, Date: time.Now().UTC().Format(time.DateOnly)}
	for index, prompt := range prompts {
		name := "recorded-" + strconv.Itoa(index)
		result, err := evaluation.Record(ctx, generator, name, prompt, maxTokens)
		if err != nil {
			return evaluation.ExactSuite{}, err
		}
		if result.GeneratedTokens <= 0 || result.PromptTokens <= 0 {
			return evaluation.ExactSuite{}, fmt.Errorf("model intake: case %q generated nothing", name)
		}
		suite.Cases = append(suite.Cases, evaluation.ExactCase{
			Name: name, Prompt: prompt, MaxTokens: maxTokens, Text: result.Text,
			PromptTokens: result.PromptTokens, GeneratedTokens: result.GeneratedTokens,
		})
	}
	return suite, nil
}

// PublishVerification records a successful candidate execution as gate and
// run evidence bound to the recipe, the code revision and the environment
// the execution ran in. The caller names the environment where its work's
// libraries are known: after its card loaded (runrecord.CurrentEnvironment),
// or before it from a reading of the card (runrecord.Environment.On), so a
// verification looked up under that environment finds the one recorded.
func PublishVerification(
	ctx context.Context,
	store artifact.Repository,
	definition recipe.Definition,
	revision string,
	wall time.Duration,
	environment runrecord.Environment,
	evidence string,
) (modelrecipe.Verification, error) {
	return PublishMeasuredVerification(ctx, store, definition, revision, wall, environment, evidence, capabilityruntime.Measured{})
}

// PublishMeasuredVerification records a successful candidate execution
// together with its measured decomposition: per-node phase walls become
// gate steps (and thereby run phases), and the peak device bytes enter
// the execution step's evidence. A supplied request becomes a retained run
// input; absent requests remain unbound.
func PublishMeasuredVerification(
	ctx context.Context,
	store artifact.Repository,
	definition recipe.Definition,
	revision string,
	wall time.Duration,
	environment runrecord.Environment,
	evidence string,
	measured capabilityruntime.Measured,
) (modelrecipe.Verification, error) {
	return publishResult(ctx, store, definition, revision, wall, environment, evidence, runrecord.OutcomeSucceeded, "", measured)
}

// PublishFailure records a failed candidate execution with its failure.
func PublishFailure(
	ctx context.Context,
	store artifact.Repository,
	definition recipe.Definition,
	revision string,
	wall time.Duration,
	environment runrecord.Environment,
	evidence, failure string,
) (modelrecipe.Verification, error) {
	return publishResult(ctx, store, definition, revision, wall, environment, evidence, runrecord.OutcomeFailed, failure, capabilityruntime.Measured{})
}

// nodePhase maps recipe node identifiers onto the run phase vocabulary;
// nodes outside the vocabulary carry no phase step and remain inside the
// total wall.
func nodePhase(node recipe.NodeID) (runrecord.Phase, bool) {
	switch node {
	case "prepare":
		return runrecord.PhasePrepare, true
	case "integrate":
		return runrecord.PhaseIntegrate, true
	case "decode":
		return runrecord.PhaseDecode, true
	case "generate":
		return runrecord.PhaseGenerate, true
	case "tokenize":
		return runrecord.PhaseTokenize, true
	}
	return "", false
}

func publishResult(
	ctx context.Context,
	store artifact.Repository,
	definition recipe.Definition,
	revision string,
	wall time.Duration,
	environment runrecord.Environment,
	evidence string,
	outcome runrecord.Outcome,
	failure string,
	measured capabilityruntime.Measured,
) (modelrecipe.Verification, error) {
	var inputs []artifact.ID
	if measured.Input.Descriptor != (artifact.Descriptor{}) || measured.Input.Data != nil {
		if err := measured.Input.Validate(); err != nil {
			return modelrecipe.Verification{}, fmt.Errorf("capability verification request: %w", err)
		}
		inputs = []artifact.ID{measured.Input.Descriptor.ID}
	}
	if err := environment.ValidateIdentity(); err != nil {
		return modelrecipe.Verification{}, fmt.Errorf("capability verification environment: %w", err)
	}
	duration := uint64(max(wall.Nanoseconds(), 1))
	stepOutcome := runrecord.StepSucceeded
	if outcome == runrecord.OutcomeFailed {
		stepOutcome = runrecord.StepFailed
	}
	if measured.PeakDeviceBytes > 0 {
		evidence = fmt.Sprintf("%s; peak_device_bytes=%d", evidence, measured.PeakDeviceBytes)
	}
	steps := []runrecord.GateStep{{
		Name: "candidate-execution", Phase: runrecord.PhaseTest,
		Outcome: stepOutcome, DurationNS: duration, Evidence: evidence,
	}}
	for _, node := range measured.Phases {
		phase, ok := nodePhase(node.Node)
		if !ok || node.WallNS == 0 {
			continue
		}
		steps = append(steps, runrecord.GateStep{
			Name: "node-" + string(node.Node), Phase: phase,
			Outcome: stepOutcome, DurationNS: node.WallNS,
		})
	}
	record, err := runrecord.NewGateRecord(definition.ID, environment.ID, revision, outcome, failure, duration, steps)
	if err != nil {
		return modelrecipe.Verification{}, err
	}
	publicationID := record.Result.ID
	if len(inputs) != 0 {
		run := record.Run
		record.Run, err = runrecord.NewBoundRun(run.Recipe, run.Outcome, inputs, run.Outputs, run.Failure, run.CodeCommit, run.Environment, run.MeasuredNS, run.Phases)
		if err != nil {
			return modelrecipe.Verification{}, err
		}
		publicationID = record.Run.ID
	}
	batch, err := record.Batch("recipe/verification/" + definition.ID.String() + "/" + publicationID.String())
	if err != nil {
		return modelrecipe.Verification{}, err
	}
	if len(inputs) != 0 {
		batch.Contents = append(batch.Contents, measured.Input)
	}
	environmentContent, err := environment.Content()
	if err != nil {
		return modelrecipe.Verification{}, err
	}
	batch.Contents = append(batch.Contents, environmentContent)
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		return modelrecipe.Verification{}, err
	}
	return modelrecipe.Verification{Gate: record.Result.ID, Run: record.Run.ID}, nil
}

// CleanRevision names the committed inputs a verification binds to.
func CleanRevision(ctx context.Context) (string, error) {
	return runrecord.VerifyingCommitContext(ctx, ".")
}
