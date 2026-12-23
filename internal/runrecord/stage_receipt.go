package runrecord

import (
	"context"
	"errors"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/invocation"
	"overgo/internal/recipe"
)

const (
	// StageReceiptMediaType identifies stage receipt documents.
	StageReceiptMediaType = "application/vnd.overgo.stage-receipt+json"
	// StageReceiptSchema identifies the stage receipt contract.
	StageReceiptSchema = "overgo/stage-receipt/v2"
	// StageReceiptAliasRoot scopes current workflow stage receipts.
	StageReceiptAliasRoot = "stage-receipt/"
)

// StageState defines durable node lifecycle.
type StageState string

const (
	// StageAdmitted marks accepted stage work.
	StageAdmitted StageState = "admitted"
	// StageRunning marks executing stage work.
	StageRunning StageState = "running"
	// StageWaiting marks recoverable blocked work.
	StageWaiting StageState = "waiting"
	// StageCompleted marks durable stage output.
	StageCompleted StageState = "completed"
	// StageFailed marks terminal failed work.
	StageFailed StageState = "failed"
)

// StageBinding records ordered artifacts at one typed port.
type StageBinding struct {
	Port      recipe.PortName `json:"port"`
	Artifacts []artifact.ID   `json:"artifacts,omitempty"`
}

// StageReceipt records one immutable node transition.
type StageReceipt struct {
	Version    uint16                     `json:"version"`
	Recipe     artifact.ID                `json:"recipe"`
	Node       recipe.NodeID              `json:"node"`
	Operation  artifact.ID                `json:"operation"`
	Attempt    uint32                     `json:"attempt"`
	State      StageState                 `json:"state"`
	Inputs     []StageBinding             `json:"inputs,omitempty"`
	Outputs    []StageBinding             `json:"outputs,omitempty"`
	Invocation *invocation.ReceiptBinding `json:"invocation,omitempty"`
	Previous   artifact.ID                `json:"previous,omitzero"`
	Failure    string                     `json:"failure,omitzero"`
	ID         artifact.ID                `json:"-"`
}

var stageReceiptCodec = sync.OnceValue(func() artifact.DocumentCodec[StageReceipt] {
	return artifact.JSONDocumentCodec(
		"stage receipt", artifact.KindEvidence, StageReceiptMediaType, StageReceiptSchema,
		canonicalizeStageReceipt,
		func(value StageReceipt) artifact.ID { return value.ID },
		func(value *StageReceipt, id artifact.ID) { value.ID = id },
	)
})

// stageReceiptEarlierSchema is the contract stage receipts were written under
// before a receipt could bind an invocation. A store keeps the receipts of
// every request it served under it, at the aliases a repeat of the request
// resolves.
const stageReceiptEarlierSchema = "overgo/stage-receipt/v1"

// stageReceiptEarlierCodec reads a receipt of the earlier contract. Each is,
// byte for byte, a receipt of the present contract that binds no invocation,
// and a document's identity is its kind and bytes, so an earlier receipt is
// read as it stands, under the identity the store holds it by: the next
// receipt of its stage names that identity as its previous and moves the
// stage's alias from it. Nothing is written under the earlier contract.
var stageReceiptEarlierCodec = sync.OnceValue(func() artifact.DocumentCodec[StageReceipt] {
	earlier := stageReceiptCodec()
	earlier.Contract.Schema = stageReceiptEarlierSchema
	earlier.Canonicalize = func(value *StageReceipt) error {
		if value != nil && value.Invocation != nil {
			return errors.New("run record: a stage receipt of the earlier contract binds no invocation")
		}
		return canonicalizeStageReceipt(value)
	}
	return earlier
})

// NewStageReceipt identifies one validated node transition.
func NewStageReceipt(value StageReceipt) (StageReceipt, error) {
	return stageReceiptCodec().NewInitial(value)
}

// ParseStageReceipt decodes and validates one immutable stage transition.
func ParseStageReceipt(content []byte) (StageReceipt, error) {
	return stageReceiptCodec().Parse(content)
}

// requireStageReceipt reads one stored receipt, of the present contract or
// the earlier one.
func requireStageReceipt(ctx context.Context, reader artifact.Reader, id artifact.ID) (StageReceipt, error) {
	codec := stageReceiptCodec()
	if descriptor, _, err := reader.Artifact(ctx, id); err != nil {
		return StageReceipt{}, err
	} else if descriptor.Schema == stageReceiptEarlierSchema {
		codec = stageReceiptEarlierCodec()
	}
	return codec.Require(ctx, reader, id)
}

// ResolveStageReceipt returns the latest receipt for one operation node.
func ResolveStageReceipt(
	ctx context.Context,
	reader artifact.Reader,
	operation artifact.ID,
	node recipe.NodeID,
) (StageReceipt, bool, error) {
	id, found, err := artifact.ResolveAlias(ctx, reader, stageReceiptAlias(operation, node))
	if err != nil || !found {
		return StageReceipt{}, found, err
	}
	receipt, err := requireStageReceipt(ctx, reader, id)
	return receipt, true, err
}

// PublishStageReceipt advances one operation-node lifecycle.
func PublishStageReceipt(
	ctx context.Context,
	repository artifact.Repository,
	value StageReceipt,
	contents []artifact.Content,
	descriptors []artifact.Descriptor,
) (StageReceipt, error) {
	return publishStage(ctx, repository, value, contents, descriptors, false)
}

// StartStage publishes admission and running atomically before dispatch.
func StartStage(ctx context.Context, store artifact.Repository, base StageReceipt, contents []artifact.Content, descriptors []artifact.Descriptor) (StageReceipt, error) {
	return publishStage(ctx, store, base, contents, descriptors, true)
}

func publishStage(ctx context.Context, repository artifact.Repository, value StageReceipt, contents []artifact.Content, descriptors []artifact.Descriptor, start bool) (StageReceipt, error) {
	prepared, batch, err := prepareStage(ctx, repository, value, contents, descriptors, start)
	if err != nil {
		return StageReceipt{}, err
	}
	if _, err := artifact.CommitBatch(ctx, repository, batch); err != nil {
		return StageReceipt{}, err
	}
	return prepared, nil
}

// PrepareStageReceipt validates and contributes one stage transition without
// committing it. A lifecycle owner can add its own typed document and CAS to
// the returned batch so the terminal receipt and durable mutation are atomic.
// PublishStageReceipt is the ordinary immediate-commit consumer.
func PrepareStageReceipt(
	ctx context.Context,
	reader artifact.Reader,
	value StageReceipt,
	contents []artifact.Content,
	descriptors []artifact.Descriptor,
) (StageReceipt, artifact.Batch, error) {
	return prepareStage(ctx, reader, value, contents, descriptors, false)
}

func prepareStage(ctx context.Context, reader artifact.Reader, value StageReceipt, contents []artifact.Content, descriptors []artifact.Descriptor, start bool) (StageReceipt, artifact.Batch, error) {
	if ctx == nil || reader == nil {
		return StageReceipt{}, artifact.Batch{}, errors.New("run record: stage receipt reader is absent")
	}
	previous, _, err := ResolveStageReceipt(ctx, reader, value.Operation, value.Node)
	if err != nil {
		return StageReceipt{}, artifact.Batch{}, err
	}
	// A workflow starts an attempt with two adjacent transitions. Keep both
	// documents and their links but compare and swap the alias only once.
	expected := previous.ID
	contents = slices.Clone(contents)
	var lineage []artifact.Lineage
	if start {
		value.Attempt, value.State = previous.Attempt+1, StageAdmitted
	}
	for {
		value.Previous = previous.ID
		if previous.ID.Valid() && !stageTransition(previous, value) {
			return StageReceipt{}, artifact.Batch{}, errors.New("run record: invalid stage transition")
		}
		value, err = NewStageReceipt(value)
		if err != nil {
			return StageReceipt{}, artifact.Batch{}, err
		}
		content, err := stageReceiptCodec().Content(value)
		if err != nil {
			return StageReceipt{}, artifact.Batch{}, err
		}
		contents = append(contents, content)
		lineage = append(lineage, value.lineage()...)
		if !start || value.State == StageRunning {
			break
		}
		previous = value
		value.State = StageRunning
	}
	alias := artifact.AliasMove(value.StageAlias(), value.ID, expected)
	batch, err := artifact.NewDocumentBatch("stage-receipt/"+value.ID.String(), contents, lineage, []artifact.AliasBinding{alias})
	if err != nil {
		return StageReceipt{}, artifact.Batch{}, err
	}
	batch.Artifacts = append(batch.Artifacts, descriptors...)
	// A start lost with the power is a stage never begun, and the same loss ended its work: its completion syncs both.
	batch.Rides = start
	return value, batch, nil
}

func (value StageReceipt) lineage() []artifact.Lineage {
	parents := []artifact.ID{value.Recipe, value.Operation, value.Previous}
	for _, bindings := range [][]StageBinding{value.Inputs, value.Outputs} {
		for _, binding := range bindings {
			parents = append(parents, binding.Artifacts...)
		}
	}
	if value.Invocation != nil {
		parents = append(parents, value.Invocation.Parents()...)
	}
	parents = slices.DeleteFunc(parents, func(id artifact.ID) bool { return !id.Valid() })
	return artifact.DependencyLineage(value.ID, parents...)
}

func canonicalizeStageReceipt(value *StageReceipt) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion ||
		value.Recipe.Kind() != artifact.KindRecipe || value.Node == "" ||
		value.Operation.Kind() != artifact.KindEvidence || value.Attempt == 0 || !value.State.valid() ||
		(value.Previous.Valid() && value.Previous.Kind() != artifact.KindEvidence) {
		return errors.New("run record: invalid stage receipt")
	}
	if value.State == StageFailed && value.Failure == "" || value.State != StageFailed && value.Failure != "" {
		return errors.New("run record: invalid stage failure")
	}
	for _, bindings := range [][]StageBinding{value.Inputs, value.Outputs} {
		for _, binding := range bindings {
			if binding.Port == "" || slices.ContainsFunc(binding.Artifacts, func(id artifact.ID) bool { return !id.Valid() }) {
				return errors.New("run record: invalid stage binding")
			}
		}
	}
	if value.Invocation != nil {
		if err := value.Invocation.Validate(); err != nil {
			return errors.Join(errors.New("run record: invalid invocation receipt binding"), err)
		}
	}
	return nil
}

func (state StageState) valid() bool {
	return state == StageAdmitted || state == StageRunning || state == StageWaiting ||
		state == StageCompleted || state == StageFailed
}

func stageTransition(previous, next StageReceipt) bool {
	if previous.Recipe != next.Recipe || previous.Node != next.Node || previous.Operation != next.Operation ||
		!bindingHolds(previous, next) {
		return false
	}
	if next.Attempt == previous.Attempt {
		return previous.State == StageAdmitted && next.State == StageRunning ||
			previous.State == StageRunning && (next.State == StageWaiting || next.State == StageCompleted || next.State == StageFailed)
	}
	// A new attempt may open from admitted too: a crash between the
	// persisted admission and the persisted running state must leave a
	// recoverable stage, not one wedged before its first heartbeat.
	// Completed also admits a fresh attempt: replaying a receipt is an
	// optimization, and a value-only output that leaves no durable
	// artifacts must execute again rather than stand wedged.
	return next.Attempt == previous.Attempt+1 &&
		(previous.State == StageAdmitted || previous.State == StageRunning ||
			previous.State == StageWaiting || previous.State == StageFailed ||
			previous.State == StageCompleted) &&
		next.State == StageAdmitted
}

// bindingHolds keeps one authority through an attempt and, but for an agent's mutation, through its chain: a grant there
// authorizes one execution, so a retry is approved again and carries that decision.
func bindingHolds(previous, next StageReceipt) bool {
	if next.Attempt != previous.Attempt && previous.Invocation != nil && next.Invocation != nil &&
		previous.Invocation.Boundary == invocation.BoundaryAgent && next.Invocation.Boundary == invocation.BoundaryAgent {
		return true
	}
	return sameInvocationBinding(previous.Invocation, next.Invocation)
}

func sameInvocationBinding(left, right *invocation.ReceiptBinding) bool {
	if left == nil || right == nil {
		return left == nil && right == nil
	}
	return *left == *right
}

// StageAlias is the name under StageReceiptAliasRoot that binds the receipt
// as its operation node's current stage.
func (value StageReceipt) StageAlias() string {
	return stageReceiptAlias(value.Operation, value.Node)
}

func stageReceiptAlias(operation artifact.ID, node recipe.NodeID) string {
	return StageReceiptAliasRoot + operation.String() + "/" + string(node)
}
