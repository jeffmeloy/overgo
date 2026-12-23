package workflowruntime

import (
	"bytes"
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// commitWatch is a repository that shows a test each batch once the store
// under it has accepted it. A stage's receipt is written in Commit and
// nowhere else, so a test that must act when a receipt is written waits here
// and not on anything the runtime says about itself.
type commitWatch struct {
	artifact.Repository
	committed func(artifact.Batch)
}

// Commit passes the batch to the store and, when the store took it, to the test.
func (store *commitWatch) Commit(ctx context.Context, batch artifact.Batch) (artifact.CommitID, error) {
	id, err := store.Repository.Commit(ctx, batch)
	if err == nil {
		store.committed(batch)
	}
	return id, err
}

// TestStageProgressPrecedesSiblingCompletion holds that a completed stage's
// receipt is durable while a sibling stage of the same ready set is still
// running. The right branch is held until the store has accepted the left
// branch's completed receipt, and that receipt must then be the one the left
// stage resolves to. A runtime that kept receipts back until the whole set had
// finished would never release the right branch; the test runner owns the time
// that takes.
func TestStageProgressPrecedesSiblingCompletion(t *testing.T) {
	fixture := newParallelFixture(t)
	ctx := t.Context()
	release := make(chan struct{})
	watched := &commitWatch{Repository: fixture.store, committed: func(batch artifact.Batch) {
		for _, content := range batch.Contents {
			if content.Descriptor.Schema != runrecord.StageReceiptSchema {
				continue
			}
			receipt, err := runrecord.ParseStageReceipt(content.Data)
			if err != nil {
				t.Error(err)
				continue
			}
			if receipt.Node != "left" || receipt.State != runrecord.StageCompleted {
				continue
			}
			stored, found, err := runrecord.ResolveStageReceipt(ctx, fixture.store, fixture.operation, "left")
			if err != nil || !found || stored.ID != receipt.ID || stored.State != runrecord.StageCompleted {
				t.Errorf("left stage resolves to (%+v, %t, %v) after the store accepted its completed receipt %s",
					stored, found, err, receipt.ID)
			}
			close(release)
		}
	}}
	var err error
	if fixture.runtime, err = NewForProgram(watched, fixture.program); err != nil {
		t.Fatal(err)
	}
	registerParallelAdapters(t, fixture, func(ctx context.Context, value string) (string, error) {
		if value == "right" {
			select {
			case <-release:
			case <-ctx.Done():
				return "", context.Cause(ctx)
			}
		}
		return value, nil
	})
	if _, err := fixture.execute(ctx); err != nil {
		t.Fatal(err)
	}
}

// TestRuntimeHasNoStageObserver holds that a runtime offers no callback for
// completed stages: no ObserveStages method, and no field that could keep a
// receipt callback. The document speech graph was the callback's only caller
// and is retired, so a second way to learn of a stage's progress would have
// nothing in production to keep it honest. Progress is read from the store.
func TestRuntimeHasNoStageObserver(t *testing.T) {
	runtimeType := reflect.TypeFor[*Runtime]()
	if _, found := runtimeType.MethodByName("ObserveStages"); found {
		t.Error("*Runtime still has the method ObserveStages")
	}
	callback := reflect.TypeFor[func(runrecord.StageReceipt)]()
	for field := range runtimeType.Elem().Fields() {
		if field.Type == callback {
			t.Errorf("Runtime still keeps a stage receipt callback in its field %s", field.Name)
		}
	}
}

// At the first admission a reader must already see running, with admission as its predecessor. An interrupted retry
// starts from that running receipt, never from a partially published attempt. The run's authority and each start ride
// the next commit's sync, since either lost with the power is a run never begun; a completion waits on its own.
func TestStageStartsWithBothReceiptsAndNoSyncOfItsOwn(t *testing.T) {
	store, program := runtimeFixture(t)
	defer store.Close()
	ctx := t.Context()
	def := program.Definition()
	op := runtimeExecutionID(t, program, "runtime/start")
	stage := program.ReadySets()[0][0]
	var last artifact.ID
	var starts uint32
	var rode, waited []string
	watched := &commitWatch{Repository: store, committed: func(batch artifact.Batch) {
		if bytes.Contains(testcheck.Must(json.Marshal(batch))(t), []byte(`"rides":true`)) {
			rode = append(rode, batch.Key)
		} else {
			waited = append(waited, batch.Key)
		}
		for _, c := range batch.Contents {
			if c.Descriptor.Schema != runrecord.StageReceiptSchema {
				continue
			}
			receipt, err := runrecord.ParseStageReceipt(c.Data)
			testcheck.NoError(t, err)
			if receipt.State != runrecord.StageAdmitted {
				continue
			}
			starts++
			current, ok, err := runrecord.ResolveStageReceipt(ctx, store, op, stage.Node.ID)
			if err != nil || !ok || current.State != runrecord.StageRunning || current.Previous != receipt.ID || receipt.Previous != last || current.Attempt != starts {
				t.Fatalf("after admission %d, current state %s, previous %s, wanted running after %s (%v)", starts, current.State, current.Previous, receipt.ID, err)
			}
			last = current.ID
		}
	}}
	r := testcheck.Must(NewForProgram(watched, program))(t)
	testcheck.NoError(t, r.publishExecutionAuthority(ctx, def, op))
	var base runrecord.StageReceipt
	for range 2 {
		base = testcheck.Must(r.beginStage(ctx, def, stage, op, StepRequest{}))(t)
	}
	if starts != 2 {
		t.Fatalf("observed %d starts", starts)
	}
	testcheck.NoError(t, r.finishStage(ctx, base, nil, nil))
	if len(rode) != 3 || !strings.HasPrefix(rode[0], "workflow/authority/") || len(waited) != 1 {
		t.Fatalf("the authority and both starts must ride the completion's sync, and the completion alone wait on one: rode %q, waited %q", rode, waited)
	}
}
