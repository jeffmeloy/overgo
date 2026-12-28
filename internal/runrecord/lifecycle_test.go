package runrecord

import (
	"errors"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

func TestGateLifecycleConstruction(t *testing.T) {
	environment := testcheck.Must(artifact.IdentifyBytes(artifact.KindEvidence, []byte("lifecycle-environment")))(t)
	result := testcheck.Must(artifact.IdentifyBytes(artifact.KindEvidence, []byte("lifecycle-result")))(t)
	prepared, err := newGatePreparation(string(make([]byte, 64)), environment, time.Unix(100, 0))
	if err == nil {
		t.Fatal("accepted a non-hex tree key")
	}
	prepared = testcheck.Must(newGatePreparation("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", environment, time.Unix(100, 0)))(t)
	if _, err := newGateFinalization(prepared, "0123456789abcdef0123456789abcdef01234567", result, OutcomeSucceeded); err != nil {
		t.Fatal(err)
	}
}

// newGatePreparation and newGateFinalization build the retired gate's
// lifecycle records, which the store still holds and the finalization
// lookup still reads; nothing writes new ones.
func newGatePreparation(treeKey string, environment artifact.ID, started time.Time) (gateLifecycle, error) {
	return gateLifecycleCodec().NewInitial(gateLifecycle{
		State: gatePrepared, TreeKey: treeKey,
		Environment: environment, Started: started.UTC().Format(time.RFC3339Nano),
	})
}

func newGateFinalization(preparation gateLifecycle, codeCommit string, result artifact.ID, outcome Outcome) (gateLifecycle, error) {
	if preparation.State != gatePrepared || preparation.ID.Kind() != artifact.KindEvidence {
		return gateLifecycle{}, errors.New("run record: finalization requires an identified preparation")
	}
	preparationID := preparation.ID
	resultID := result
	return gateLifecycleCodec().NewInitial(gateLifecycle{
		State: gateFinalized, TreeKey: preparation.TreeKey,
		Environment: preparation.Environment, Started: preparation.Started,
		Preparation: &preparationID, CodeCommit: codeCommit, Result: &resultID, Outcome: outcome,
	})
}

func (l gateLifecycle) Content() (artifact.Content, error) {
	return gateLifecycleCodec().Content(l)
}

func (l gateLifecycle) Lineage() []artifact.Lineage {
	if l.State == gatePrepared {
		return []artifact.Lineage{{Child: l.ID, Parent: l.Environment, Relation: artifact.RelationDependsOn}}
	}
	return []artifact.Lineage{
		{Child: l.ID, Parent: *l.Preparation, Relation: artifact.RelationDerivedFrom},
		{Child: l.ID, Parent: *l.Result, Relation: artifact.RelationDependsOn},
	}
}
