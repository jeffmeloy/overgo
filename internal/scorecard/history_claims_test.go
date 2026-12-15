package scorecard

import (
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAHistoryDecodesNoAttemptWhileNoClaimIsOpen holds a history's judgement of its serving readings to what it keeps
// (store-checkpoints): an attempt is set aside by a record that depends on it, read from the store's edges, or by a
// restoration claim open on its cell, which only the attempt's own record names. A history decoded the record of every
// attempt its records name to ask the second, three quarters of what judging them cost, though most often no claim is
// open. It reads the open claims first: while none is open it decodes no attempt's record, so a record it could not
// decode leaves its reading standing; once one is open it decodes each attempt's record, and refuses one it cannot.
func TestAHistoryDecodesNoAttemptWhileNoClaimIsOpen(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "undecoded model")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "undecoded recipe")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "undecoded environment")
	protocol := testutil.ArtifactID(t, artifact.KindEvidence, "undecoded protocol")
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "undecoded/authorities",
		Artifacts: []artifact.Descriptor{{ID: model}, {ID: served}, {ID: environment}, {ID: protocol}}}))(t)
	// The attempt's record stands under the serving observation's contract but is no observation: decoding it fails.
	contract := artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema}
	data := []byte(`{"version":1}`)
	attempt := testcheck.Must(contract.Identify(data))(t)
	content := testcheck.Must(contract.Content(attempt, data))(t)
	testcheck.Must(store.Commit(ctx, testcheck.Must(artifact.NewDocumentBatch("undecoded/attempt", []artifact.Content{content}, nil, nil))(t)))(t)
	if _, err := runrecord.RequireServingObservation(ctx, store, attempt); err == nil {
		t.Fatal("the attempt's record decodes as an observation; the check needs one that does not")
	}
	reading := Cell{Value: 5, Unit: "bytes", Source: attempt, Environment: environment, Contract: Contract{Metric: "peak device memory", Origin: originServing, Scope: served}}
	records := []Record{{Commit: "undecoded", Rows: []Row{{Model: model, Name: "undecoded", Task: recipe.TaskInference, Cells: map[metric.Name]Cell{metric.PeakMemory: reading}}}}}

	history, err := judgedHistory(ctx, store, records)
	if err != nil {
		t.Fatalf("with no claim open, judging the history decoded the attempt's record: %v", err)
	}
	newest, _ := history.Newest()
	if cell := newest.Rows[0].Cells[metric.PeakMemory]; !cell.Measured() || cell.Value != reading.Value || cell.Source != attempt {
		t.Fatalf("with no claim open, the reading judged %+v; want it standing as published", cell)
	}
	_, after := store.Head()
	testcheck.Must(runrecord.OpenRestorationClaim(ctx, store, runrecord.RestorationClaim{Version: artifact.InitialDocumentVersion, Protocol: protocol,
		Arm: runrecord.ArmControl, Sequence: 1, Model: model, Recipe: served, Commit: strings.Repeat("a", 40), After: after}))(t)
	if _, err := judgedHistory(ctx, store, records); err == nil {
		t.Fatal("with a claim open, judging the history read past an attempt's record it cannot decode; want it refused")
	}
}
