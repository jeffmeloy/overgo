package servingtest

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
	"overgo/internal/testcheck"
)

// RecordModelConfig records, in a store of the test's own, the model config the checkpoint directory source declares
// for the converted model whose inventory is model, as a store that registered the conversion holds it: the model's
// facts first, the record's lineage parent, then the record (modelartifact.RecordModelConfig). The record alone was
// refused in a fresh store, "lineage parent is unknown" (store-pins/mixed). Where the model's files lie is no part of
// what the record needs, and the test's store may hold no root over them, so its locations are left out. A directory
// that declares no config fails the test.
func RecordModelConfig(t testing.TB, store artifact.Repository, model modelartifact.Inventory, source string) {
	t.Helper()
	batch := testcheck.Must(model.Batch("fixture/converted/" + model.Manifest.ID.String()))(t)
	batch.Locations = nil
	testcheck.Must(artifact.Publish(t.Context(), store, batch))(t)
	_, recorded, err := modelartifact.RecordIdentifiedConfig(t.Context(), store, source, model.Manifest.ID, testcheck.Must(ModelMemo())(t).Identify)
	testcheck.NoError(t, err)
	if !recorded {
		t.Fatalf("%s declares no model config for %s", source, model.Manifest.ID)
	}
}
