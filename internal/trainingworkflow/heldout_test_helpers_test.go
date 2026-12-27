package trainingworkflow

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata/trainingdatatest"
	"overgo/internal/trainingprogram"
)

// derivedIdentity names stand-in identities for the objective's declared
// components under prefix.
func derivedIdentity(t *testing.T, prefix string) func(artifact.Kind, string) artifact.ID {
	return func(kind artifact.Kind, role string) artifact.ID {
		t.Helper()
		return testcheck.Must(artifact.IdentifyBytes(kind, []byte(prefix+role)))(t)
	}
}

// registerObjective registers objective under alias, with a stand-in
// descriptor for each identity it names that the store does not hold, and
// writes a model file to train; it returns the model's path and identity.
func registerObjective(t *testing.T, ctx context.Context, store *overgodb.Store, root string, objective trainingprogram.ObjectiveDocument, alias string) (string, artifact.ID) {
	t.Helper()
	modelPath := filepath.Join(root, "model.safetensors")
	trainingdatatest.Source(t, store, objective.Dataset)
	testcheck.NoError(t, os.WriteFile(modelPath, []byte("model"), 0o600))
	modelFile := testcheck.Must(os.Open(modelPath))(t)
	modelID, _, err := artifact.Identify(artifact.KindModel, modelFile)
	modelFile.Close()
	testcheck.NoError(t, err)
	content := testcheck.Must(objective.Content())(t)
	referenced := []artifact.ID{modelID, objective.Dataset, objective.Split, objective.Loss, objective.Evaluation}
	referenced = append(referenced, objective.Processors...)
	referenced = append(referenced, objective.Evidence...)
	for _, name := range []string{"precision", "placement", "memory", "checkpoint", "promotion"} {
		id := testcheck.Must(artifact.IdentifyBytes(artifact.KindProfile, []byte("overgo/training-bootstrap/"+name)))(t)
		referenced = append(referenced, id)
	}
	var descriptors []artifact.Descriptor
	for _, id := range referenced {
		if _, held, err := store.Artifact(ctx, id); err != nil {
			t.Fatal(err)
		} else if !held {
			descriptors = append(descriptors, artifact.Descriptor{ID: id})
		}
	}
	if _, err := artifact.CommitBatch(ctx, store, artifact.Batch{
		Key: "test-objective", Contents: []artifact.Content{content}, Artifacts: descriptors,
		Aliases: []artifact.AliasBinding{{Name: alias, Target: objective.ID}},
	}); err != nil {
		t.Fatal(err)
	}
	return modelPath, modelID
}

// commitSeriesSplit commits a stand-in dataset of count one-record series
// and its train/held-out group split, returning both memberships.
func commitSeriesSplit(t *testing.T, ctx context.Context, store *overgodb.Store, source artifact.ID, count int) (dataset.Membership, dataset.Membership) {
	t.Helper()
	var records []dataset.Record
	for index := range count {
		records = append(records, dataset.Record{ID: fmt.Sprintf("series/%02d", index), Group: fmt.Sprintf("series-%02d", index)})
	}
	mid := len(records) / 2
	split := testcheck.Must(dataset.SplitOf(source, 17, []dataset.PartitionRecords{
		{Name: "heldout", Records: records[:mid]},
		{Name: "train", Records: records[mid:]},
	}))(t)
	memberships := map[string]dataset.Membership{}
	for _, membership := range split.Memberships {
		memberships[membership.Partition] = membership
	}
	training, heldout := memberships["train"], memberships["heldout"]
	if len(training.Records) == 0 || len(heldout.Records) == 0 {
		t.Fatalf("split left a partition empty: train=%d heldout=%d", len(training.Records), len(heldout.Records))
	}
	if _, err := artifact.CommitBatch(ctx, store, artifact.Batch{Key: "test-dataset", Artifacts: []artifact.Descriptor{{ID: source}}}); err != nil {
		t.Fatal(err)
	}
	splitBatch := testcheck.Must(split.PublicationBatch("test-split", nil))(t)
	if _, err := artifact.CommitBatch(ctx, store, splitBatch); err != nil {
		t.Fatal(err)
	}
	return training, heldout
}
