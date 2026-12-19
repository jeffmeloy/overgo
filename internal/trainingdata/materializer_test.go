package trainingdata

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestMaterializeIndexesMembershipAndDeduplicates materializes a split of a dataset of three assets: the split's
// records come out deduplicated by their bytes, in its microbatch geometry, and the asset the split holds no record of
// is never opened, its file gone before the read: the split is read before the dataset is resolved, so a dataset
// decodes only what the split keeps (store-checkpoints).
func TestMaterializeIndexesMembershipAndDeduplicates(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	firstPath := filepath.Join(roots.Datasets, "first.jsonl")
	secondPath := filepath.Join(roots.Datasets, "second.jsonl")
	outsidePath := filepath.Join(roots.Datasets, "outside.jsonl")
	testcheck.NoError(t, os.WriteFile(firstPath, []byte("alpha\nbeta\n"), 0o644))
	testcheck.NoError(t, os.WriteFile(secondPath, []byte("alpha\ngamma\n"), 0o644))
	testcheck.NoError(t, os.WriteFile(outsidePath, []byte("delta\nepsilon\n"), 0o644))
	firstID, firstDescriptor := identifyFile(t, firstPath)
	secondID, secondDescriptor := identifyFile(t, secondPath)
	outsideID, outsideDescriptor := identifyFile(t, outsidePath)
	version := testcheck.Must(dataset.NewVersion([]dataset.Asset{
		{Name: "first", Artifact: firstID, Records: 2},
		{Name: "second", Artifact: secondID, Records: 2},
		{Name: "outside", Artifact: outsideID, Records: 2},
	}))(t)
	records := []dataset.Record{
		{ID: recordID(version.ID, "first", 0), Group: "all"},
		{ID: recordID(version.ID, "first", 1), Group: "all"},
		{ID: recordID(version.ID, "second", 0), Group: "all"},
		{ID: recordID(version.ID, "second", 1), Group: "all"},
	}
	plan := testcheck.Must(dataset.SplitOf(version.ID, 7, []dataset.PartitionRecords{{Name: "train", Records: records}, {Name: "validation"}}))(t)
	var membership dataset.Membership
	var view dataset.Document
	for index, candidate := range plan.Memberships {
		if len(candidate.Records) != 0 {
			membership, view = candidate, plan.Views[index]
		}
	}
	if !membership.ID.Valid() {
		t.Fatal("nonempty membership absent")
	}
	batch := testcheck.Must(plan.PublicationBatch("split", nil))(t)
	content := testcheck.Must(version.Content())(t)
	batch.Contents = append(batch.Contents, content)
	batch.Lineage = append(batch.Lineage, version.Lineage()...)
	batch.Artifacts = append(batch.Artifacts, firstDescriptor, secondDescriptor, outsideDescriptor)
	batch.Locations = append(batch.Locations,
		artifact.LocationEvent{Location: artifact.Location{Artifact: firstID, Kind: artifact.LocationFile, Value: firstPath}, Action: artifact.LocationAdd},
		artifact.LocationEvent{Location: artifact.Location{Artifact: secondID, Kind: artifact.LocationFile, Value: secondPath}, Action: artifact.LocationAdd},
		artifact.LocationEvent{Location: artifact.Location{Artifact: outsideID, Kind: artifact.LocationFile, Value: outsidePath}, Action: artifact.LocationAdd},
	)
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, os.Remove(outsidePath))
	processor := profileID(t, "text-lines")
	bindings := []ProcessorBinding{{Artifact: processor, Modalities: []recipecontract.Modality{recipecontract.ModalityText}, Process: Passthrough(RoleInput, recipecontract.ModalityText, "utf-8")}}
	authority := Authority{Dataset: view.ID, Processors: []artifact.ID{processor}, Seed: 11, Signature: textSignature()}
	selected := testcheck.Must(MaterializeWhole(ctx, store, authority, bindings))(t)
	defer selected.Close()
	authority.Dataset, authority.Split = version.ID, membership.ID
	materialized, err := Materialize(ctx, store, authority, bindings)
	if err != nil {
		t.Fatalf("a split holding no record of an asset whose file is gone does not materialize: %v", err)
	}
	defer materialized.Close()
	if materialized.Records() != 3 || selected.Records() != materialized.Records() {
		t.Fatalf("split records=%d, view records=%d, want 3 after exact dedup", materialized.Records(), selected.Records())
	}
	stream := testcheck.Must(NewStream(materialized, nil))(t)
	batcher := testcheck.Must(NewBatcher(stream, BatchPolicy{Examples: 3, MicrobatchExamples: 2, DecodeWorkers: 3}))(t)
	decoded := testcheck.Must(batcher.Next(ctx))(t)
	got := make([]string, len(decoded.Examples))
	for index, example := range decoded.Examples {
		got[index] = string(example.Values[0].Data)
	}
	wantSet := map[string]bool{"alpha": true, "beta": true, "gamma": true}
	for _, value := range got {
		if !wantSet[value] {
			t.Fatalf("unexpected decoded record %q", value)
		}
		delete(wantSet, value)
	}
	if len(wantSet) != 0 {
		t.Fatalf("missing decoded records: %v", wantSet)
	}
	micro := decoded.Microbatches()
	if len(micro) != 2 || len(micro[0]) != 2 || len(micro[1]) != 1 {
		t.Fatalf("microbatch geometry = %v", []int{len(micro[0]), len(micro[1])})
	}
}

// TestASplitNamingNoRecordIsRefused holds the split's filter to the records the dataset has: a split that names an index
// past its asset's records is refused for the record no asset resolved, and the index sizes nothing the filter holds,
// so a split naming the largest index is refused as cheaply as one naming the next.
func TestASplitNamingNoRecordIsRefused(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	path := filepath.Join(roots.Datasets, "first.jsonl")
	testcheck.NoError(t, os.WriteFile(path, []byte("alpha\nbeta\n"), 0o644))
	id, descriptor := identifyFile(t, path)
	version := testcheck.Must(dataset.NewVersion([]dataset.Asset{{Name: "first", Artifact: id, Records: 2}}))(t)
	for _, past := range []uint64{2, math.MaxUint64} {
		records := []dataset.Record{{ID: recordID(version.ID, "first", 0), Group: "all"}, {ID: dataset.RecordID(version.ID, "first", past), Group: "all"}}
		plan := testcheck.Must(dataset.SplitOf(version.ID, 7, []dataset.PartitionRecords{{Name: "train", Records: records}, {Name: "validation"}}))(t)
		batch := testcheck.Must(plan.PublicationBatch(fmt.Sprint("split ", past), nil))(t)
		batch.Contents = append(batch.Contents, testcheck.Must(version.Content())(t))
		batch.Lineage = append(batch.Lineage, version.Lineage()...)
		batch.Artifacts = append(batch.Artifacts, descriptor)
		batch.Locations = append(batch.Locations, artifact.LocationEvent{Location: artifact.Location{Artifact: id, Kind: artifact.LocationFile, Value: path}, Action: artifact.LocationAdd})
		testcheck.Must(artifact.CommitBatch(ctx, store, batch))(t)
		var membership dataset.Membership
		for _, candidate := range plan.Memberships {
			if len(candidate.Records) != 0 {
				membership = candidate
			}
		}
		processor := profileID(t, "text-lines")
		materialized, err := Materialize(ctx, store, Authority{
			Dataset: version.ID, Split: membership.ID, Processors: []artifact.ID{processor}, Seed: 11, Signature: textSignature(),
		}, []ProcessorBinding{{Artifact: processor, Modalities: []recipecontract.Modality{recipecontract.ModalityText}, Process: Passthrough(RoleInput, recipecontract.ModalityText, "utf-8")}})
		if err == nil {
			materialized.Close()
			t.Fatalf("a split naming record %d of an asset of 2 materialized; want it refused", past)
		}
		if !strings.Contains(err.Error(), "resolved 1 of 2 records") {
			t.Fatalf("a split naming record %d of an asset of 2 was refused with %v; want it refused for the record no asset resolved", past, err)
		}
	}
}

func TestWeightedStreamResumeAndPacking(t *testing.T) {
	t.Parallel()
	processor := profileID(t, "processor")
	datasetID := testutil.ArtifactID(t, artifact.KindDataset, "dataset")
	splitID := testutil.ArtifactID(t, artifact.KindDatasetShard, "split")
	authority := Authority{Dataset: datasetID, Split: splitID, Processors: []artifact.ID{processor}, Seed: 5, Signature: textSignature()}
	identity := testcheck.Must(identifyAuthority(authority))(t)
	makeRecord := func(id, data string) recordRef {
		raw := []byte(data)
		return recordRef{id: id, group: id, processor: processor, length: int64(len(raw)), digest: sha256Sum(raw), inline: raw}
	}
	d := &Dataset{
		authority: authority, identity: identity,
		processors: map[artifact.ID]compiledProcessor{processor: {
			process:    Passthrough(RoleInput, recipecontract.ModalityText, "utf-8"),
			modalities: map[recipecontract.Modality]bool{recipecontract.ModalityText: true},
		}},
		members: []member{
			{identity: "heavy", weight: 3, records: []recordRef{makeRecord("h0", "aaaa"), makeRecord("h1", "bbbb")}},
			{identity: "light", weight: 1, records: []recordRef{makeRecord("l0", "cc")}},
		},
	}
	stream := testcheck.Must(NewStream(d, nil))(t)
	batcher := testcheck.Must(NewBatcher(stream, BatchPolicy{Examples: 4, MicrobatchExamples: 2, DecodeWorkers: 2, MaxBytes: 8}))(t)
	first := testcheck.Must(batcher.Next(t.Context()))(t)
	if len(first.Examples) != 2 {
		t.Fatalf("packed examples=%d, want 2", len(first.Examples))
	}
	state := first.State
	want := testcheck.Must(batcher.Next(t.Context()))(t)
	resumed := testcheck.Must(NewStream(d, &state))(t)
	resumedBatcher := testcheck.Must(NewBatcher(resumed, BatchPolicy{Examples: 4, MicrobatchExamples: 2, DecodeWorkers: 1, MaxBytes: 8}))(t)
	got := testcheck.Must(resumedBatcher.Next(t.Context()))(t)
	if !reflect.DeepEqual(got.Examples, want.Examples) || got.State != want.State {
		t.Fatalf("resumed batch differs\ngot=%+v\nwant=%+v", got, want)
	}
}

func TestProcessorBindingsCoverTypedRunSignature(t *testing.T) {
	t.Parallel()
	image := profileID(t, "image-processor")
	text := profileID(t, "text-processor")
	authority := Authority{
		Dataset:    testutil.ArtifactID(t, artifact.KindDataset, "multimodal"),
		Split:      testutil.ArtifactID(t, artifact.KindDatasetShard, "multimodal-split"),
		Processors: []artifact.ID{image, text},
		Signature: recipecontract.ModalitySignature{
			Inputs: []recipecontract.Modality{recipecontract.ModalityImage}, Outputs: []recipecontract.Modality{recipecontract.ModalityText},
		},
	}
	bindings := []ProcessorBinding{
		{Artifact: image, Assets: []string{"image"}, Modalities: []recipecontract.Modality{recipecontract.ModalityImage}, Process: Passthrough(RoleInput, recipecontract.ModalityImage, "png")},
		{Artifact: text, Assets: []string{"caption"}, Modalities: []recipecontract.Modality{recipecontract.ModalityText}, Process: Passthrough(RoleTarget, recipecontract.ModalityText, "utf-8")},
	}
	if _, _, _, err := compileBindings(authority, bindings); err != nil {
		t.Fatal(err)
	}
	bindings[0].Modalities = []recipecontract.Modality{recipecontract.ModalityAudio}
	if _, _, _, err := compileBindings(authority, bindings); err == nil {
		t.Fatal("run signature accepted without an image processor")
	}
}

// TestBatcherRestoresStreamAfterDecodeFailure holds a failed or cancelled
// batch to the stream position it started from, and a cancelled one to give
// the same records again to the next batch.
func TestBatcherRestoresStreamAfterDecodeFailure(t *testing.T) {
	t.Parallel()
	for _, name := range []string{"decode-failure", "cancelled"} {
		t.Run(name, func(t *testing.T) {
			processor := profileID(t, name+"-processor")
			authority := Authority{
				Dataset:    testutil.ArtifactID(t, artifact.KindDataset, name+"-dataset"),
				Split:      testutil.ArtifactID(t, artifact.KindDatasetShard, name+"-split"),
				Processors: []artifact.ID{processor},
				Signature:  textSignature(),
			}
			process := Passthrough(RoleInput, recipecontract.ModalityText, "utf-8")
			ctx, cancel := context.WithCancelCause(t.Context())
			defer cancel(nil)
			if name == "decode-failure" {
				process = func(context.Context, RawRecord) (Example, error) { return Example{}, errors.New("decode failed") }
			} else {
				cancel(context.Canceled)
			}
			d := testcheck.Must(MaterializeDocuments(authority, processor, []string{"first", "second"}, ProcessorBinding{
				Artifact: processor, Modalities: []recipecontract.Modality{recipecontract.ModalityText}, Process: process,
			}))(t)
			stream := testcheck.Must(NewStream(d, nil))(t)
			batcher := testcheck.Must(NewBatcher(stream, BatchPolicy{Examples: 1, DecodeWorkers: 1}))(t)
			before := stream.Snapshot()
			if _, err := batcher.Next(ctx); err == nil || name == "cancelled" && !errors.Is(err, context.Canceled) {
				t.Fatalf("failed batch accepted or lost its cause: %v", err)
			}
			if after := stream.Snapshot(); after != before {
				t.Fatalf("stream advanced after failed batch: got %+v want %+v", after, before)
			}
			if name == "cancelled" {
				want := testcheck.Must(NewBatcher(testcheck.Must(NewStream(d, nil))(t), BatchPolicy{Examples: 1, DecodeWorkers: 1}))(t)
				first, again := testcheck.Must(want.Next(t.Context()))(t), testcheck.Must(batcher.Next(t.Context()))(t)
				if len(again.Examples) != 1 || !reflect.DeepEqual(again, first) {
					t.Fatalf("batch after cancellation is not the first batch: %+v", again.Examples)
				}
			}
		})
	}
}

func identifyFile(t *testing.T, path string) (artifact.ID, artifact.Descriptor) {
	t.Helper()
	file := testcheck.Must(os.Open(path))(t)
	defer file.Close()
	id, size, err := artifact.Identify(artifact.KindFile, file)
	testcheck.NoError(t, err)
	return id, artifact.Descriptor{ID: id, Size: size, MediaType: "application/octet-stream"}
}

func profileID(t *testing.T, value string) artifact.ID {
	t.Helper()
	return testutil.ArtifactID(t, artifact.KindProfile, value)
}

func recordID(datasetID artifact.ID, asset string, index int) string {
	return fmt.Sprintf("%s/%s/%d", datasetID, asset, index)
}

func sha256Sum(data []byte) [sha256.Size]byte { return sha256.Sum256(data) }

func textSignature() recipecontract.ModalitySignature {
	return recipecontract.ModalitySignature{
		Inputs: []recipecontract.Modality{recipecontract.ModalityText}, Outputs: []recipecontract.Modality{recipecontract.ModalityText},
	}
}

// TestResolverProbesAreReads holds the choosing of a dataset's local file among its recorded locations to the read
// notes a covered run's credit is carried on (SQA-929): the location passed over because no file is there is noted
// with the one taken, so a file that arrives at the first moves what a run that read the second is held by.
func TestResolverProbesAreReads(t *testing.T) {
	// Serial: the notes a process keeps are named by a setting of the process.
	base := t.TempDir()
	notes := filepath.Join(t.TempDir(), "reads")
	testcheck.NoError(t, dataroot.StartReadNotes(notes, base))
	t.Setenv(dataroot.ReadsEnvironment, notes)
	first, second := filepath.Join(base, "datasets", "a.jsonl"), filepath.Join(base, "datasets", "b.jsonl")
	testcheck.WriteTextFile(t, base, "datasets/b.jsonl", "{}")
	locations := []artifact.Location{{Kind: artifact.LocationFile, Value: second}, {Kind: artifact.LocationFile, Value: first}}
	if taken := localLocation(locations, artifact.LocationFile); taken != second {
		t.Fatalf("with no file at %s the location taken is %q; want %s", first, taken, second)
	}
	want := []string{"datasets/a.jsonl", "datasets/b.jsonl"}
	if noted := testcheck.Must(dataroot.ReadNotes(notes, base))(t); !slices.Equal(noted, want) {
		t.Errorf("choosing the location noted %q; want the one passed over and the one taken, %q", noted, want)
	}
}
