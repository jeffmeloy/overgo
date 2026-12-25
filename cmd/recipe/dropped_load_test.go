package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/mediacapability"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestAMeasuredLoadStartsFromDroppedFiles holds a measured load to starting from the files it reads dropped from the
// page cache, whatever the work before it left resident, and its attempt to saying so (load-from-dropped-files): until
// 793695fbd the measuring process hashed every model file just before the clock, which left them resident, and since
// then a load read as the cell before it had left the cache, which nothing recorded. A capability model whose weights a
// read made resident just before, on a filesystem that keeps the pages it reads as the data root's does, is loaded
// with none of their bytes resident, and its attempt records the bytes of its files and none of them resident. A
// measured inference model's attempt that loaded it records the bytes of its file, and the attempts timed again on
// the model it loaded record nothing, as they loaded nothing. The record is read as stored, by its field's name.
func TestAMeasuredLoadStartsFromDroppedFiles(t *testing.T) {
	t.Run("capability", func(t *testing.T) {
		t.Parallel()
		// A tmpfs's pages are its files, which no drop puts out of memory, so the data root is kept in the user's cache
		// folder, on a disk as the build cache is, and not in the tree: a folder made there moves its parent's time,
		// and every whole-tree suite ran again after it (SQA-991).
		// A fresh home has no cache folder yet (SQA-1000).
		cache := testcheck.Must(os.UserCacheDir())(t)
		testcheck.NoError(t, os.MkdirAll(cache, 0o700))
		kept := testcheck.Must(os.MkdirTemp(cache, ".dropped-load-"))(t)
		t.Cleanup(func() { testcheck.NoError(t, os.RemoveAll(kept)) })
		roots := dataroot.ForBase(testcheck.Must(filepath.Abs(kept))(t))
		testcheck.NoError(t, os.MkdirAll(roots.Models, 0o700))
		weights, inventory := residentModel(t, roots.Models)
		activateMeasured(t, roots.Store, recipe.TaskSeq2Seq, inventory, measuredContent(t, "overgo.seq2seq-input.v1", `{"text":"source","max_tokens":1}`))
		size := uint64(testcheck.Must(os.Stat(weights))(t).Size())
		testcheck.Must(os.ReadFile(weights))(t)
		if primed := residentBytes(t, weights); primed != size {
			t.Fatalf("the weights hold %d resident bytes of %d after a read of them; want all, the state an earlier cell leaves", primed, size)
		}
		atLoad := size
		capability := mediacapability.Capability{
			Resolve: func(context.Context, string, modelartifact.Identifier) (mediacapability.Source, error) {
				return mediacapability.Source{Inventory: inventory}, nil
			},
			Execute: func(context.Context, artifact.Repository, string, modelrecipe.CapabilityEvidenceSelection, string) (any, error) {
				atLoad = residentBytes(t, weights)
				return "measured", nil
			},
		}
		testcheck.NoError(t, measureCapability(t.Context(), roots.Store, "fixture-path", recipe.TaskSeq2Seq, capability, false))
		if atLoad != 0 {
			t.Errorf("the load began with %d of the weights' %d bytes resident; want none, dropped before its clock", atLoad, size)
		}
		if recorded := recordedLoadCaches(t, roots.Store); len(recorded) != 1 || recorded[0] != (recordedLoadCache{FileBytes: size}) {
			t.Errorf("the attempts record the page-cache states %+v; want one, of the weights' %d bytes and none resident", recorded, size)
		}
	})
	t.Run("inference", func(t *testing.T) {
		t.Parallel()
		directory, path, model, _, _ := measuredFixture(t)
		// A context that holds a longer prompt, so attempts are timed again on the model the first loaded.
		model.context = uint32(evaluation.PromptLengths[1] - 1)
		_, _, err := measureInference(t.Context(), directory, path, func(context.Context) (servedModel, error) { return model, nil })
		testcheck.NoError(t, err)
		size := uint64(testcheck.Must(os.Stat(path))(t).Size())
		recorded := recordedLoadCaches(t, directory)
		if len(recorded) < 2 || recorded[len(recorded)-1].FileBytes != size {
			t.Fatalf("the attempts record the page-cache states %+v, oldest last; want the first, which loaded the model, of its file's %d bytes", recorded, size)
		}
		for index, cache := range recorded[:len(recorded)-1] {
			if cache != (recordedLoadCache{}) {
				t.Errorf("attempt %d, timed again on the loaded model, records the page-cache state %+v; want none, as it loaded nothing", len(recorded)-index, cache)
			}
		}
	})
}

// residentModel writes a model of one tensor of several pages of weights in dir, its pages written back so a drop can
// put them out of memory, and returns its file and inventory.
func residentModel(t *testing.T, dir string) (string, modelartifact.Inventory) {
	t.Helper()
	// Pages of weights, so a drop of some and not others shows.
	const weightPages = 4
	values := make([]float32, weightPages*os.Getpagesize()/binary.Size(float32(0)))
	for index := range values {
		values[index] = float32(index)
	}
	var data bytes.Buffer
	testcheck.NoError(t, binary.Write(&data, binary.LittleEndian, values))
	src := gguftest.TempGGUF(t, "resident.gguf", nil, []gguf.TensorData{{
		Name: "weight", Shape: []uint64{uint64(len(values))}, Type: gguf.DTypeF32, Data: bytes.NewReader(data.Bytes()),
	}})
	path := filepath.Join(dir, "resident.gguf")
	file := testcheck.Must(os.Create(path))(t)
	_, err := file.Write(testcheck.Must(os.ReadFile(src))(t))
	testcheck.NoError(t, errors.Join(err, file.Sync(), file.Close()))
	model := testcheck.Must(gguf.Open(path))(t)
	defer model.Close()
	return path, testcheck.Must(modelartifact.FromGGUFContext(t.Context(), model, artifact.KindModel))(t)
}

// residentBytes is how many bytes of the file at path are in the page cache (processmeasure.PageCacheResident).
func residentBytes(t *testing.T, path string) uint64 {
	t.Helper()
	_, resident, err := processmeasure.PageCacheResident(path)
	testcheck.NoError(t, err)
	return resident
}

// recordedLoadCache is the page-cache state a serving attempt records its load started from, read by the field's
// stored name.
type recordedLoadCache struct {
	FileBytes     uint64 `json:"file_bytes"`
	ResidentBytes uint64 `json:"resident_bytes"`
}

// recordedLoadCaches are the page-cache states the serving attempts of the store at directory record, newest first.
func recordedLoadCaches(t *testing.T, directory string) []recordedLoadCache {
	t.Helper()
	reader := testcheck.Must(overgodb.OpenReadOnly(directory))(t)
	defer reader.Close()
	var recorded []recordedLoadCache
	decode := func(content []byte) (recordedLoadCache, error) {
		var attempt struct {
			LoadCache recordedLoadCache `json:"load_cache"`
		}
		return attempt.LoadCache, json.Unmarshal(content, &attempt)
	}
	if _, err := overgodb.VisitDecodedDocuments(t.Context(), reader, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{Kind: artifact.KindEvidence, MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema}},
		Order:     overgodb.DocumentNewestFirst,
	}, decode, func(_ overgodb.DocumentView, cache recordedLoadCache) error {
		recorded = append(recorded, cache)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return recorded
}
