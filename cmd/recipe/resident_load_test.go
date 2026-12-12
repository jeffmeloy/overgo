package main

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/discovery"
	"overgo/internal/fsatomic/fsatomictest"
	"overgo/internal/mediacapability"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/textgeneration"
	"overgo/internal/workflowruntime"
)

// TestATimedLoadFindsItsModelResident holds a cell's command to the condition a load reading is taken under
// (runrecord.PhaseLoad): the model's weights are in memory when the load's clock starts. The weights are judged once,
// as a cycle's earlier pass judges them, so the store's memo remembers them, and are then put out of the page cache, as
// the larger models a cycle runs between a small cell's attempts put them out. `recipe measure` then names the model
// and loads it through the capability runtime's timed load (capabilityruntime.JSONScalar), whose loader here reads,
// as it starts, how much of the weights the page cache holds. A memo that answered for the hash and read nothing left
// needle's load reading its weights from disk, 19 ms rising to 40 (resident-load).
func TestATimedLoadFindsItsModelResident(t *testing.T) {
	t.Parallel()
	roots, created := overgodbtest.DataRoot(t)
	testcheck.NoError(t, created.Close())
	directory := roots.Store
	inventory := measuredModel(t, roots.Models)
	activateMeasured(t, directory, recipe.TaskSeq2Seq, inventory, measuredContent(t, "overgo.seq2seq-input.v1", `{"text":"source","max_tokens":1}`))
	// Weights of many pages, so a part left out of memory shows as one.
	const weightsBytes = 8 << 20
	weights := filepath.Join(roots.Models, "model.safetensors")
	file := testcheck.Must(os.Create(weights))(t)
	testcheck.Must(file.Write(bytes.Repeat([]byte("weights."), weightsBytes/len("weights."))))(t)
	testcheck.NoError(t, errors.Join(file.Sync(), file.Close()))
	resolve := func(ctx context.Context, _ string, identify modelartifact.Identifier) (mediacapability.Source, error) {
		_, _, err := identify(ctx, weights, artifact.KindTensorSet)
		return mediacapability.Source{Inventory: inventory}, err
	}
	store := testcheck.Must(overgodb.Open(directory))(t)
	_, err := discovery.Identified(t.Context(), store, "fixture-path", resolve)
	testcheck.NoError(t, errors.Join(err, store.Close()))

	testcheck.NoError(t, fsatomictest.Evict(weights))
	if held, _ := residentPages(t, weights); held != 0 {
		testskip.NotApplicable(t, "the temporary folder "+filepath.Dir(weights)+" keeps a file's pages in memory after they are put out (a tmpfs does), so no load here can find them absent")
	}
	var held, pages int
	execute := capabilityruntime.JSONScalar[textgeneration.Request, *decodingModel, string](
		"seq2seq", textgeneration.Validate,
		func(context.Context, artifact.Repository, string, recipe.Program, textgeneration.Request) (*decodingModel, error) {
			held, pages = residentPages(t, weights)
			return &decodingModel{}, nil
		},
		func(runtime *workflowruntime.Runtime, modelID artifact.ID, model *decodingModel) error {
			return workflowruntime.RegisterJSONPipeline(
				runtime, modelID, artifact.JSONContract(artifact.KindFile, "overgo.fixture-seq2seq-text.v1"),
				modelrecipe.ModuleSeq2SeqEncode, func(request textgeneration.Request) (int, error) { return request.MaxTokens, nil },
				modelrecipe.ModuleSeq2SeqPrepare, func(limit int) (int, error) { return limit, nil },
				modelrecipe.ModuleSeq2SeqSelect, func(int) (string, error) { return "selected", nil },
			)
		},
	)
	capability := mediacapability.Capability{Resolve: resolve, Execute: execute}
	testcheck.NoError(t, measureCapability(t.Context(), directory, "fixture-path", recipe.TaskSeq2Seq, capability, false))
	if pages == 0 || held != pages {
		t.Fatalf("the timed load found %d of the %d pages of its weights in memory; want all of them", held, pages)
	}
}

// residentPages is how many of the pages of the file at path the page cache holds, of how many it has
// (fsatomictest.ResidentPages).
func residentPages(t *testing.T, path string) (held, pages int) {
	t.Helper()
	held, pages, err := fsatomictest.ResidentPages(path)
	testcheck.NoError(t, err)
	return held, pages
}
