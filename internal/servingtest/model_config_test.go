package servingtest

import (
	"errors"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gguf"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAConvertedModelsConfigRecordsInAFreshStore holds a converted model's config, recorded into a fresh store of the
// test's own, to being recorded and read back for the model (store-pins/mixed): its record names the model as its
// lineage parent, which RecordModelConfig registers first, where the record alone is refused as naming an unknown
// parent. Four moved card tests had recorded E4B's and gemma-4-12B's configs alone.
func TestAConvertedModelsConfigRecordsInAFreshStore(t *testing.T) {
	t.Parallel()
	file := testcheck.Must(gguf.Open(testutil.HermeticLlamaGGUF(t, 32)))(t)
	model, err := modelartifact.FromGGUFContext(t.Context(), file, artifact.KindModel)
	testcheck.NoError(t, errors.Join(err, file.Close()))
	source := t.TempDir()
	testcheck.WriteTextFile(t, source, "generation_config.json", `{"bos_token_id": 1, "eos_token_id": 2}`)
	_, alone := overgodbtest.DataRoot(t)
	if _, _, err := modelartifact.RecordModelConfig(t.Context(), alone, source, model.Manifest.ID); err == nil {
		t.Fatal("a fresh store recorded a model config whose model it does not know")
	}
	_, store := overgodbtest.DataRoot(t)
	RecordModelConfig(t, store, model, source)
	config, found, err := modelrecipe.ResolveModelConfig(t.Context(), store, model.Manifest.ID)
	testcheck.NoError(t, err)
	if !found || config.Generation == nil || len(config.Generation.EOSTokens) != 1 || config.Generation.EOSTokens[0] != 2 {
		t.Fatalf("the recorded config reads %+v (found %t)", config, found)
	}
	RecordModelConfig(t, store, model, filepath.Clean(source))
}
