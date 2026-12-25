package servingtest

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestResolveActiveGGUFStagesNothingUnderTheDataRoot holds ResolveActiveGGUFWithPolicy, given a model under
// OVERGO_DATA_ROOT, to staging it in the test's own temporary folder (overgodbtest.ScratchDataRoot): the data root is
// left as it was, and a model of invalid bytes is refused by its inspection, not by its staging. It had staged into the
// data root's scratch so its hard links crossed no device (SQA-622, store-pins/staging).
func TestResolveActiveGGUFStagesNothingUnderTheDataRoot(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	testcheck.NoError(t, store.Close())
	dataRoot := filepath.Dir(roots.Store)
	t.Setenv(dataroot.Env, dataRoot)
	modelPath := filepath.Join(roots.Models, "not-a-gguf.gguf")
	testcheck.NoError(t, os.WriteFile(modelPath, []byte("not-gguf"), 0o600))
	modelDir := filepath.Join(roots.Models, "not-a-safetensors-dir")
	testcheck.NoError(t, os.MkdirAll(modelDir, 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(modelDir, "config.json"), []byte("{}"), 0o600))
	before := testcheck.Tree(t, dataRoot)
	for _, target := range []string{modelPath, modelDir} {
		_, err := ResolveActiveGGUFWithPolicy(
			t, target, recipe.PlacementHybrid, modelrecipe.DecodeSessionRequest, recipe.ResidencyDeviceNative,
		)
		if err == nil {
			t.Fatalf("ResolveActiveGGUFWithPolicy(%s) accepted invalid model bytes", target)
		}
		if strings.Contains(err.Error(), "overgodbtest: link") {
			t.Fatalf("ResolveActiveGGUFWithPolicy(%s) failed staging: %v", target, err)
		}
	}
	if after := testcheck.Tree(t, dataRoot); !slices.Equal(after, before) {
		t.Fatalf("staging made %v under the data root, which held %v", after, before)
	}
}

// splitServingFixture writes the hermetic llama fixture as a two-shard split GGUF in the models folder of a data root
// of its own, which the test takes as the live one, and returns its first shard.
func splitServingFixture(t *testing.T) string {
	t.Helper()
	roots, store := overgodbtest.DataRoot(t)
	testcheck.NoError(t, store.Close())
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	source := testcheck.Must(gguf.Open(testutil.HermeticLlamaGGUF(t, 32)))(t)
	defer source.Close()
	name := func(index, count uint16) string {
		return filepath.Join(roots.Models, fmt.Sprintf("split-%05d-of-%05d.gguf", index+1, count))
	}
	testcheck.NoError(t, source.WriteSplit(func(index, count uint16) (io.WriteCloser, error) {
		return os.Create(name(index, count))
	}, gguf.SplitOptions{MaxTensors: len(source.Tensors) - 1}))
	return name(0, 2)
}

// TestFixtureReusesShardClaimsWithoutSkippingVerification resolves a split fixture through its staged links.
// Publication reuses a known shard and resolution carries each identity that publication found, in
// shard order, so a resolved program carries one claim per shard for its taker to prove before serving. The proof
// (modelartifact.VerifyClaims, the host's and the fallback's pass) reads each shard once and refuses a shard tampered in
// place, replaced by other bytes or exchanged with its neighbour after resolution.
func TestFixtureReusesShardClaimsWithoutSkippingVerification(t *testing.T) {
	resolve := func(t *testing.T) (*gguf.File, []artifact.ID) {
		t.Helper()
		path := splitServingFixture(t)
		hashed := testcheck.Must(modelartifact.FromGGUFPath(t.Context(), path, nil))(t)
		loaded := testcheck.Must(ResolveActiveGGUFWithPolicy(
			t, path, recipe.PlacementHost, modelrecipe.DecodeSessionRequest, recipe.ResidencyHostReference,
		))(t)
		file, _, _, _, _, claims, err := loaded.Take()
		testcheck.NoError(t, err)
		t.Cleanup(func() { testcheck.NoError(t, file.Close()) })
		var published []artifact.ID
		for _, component := range hashed.Components {
			published = append(published, component.ID)
		}
		if len(file.SourcePaths()) != len(published) || !slices.Equal(claims, published) {
			t.Fatalf("resolution of %d shards claimed %v, want publication's identities %v", len(file.SourcePaths()), claims, published)
		}
		return file, claims
	}
	refused := func(t *testing.T, file *gguf.File, claims []artifact.ID) {
		t.Helper()
		if err := modelartifact.VerifyClaims(t.Context(), file, claims); !errors.Is(err, artifact.ErrContentMismatch) {
			t.Fatalf("the proof of changed shards returned %v, want %v", err, artifact.ErrContentMismatch)
		}
	}
	t.Run("staged claim still needs proof", func(t *testing.T) {
		path := splitServingFixture(t)
		t.Setenv(dataroot.Env, "") // Exercise staging a model outside the declared source root.
		memo := testcheck.Must(ModelMemo())(t)
		id, _, err := memo.Identify(t.Context(), path, artifact.KindTensorSet)
		testcheck.NoError(t, err)
		loaded := testcheck.Must(ResolveActiveGGUFWithPolicy(
			t, path, recipe.PlacementHost, modelrecipe.DecodeSessionRequest, recipe.ResidencyHostReference,
		))(t)
		file, _, _, _, _, claims, err := loaded.Take()
		testcheck.NoError(t, err)
		defer file.Close()
		if len(claims) == 0 || claims[0] != id {
			t.Fatalf("staged shard lost the source claim %v: %v", id, claims)
		}
		// Change the staged bytes after claiming them, before the load proves them.
		path = file.SourcePaths()[0]
		info := testcheck.Must(os.Stat(path))(t)
		data := testcheck.Must(os.ReadFile(path))(t)
		data[len(data)-1] ^= 1
		testcheck.NoError(t, os.WriteFile(path, data, info.Mode()))
		testcheck.NoError(t, os.Chtimes(path, info.ModTime(), info.ModTime()))
		refused(t, file, claims)
	})
	t.Run("intact", func(t *testing.T) {
		file, claims := resolve(t)
		testcheck.NoError(t, modelartifact.VerifyClaims(t.Context(), file, claims))
	})
	t.Run("tampered", func(t *testing.T) {
		file, claims := resolve(t)
		shard := file.SourcePaths()[1]
		data := testcheck.Must(os.ReadFile(shard))(t)
		data[len(data)-1] ^= 1
		testcheck.NoError(t, os.WriteFile(shard, data, 0o600))
		refused(t, file, claims)
	})
	t.Run("replaced", func(t *testing.T) {
		file, claims := resolve(t)
		shard := file.SourcePaths()[1]
		data := testcheck.Must(os.ReadFile(shard))(t)
		data[len(data)-1] ^= 1
		replacement := shard + ".new"
		testcheck.NoError(t, os.WriteFile(replacement, data, 0o600))
		testcheck.NoError(t, os.Rename(replacement, shard))
		refused(t, file, claims)
	})
	t.Run("reordered", func(t *testing.T) {
		file, claims := resolve(t)
		paths := file.SourcePaths()
		held := paths[0] + ".held"
		testcheck.NoError(t, os.Rename(paths[0], held))
		testcheck.NoError(t, os.Rename(paths[1], paths[0]))
		testcheck.NoError(t, os.Rename(held, paths[1]))
		refused(t, file, claims)
	})
}
