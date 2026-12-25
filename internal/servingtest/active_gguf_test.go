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

// TestFixtureCarriesPublicationsClaims resolves a split fixture in place and staged outside the declared source root.
// Publication reads each shard, or knows it, and the resolved program names every shard as publication did, in shard
// order, without reading it again: its taker's check finds shards exchanged after resolution.
func TestFixtureCarriesPublicationsClaims(t *testing.T) {
	for name, held := range map[string]bool{"in place": true, "staged": false} {
		t.Run(name, func(t *testing.T) {
			path := splitServingFixture(t)
			hashed := testcheck.Must(modelartifact.FromGGUFPath(t.Context(), path, nil))(t)
			if !held {
				t.Setenv(dataroot.Env, "")
			}
			loaded := testcheck.Must(ResolveActiveGGUFWithPolicy(
				t, path, recipe.PlacementHost, modelrecipe.DecodeSessionRequest, recipe.ResidencyHostReference,
			))(t)
			if _, read := loaded.Hashed(); read {
				t.Fatal("resolution read a shard publication had read")
			}
			file, _, _, _, _, claims, err := loaded.Take()
			testcheck.NoError(t, err)
			defer file.Close()
			paths := file.SourcePaths()
			if len(claims) != len(paths) || len(claims) != len(hashed.Components) {
				t.Fatalf("resolution of %d shards claimed %v, want publication's %v", len(paths), claims, hashed.Components)
			}
			for index, claim := range claims {
				if claim.ID != hashed.Components[index].ID || claim.Path != paths[index] {
					t.Fatalf("claim %d = %+v, want %s at %s", index, claim, hashed.Components[index].ID, paths[index])
				}
			}
			testcheck.NoError(t, modelartifact.VerifyClaims(t.Context(), file, claims))
			aside := paths[0] + ".held"
			testcheck.NoError(t, os.Rename(paths[0], aside))
			testcheck.NoError(t, os.Rename(paths[1], paths[0]))
			testcheck.NoError(t, os.Rename(aside, paths[1]))
			if err := modelartifact.VerifyClaims(t.Context(), file, claims); !errors.Is(err, artifact.ErrContentMismatch) {
				t.Fatalf("the check of exchanged shards returned %v, want %v", err, artifact.ErrContentMismatch)
			}
		})
	}
}
