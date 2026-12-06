package servingtest

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// TestResolveActiveGGUFStagesUnderDataRootScratch holds ResolveActiveGGUFWithPolicy
// to staging models that live under OVERGO_DATA_ROOT inside that root's same-volume
// scratch folder so os.Link succeeds without copying multi-gigabyte GGUFs into /tmp.
func TestResolveActiveGGUFStagesUnderDataRootScratch(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	testcheck.NoError(t, store.Close())
	dataRoot := filepath.Dir(roots.Store)
	t.Setenv(dataroot.Env, dataRoot)

	// Point OS temp directories at a missing path so any fallback to os.TempDir fails
	// before reaching GGUF inspection.
	missingTmp := filepath.Join(t.TempDir(), "missing-tmp")
	t.Setenv("TMPDIR", missingTmp)
	t.Setenv("TMP", missingTmp)
	t.Setenv("TEMP", missingTmp)

	modelPath := filepath.Join(roots.Models, "not-a-gguf.gguf")
	testcheck.NoError(t, os.WriteFile(modelPath, []byte("not-gguf"), 0o600))
	modelDir := filepath.Join(roots.Models, "not-a-safetensors-dir")
	testcheck.NoError(t, os.MkdirAll(modelDir, 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(modelDir, "config.json"), []byte("{}"), 0o600))

	for _, target := range []string{modelPath, modelDir} {
		_, err := ResolveActiveGGUFWithPolicy(
			t, target, recipe.PlacementHybrid, modelrecipe.DecodeSessionRequest, recipe.ResidencyDeviceNative,
		)
		if err == nil {
			t.Fatalf("ResolveActiveGGUFWithPolicy(%s) accepted invalid model bytes", target)
		}
		if strings.Contains(err.Error(), "missing-tmp") || strings.Contains(err.Error(), "copy_file_range") {
			t.Fatalf("ResolveActiveGGUFWithPolicy(%s) failed staging: %v", target, err)
		}
		if target == modelDir && !strings.Contains(err.Error(), roots.Scratch()) {
			t.Fatalf("ResolveActiveGGUFWithPolicy(%s) error %q does not reference scratch %s", target, err, roots.Scratch())
		}
	}
}
