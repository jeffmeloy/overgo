package discovery

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// TestPresencePrefersComponentInsideManifestDirectory verifies that two models
// sharing identical content-addressed component bytes (such as a shared VAE or
// CLIP vision encoder) each resolve their serving location inside their own
// registered model directory so LocationName names each model distinctly.
func TestPresencePrefersComponentInsideManifestDirectory(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	root := roots.Models

	register := func(name string, unique float32) artifact.ID {
		t.Helper()
		dir := filepath.Join(root, name)
		testcheck.NoError(t, os.MkdirAll(filepath.Join(dir, "clip_vision"), 0o755))
		testcheck.NoError(t, os.MkdirAll(filepath.Join(dir, "diffusion_models"), 0o755))
		clip := filepath.Join(dir, "clip_vision", "clip_vision_h.safetensors")
		denoiser := filepath.Join(dir, "diffusion_models", "model.safetensors")
		testcheck.NoError(t, safetensors.Save(clip, map[string][]float32{"shared": {1, 2}}, map[string][]int{"shared": {2}}, nil))
		testcheck.NoError(t, safetensors.Save(denoiser, map[string][]float32{"w": {unique}}, map[string][]int{"w": {1}}, nil))
		inv := testcheck.Must(modelartifact.FromFiles(t.Context(), dir, []modelartifact.FileSpec{
			{Path: clip, Name: "clip_vision/weights", Role: artifact.ComponentWeights},
			{Path: denoiser, Name: "denoiser/weights", Role: artifact.ComponentWeights},
		}, nil))(t)
		batch := testcheck.Must(inv.Batch("test/" + name))(t)
		testcheck.Must(artifact.CommitBatch(ctx, store, batch))(t)
		return inv.Manifest.ID
	}

	inpID := register("Wan2.1-Fun-1.3B-InP", 1)
	camID := register("Wan2.1-Fun-1.3B-Camera", 2)

	memo := LoadMemo(ctx, store)
	identities := map[string]fileIdentity{}
	for _, tc := range []struct {
		id   artifact.ID
		want string
	}{
		{inpID, "Wan2.1-Fun-1.3B-InP"},
		{camID, "Wan2.1-Fun-1.3B-Camera"},
	} {
		manifest, ok, err := store.Manifest(ctx, tc.id)
		testcheck.NoError(t, err)
		if !ok {
			t.Fatalf("manifest %s absent", tc.id)
		}
		location, present, err := presence(ctx, store, store.DataRoots(), manifest, identities, memo)
		testcheck.NoError(t, err)
		if !present {
			t.Fatalf("%s marked absent", tc.want)
		}
		if got := LocationName(location); got != tc.want {
			t.Fatalf("%s location %q -> LocationName = %q, want %q", tc.want, location, got, tc.want)
		}
	}
}
