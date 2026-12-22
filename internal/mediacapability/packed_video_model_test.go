//go:build modeltest

package mediacapability

import (
	"bytes"
	"encoding/json"
	"testing"

	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

func TestInstalledFL2VAOutput(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := roots.References("minimax-h3", "74f340a66930dc5c")
	db := overgodbtest.Open(t, t.TempDir())
	capability := Catalog()[recipe.TaskVideoGen]
	source := testcheck.Must(discovery.Identified(t.Context(), db, root, capability.Resolve))(t)
	// The read-only pin resolves outside the scratch store. Publish the
	// manifests and pass the root directly without registering a location.
	source.Inventory.Locations = nil
	_, def, err := PrepareSource(t.Context(), db, recipe.TaskVideoGen, source)
	testcheck.NoError(t, err)
	for i, digest := range []string{"7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522", "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"} {
		id, ok := def.Dependency(recipe.DependencyModel, uint32(3+i))
		m, found, err := db.Manifest(t.Context(), id)
		testcheck.NoError(t, err)
		if !ok || !found || len(m.Components) != 1 || m.Components[0].Artifact.DigestHex() != digest {
			t.Fatalf("wrong installed VAE in slot %d", 3+i)
		}
	}
	program := testcheck.Must(modelrecipe.CompileCapability(def))(t)
	selection := modelrecipetest.CandidateExecution(t, db, program)
	clip := latentvideo.FL2VAClip{Video: latentvideo.SourceVideo{Frames: 5, Channels: 3, Width: 32, Height: 32, Pixels: make([]float32, 5*3*32*32)}, Format: "webm"}
	run := func() (any, error) {
		return capability.Execute(t.Context(), db, root, selection, string(testcheck.Must(json.Marshal(clip))(t)))
	}
	if _, err := run(); err == nil {
		t.Fatal("audio recipe accepted missing latent")
	}
	clip.AudioLatent = make([]float32, 8*64)
	first := capabilityruntime.Unwrap(testcheck.Must(run())(t)).(latentvideo.EncodedVideo)
	again := capabilityruntime.Unwrap(testcheck.Must(run())(t)).(latentvideo.EncodedVideo)
	if first.MediaType != media.WebMMediaType || first.Frames != 5 || first.FPS != 24 || !bytes.Equal(first.Data, again.Data) || !again.Encoding.IsZero() {
		t.Fatal("packed video execution or replay differs")
	}
}
