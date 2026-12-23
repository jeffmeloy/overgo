//go:build modeltest

package mediacapability

import (
	"bytes"

	"encoding/json"
	"testing"

	"overgo/internal/artifact"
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

func installedFL2VA(t *testing.T, pictures ...artifact.Content) func(any) (any, error) {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := roots.References("minimax-h3", "74f340a66930dc5c")
	db := overgodbtest.Open(t, t.TempDir())
	if len(pictures) > 0 {
		testcheck.Must(db.Commit(t.Context(), artifact.Batch{Key: "test/clip-keyframes", Contents: pictures}))(t)
	}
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
	return func(clip any) (any, error) {
		return capability.Execute(t.Context(), db, root, selection, string(testcheck.Must(json.Marshal(clip))(t)))
	}
}
func fiveFrameClip(format latentvideo.ClipFormat) latentvideo.FL2VAClip {
	return latentvideo.FL2VAClip{Video: latentvideo.SourceVideo{Frames: 5, Channels: 3, Width: 32, Height: 32, Pixels: make([]float32, 5*3*32*32)}, Format: format}
}

func TestInstalledFL2VAOutput(t *testing.T) {
	run := installedFL2VA(t)
	clip := fiveFrameClip("webm")
	if _, err := run(clip); err == nil {
		t.Fatal("audio recipe accepted missing latent")
	}
	clip.AudioLatent = make([]float32, 8*64)
	first := capabilityruntime.Unwrap(testcheck.Must(run(clip))(t)).(latentvideo.EncodedVideo)
	again := capabilityruntime.Unwrap(testcheck.Must(run(clip))(t)).(latentvideo.EncodedVideo)
	if first.MediaType != media.WebMMediaType || first.Frames != 5 || first.FPS != 24 || !bytes.Equal(first.Data, again.Data) || !again.Encoding.IsZero() {
		t.Fatal("packed video execution or replay differs")
	}
}

func TestFL2VACompiledGeneration(t *testing.T) {
	keyframe := func(offset int) artifact.Content {
		data := encodePNG(t, 96, 128, func(x, y, c int) uint8 { return uint8(x + y*(c+1) + offset) })
		return testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: media.PNGMediaType, Schema: "test/keyframe"}.OwnedContentBytes(data))(t)
	}
	first, last := keyframe(0), keyframe(64)
	run := installedFL2VA(t, first, last)
	clip := map[string]any{"prompt": "A red cup on the table.", "seed": 42, "width": 128, "height": 96, "frames": 5, "steps": 4, "start_image": first.Descriptor.ID, "end_image": last.Descriptor.ID, "output_format": "webm"}
	out := capabilityruntime.Unwrap(testcheck.Must(run(clip))(t)).(latentvideo.EncodedVideo)
	frames := testcheck.Must(media.DecodeEncodedVideo(t.Context(), out.Data, "", 24, 6))(t)
	if out.MediaType != media.WebMMediaType || out.FPS != 24 || len(frames) != 5 || frames[0].Bounds().Dx() != 128 || frames[0].Bounds().Dy() != 96 {
		t.Fatalf("unexpected clip %s %d fps %d frames", out.MediaType, out.FPS, len(frames))
	}
	// RFC 7845, Opus identification header, version 1 and two channels.
	if !bytes.Contains(out.Data, []byte("OpusHead\x01\x02")) {
		t.Fatal("missing stereo Opus header")
	}
	var changed int
	for y := range 96 {
		for x := range 128 {
			if frames[0].At(x, y) != frames[4].At(x, y) {
				changed++
			}
		}
	}
	if changed == 0 {
		t.Fatal("frozen clip")
	}
	t.Logf("generated %d bytes, %d pixels changed between endpoints", len(out.Data), changed)
	// Exercise the other delivery path with pixels and an audio latent.
	// The two formats share the sampler, so only run it once.
	mp4 := fiveFrameClip("mp4")
	mp4.AudioLatent = make([]float32, 8*64)
	video := capabilityruntime.Unwrap(testcheck.Must(run(mp4))(t)).(latentvideo.EncodedVideo)
	if video.MediaType != media.MP4MediaType || video.Frames != 5 || !bytes.Contains(video.Data, []byte("mp4a")) {
		t.Fatal("missing MP4 video or AAC audio track")
	}
}
