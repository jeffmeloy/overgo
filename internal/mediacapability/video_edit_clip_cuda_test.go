//go:build modeltest

package mediacapability

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"image/gif"
	"os"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/modeltest"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestVideoEditClipActivation proves the clip form end to end on the real
// LiveEdit artifact: a GIF clip committed to the store, a request naming
// only a prompt, a seed and that clip's artifact id, the capability
// resolving the declared edit schedule, the text context through the Wan
// text pipeline and the pixels from the clip, and the resident second run
// replaying the first edit.
func TestVideoEditClipActivation(t *testing.T) {
	edit := modeltest.Directory(t, "LiveEdit")
	wan, checkpoint := latentvideo.LiveEditArtifacts(edit)
	for _, required := range []string{checkpoint, latentvideo.WanTextConditioningSpec(wan, 1).EncoderCheckpoint} {
		_, err := os.Stat(required)
		testcheck.NoError(t, err)
	}
	wantWidth, wantHeight, err := latentvideo.EditSourceSize(edit)
	testcheck.NoError(t, err)
	profile := testcheck.Must(latentvideo.ResolveProfile(wan))(t)
	profileContent := testcheck.Must(profile.Content())(t)
	modelID := testutil.ArtifactID(t, artifact.KindModel, "liveedit-clip-activation")
	definition := testcheck.Must(modelrecipe.ReferenceVideoEditDefinition(modelID, profile.ID))(t)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	store := overgodbtest.Open(t, t.TempDir())
	publishArtifactExtent(t, store, modelID, edit)
	// 21 source frames are 6 latent frames: two chunks of the declared
	// three, inside the local attention history.
	clip := syntheticClipContent(t, 21, 16, 32)
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key: "test/video-edit-clip", Contents: []artifact.Content{profileContent, clip},
	}); err != nil {
		t.Fatal(err)
	}
	raw := testcheck.Must(json.Marshal(latentvideo.ReferenceEditRequest{
		Prompt: "a red fox licking a vanilla ice cream cone on a snowy pine forest trail",
		Seed:   7, SourceArtifact: clip.Descriptor.ID,
	}))(t)
	capability := testVideoCapability(t)
	execution := modelrecipetest.CandidateExecution(t, store, program)
	var firstHash string
	for run := 1; run <= 2; run++ {
		output := testcheck.Must(capability.Execute(t.Context(), store, edit, execution, string(raw)))(t)
		video, ok := capabilityruntime.Unwrap(output).(latentvideo.EncodedVideo)
		if !ok {
			t.Fatalf("video output type=%T", output)
		}
		animation := testcheck.Must(gif.DecodeAll(bytes.NewReader(video.Data)))(t)
		if video.MediaType != media.GIFMediaType || video.Frames != 21 || len(animation.Image) != 21 ||
			video.Height != wantHeight || video.Width != wantWidth || video.ResidentRun != residentRun(run) {
			t.Fatalf("run %d video=%+v decoded_frames=%d want=%dx%d", run, video, len(animation.Image), wantWidth, wantHeight)
		}
		hash := sha256.Sum256(video.Data)
		encodedHash := hex.EncodeToString(hash[:])
		if run == 1 {
			firstHash = encodedHash
		} else if encodedHash != firstHash {
			t.Fatalf("resident replay hash=%s want=%s", encodedHash, firstHash)
		}
		t.Logf("LiveEdit clip activation run=%d gif=%dB hash=%s changed=%d", run, len(video.Data), encodedHash, video.ChangedPixels)
	}
}

// syntheticClipContent encodes a moving gradient as the production GIF the
// page would attach: frames x height x width, signed-unit planar pixels.
func syntheticClipContent(t testing.TB, frames, height, width int) artifact.Content {
	t.Helper()
	encoder := testcheck.Must(latentvideo.NewGIFEncoder(16, latentvideo.SignedUnitPixels))(t)
	plane := height * width
	for frame := range frames {
		values := make([]float32, media.RGBChannels*plane)
		for channel := range media.RGBChannels {
			for y := range height {
				for x := range width {
					values[channel*plane+y*width+x] = float32((x+y+frame*2+channel*5)%width)/float32(width)*2 - 1
				}
			}
		}
		testcheck.NoError(t, encoder.Add(frame, values, height, width))
	}
	video := testcheck.Must(encoder.Finish())(t)
	content := testcheck.Must(latentvideo.VideoContent(video))(t)
	return content
}
