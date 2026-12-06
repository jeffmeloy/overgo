//go:build modeltest

package mediacapability

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"image/gif"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/latentvideo"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/modeltest"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestVideoProductionActivation(t *testing.T) {
	wan := modeltest.Directory(t, "Wan2.1-T2V-1.3B")
	edit := modeltest.Directory(t, "LiveEdit")
	profile := testcheck.Must(latentvideo.ResolveProfile(wan))(t)
	profileContent := testcheck.Must(profile.Content())(t)
	modelID := testutil.ArtifactID(t, artifact.KindModel, "liveedit-production-activation")
	definition := testcheck.Must(modelrecipe.ReferenceVideoEditDefinition(modelID, profile.ID))(t)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	store := overgodbtest.Open(t, t.TempDir())
	publishArtifactExtent(t, store, modelID, edit)
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key: "test/video-profile", Contents: []artifact.Content{profileContent},
	}); err != nil {
		t.Fatal(err)
	}

	base := testcheck.Must(latentvideo.LoadDenoiserConfig(wan, profile.Policy))(t)
	sigmas := testcheck.Must(latentvideo.CompileEditFlowSigmas(latentvideo.EditFlowConfig{
		InferenceSteps: 2, TrainTimesteps: profile.Policy.NumTrainTimesteps,
		Shift: 5, SigmaMin: 0, SigmaMax: 1, ExtraStep: true,
	}, []int64{900}))(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	request := latentvideo.ReferenceEditRequest{
		Condition: latentvideo.ReferenceEditCondition{
			TextContext:  readVideoF32(t, testcheck.FixturePath(t, "fixtures/wan/raw/g1_cond_context.f32le"), base.TextLen*base.Dim),
			InitialNoise: readVideoInitialNoise(t), FramesPerChunk: 1, LocalAttention: 1,
			Timesteps: []int64{900}, Sigmas: sigmas, ContextTimestep: 0,
		},
		Source: latentvideo.SourceVideo{
			Pixels:   loadVideoSourceCrops(t, filepath.Join(filepath.Dir(roots.Store), "build", "latentvideo", "current_prod50", "frame_00.f32le"), 5, 16, 32),
			Channels: 3, Frames: 5, Height: 16, Width: 32,
		},
	}
	raw := testcheck.Must(json.Marshal(request))(t)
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
		if video.MediaType != "image/gif" || video.Frames != 5 || len(animation.Image) != 5 ||
			video.Height != 16 || video.Width != 32 || video.ResidentRun != residentRun(run) {
			t.Fatalf("run %d video=%+v decoded_frames=%d", run, video, len(animation.Image))
		}
		hash := sha256.Sum256(video.Data)
		encodedHash := hex.EncodeToString(hash[:])
		if run == 1 {
			firstHash = encodedHash
		} else if encodedHash != firstHash {
			t.Fatalf("resident replay hash=%s want=%s", encodedHash, firstHash)
		}
		t.Logf("LiveEdit production activation run=%d gif=%dB hash=%s changed=%d", run, len(video.Data), encodedHash, video.ChangedPixels)
	}
}

// testVideoCapability returns a video capability whose idle sessions and card
// encoders are released when the test ends so GPU memory is not retained across
// tests in the same package binary.
func testVideoCapability(t testing.TB) Capability {
	t.Helper()
	t.Cleanup(func() {
		if _, err := capabilityruntime.ReleaseIdleSessions(context.Background()); err != nil {
			t.Error(err)
		}
	})
	return videoCapability()
}

func readVideoF32(t testing.TB, path string, elements int) []float32 {
	t.Helper()
	raw := testcheck.Must(os.ReadFile(path))(t)
	if len(raw) != elements*4 {
		t.Fatalf("float fixture bytes=%d want=%d", len(raw), elements*4)
	}
	values := make([]float32, elements)
	for index := range values {
		values[index] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*index:]))
	}
	return values
}

func readVideoInitialNoise(t testing.TB) []float32 {
	t.Helper()
	raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/wan/g4_denoise.json")))(t)
	var fixture struct {
		Final struct {
			Values []float32 `json:"values"`
		} `json:"final_latent"`
	}
	testcheck.NoError(t, json.Unmarshal(raw, &fixture))
	if len(fixture.Final.Values) != 16*2*2*4 {
		t.Fatalf("initial noise elements=%d", len(fixture.Final.Values))
	}
	return fixture.Final.Values
}

func loadVideoSourceCrops(t testing.TB, path string, frames, height, width int) []float32 {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("UNAVAILABLE: retained real Wan frame: %v", err)
	}
	const sourceHeight, sourceWidth = 480, 832
	if len(raw) != 3*sourceHeight*sourceWidth*4 {
		t.Fatalf("real source bytes=%d", len(raw))
	}
	output := make([]float32, 3*frames*height*width)
	for channel := range 3 {
		for frame := range frames {
			originY, originX := 32*frame, 48*frame
			for y := range height {
				for x := range width {
					source := channel*sourceHeight*sourceWidth + (originY+y)*sourceWidth + originX + x
					target := ((channel*frames+frame)*height+y)*width + x
					output[target] = math.Float32frombits(binary.LittleEndian.Uint32(raw[source*4:]))
				}
			}
		}
	}
	return output
}

// publishArtifactExtent publishes the model fixture with the real on-disk
// extent of its backing path. Session-resource planning refuses a component
// artifact with no size, so the fixture measures the bytes it stands in for
// rather than inventing a figure.
func publishArtifactExtent(t testing.TB, repository artifact.Repository, id artifact.ID, path string) {
	t.Helper()
	var total uint64
	err := filepath.WalkDir(path, func(_ string, entry os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if entry.IsDir() {
			return nil
		}
		info, err := entry.Info()
		if err != nil {
			return err
		}
		total += uint64(info.Size())
		return nil
	})
	testcheck.NoError(t, err)
	if total == 0 {
		t.Fatalf("artifact backing path %s holds no bytes", path)
	}
	if _, err := repository.Commit(context.Background(), artifact.Batch{
		Key: "test/artifact/" + id.String(), Artifacts: []artifact.Descriptor{{ID: id, Size: total}},
	}); err != nil {
		t.Fatal(err)
	}
}

// residentRun is the resident-session run a produced clip records: the
// first execution produces the clip in session one, and an identical
// request afterwards replays the recorded artifact, which carries no
// resident run of its own.
func residentRun(run int) int {
	if run == 1 {
		return 1
	}
	return 0
}
