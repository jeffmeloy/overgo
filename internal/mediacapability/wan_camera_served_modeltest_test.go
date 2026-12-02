//go:build modeltest

package mediacapability

import (
	"bytes"
	"encoding/json"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/dataroot"
	"overgo/internal/heldfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAServedRequestMovesTheCamera serves Wan2.1-Fun-1.3B-Camera through
// ModelSessionDirector and heldfile.Session:
//  1. Workbench controls expose start_image, camera_move (choices read from
//     latentvideo.WanCameraMoves), camera_speed, and the wan-fun-camera preset.
//  2. An unlisted camera move is refused before loading any model file.
//  3. Serving "Zoom In" and then "Pan Right" on the same resident session
//     re-reads no model file on request 2 and meets both ComfyUI recorded
//     frame floors (pass-1 vs seed-2).
func TestAServedRequestMovesTheCamera(t *testing.T) {
	cudatest.Require(t)
	ctx := t.Context()
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.StoreModels, declared.Name)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")
	inputsDir := filepath.Join(refRoot, "inputs")

	// 1. Workbench controls expose camera_move from the shared move list.
	controls, refusal := Controls(modelrecipe.ModuleLatentVideoPrepare, wanRoot)
	if refusal != "" {
		t.Fatal(refusal)
	}
	byName := map[string]Control{}
	for _, c := range controls {
		byName[c.Name] = c
	}
	if start, ok := byName["start_image"]; !ok || start.Type != ControlArtifact || start.Media != "image" || start.Label != "start picture" {
		t.Fatalf("workbench start_image = %+v, want image artifact labelled start picture", start)
	}
	if move, ok := byName["camera_move"]; !ok || !slices.Equal(move.Choices, latentvideo.WanCameraMoves()) {
		t.Fatalf("workbench camera_move choices = %v, want %v", move.Choices, latentvideo.WanCameraMoves())
	}
	if speed, ok := byName["camera_speed"]; !ok || speed.Type != ControlNumber {
		t.Fatalf("workbench camera_speed = %+v, want number control", speed)
	}
	presetCtrl, ok := byName[presetControl]
	if !ok || !slices.Contains(presetCtrl.Choices, latentvideo.OfficialPresetCamera) {
		t.Fatalf("workbench preset choices = %v, want %q", presetCtrl.Choices, latentvideo.OfficialPresetCamera)
	}

	// 2. Store the start picture artifact and instrument heldfile.Session.Open.
	src := testcheck.Must(resolveVideoSource(ctx, wanRoot))(t)
	modelID := testutil.ArtifactID(t, artifact.KindModel, "wan-official-fun-camera-served")
	definition, extraContents, err := src.Define(modelID)
	testcheck.NoError(t, err)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	store := overgodbtest.Open(t, t.TempDir())
	publishArtifactExtent(t, store, modelID, wanRoot)
	startBytes := testcheck.Must(os.ReadFile(filepath.Join(inputsDir, "overgo_wan_camera_start.png")))(t)
	startContent := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "image/png", Schema: "overgo.test-picture.v1"}.OwnedContentBytes(startBytes))(t)
	batchContents := append(slices.Clone(extraContents), startContent)
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "test/wan-camera-served-inputs", Contents: batchContents}))(t)

	origOpen := heldfile.Session.Open
	var heldOpens int
	heldfile.Session.Open = func(path string) (*os.File, error) {
		f, openErr := os.Open(path)
		if openErr == nil {
			heldOpens++
		}
		return f, openErr
	}
	t.Cleanup(func() { heldfile.Session.Open = origOpen })

	cap := videoCapability()
	execution := modelrecipetest.CandidateExecution(t, store, program)
	posPrompt := "a peaceful alpine valley with a red wooden barn beside a winding river and pine trees under soft morning clouds"
	negPrompt := readWanTemplateNeg(t, testutil.FixturePath(t, "fixtures/comfy/wan-official/video_wan2.1_fun_camera_v1.1_1.3B.json"))

	// 3. Unlisted camera move is refused before opening or loading any model file.
	badRaw := testcheck.Must(json.Marshal(latentvideo.WanRequest{
		Prompt:         posPrompt,
		NegativePrompt: negPrompt,
		Preset:         latentvideo.OfficialPresetCamera,
		Seed:           10401,
		Format:         "mp4",
		StartImage:     startContent.Descriptor.ID,
		CameraMove:     "Barrel Roll",
		CameraSpeed:    1.0,
	}))(t)
	if _, err := cap.Execute(ctx, store, wanRoot, execution, string(badRaw)); err == nil {
		t.Fatal("unlisted camera move succeeded, want refusal before loading model")
	}
	if heldOpens != 0 {
		t.Fatalf("unlisted camera move opened %d held model files before refusing", heldOpens)
	}

	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	profile := testcheck.Must(latentvideo.ResolveProfile(wanRoot))(t)

	decodePNGFrames := func(mp4 []byte) [][]byte {
		t.Helper()
		imgs := testcheck.Must(media.DecodeEncodedVideoCovering(ctx, mp4, ffmpeg, float64(profile.SampleFPS), 81, 832, 480))(t)
		out := make([][]byte, len(imgs))
		for i, img := range imgs {
			var buf bytes.Buffer
			testcheck.NoError(t, png.Encode(&buf, img))
			out[i] = buf.Bytes()
		}
		return out
	}

	serve := func(name string, req latentvideo.WanRequest) (latentvideo.EncodedVideo, string) {
		t.Helper()
		raw := testcheck.Must(json.Marshal(req))(t)
		stagedCtx, stages := processmeasure.WithStages(ctx)
		started := time.Now()
		output := testcheck.Must(cap.Execute(stagedCtx, store, wanRoot, execution, string(raw)))(t)
		wall := time.Since(started)
		video, ok := capabilityruntime.Unwrap(output).(latentvideo.EncodedVideo)
		if !ok {
			t.Fatalf("%s: output type=%T", name, output)
		}
		var report strings.Builder
		testcheck.Must(stages.Report(&report, wall))(t)
		t.Logf("%s took %.2fs (ResidentRun=%d, heldOpens=%d):\n%s", name, wall.Seconds(), video.ResidentRun, heldOpens, report.String())
		return video, report.String()
	}

	checkFrames := func(section string, mp4 []byte) {
		t.Helper()
		want := readWanRecordedPNGs(t, refRoot, "pass-1", section)
		seed2 := readWanRecordedPNGs(t, refRoot, "seed-2", section)
		seed2Min, _, err := testutil.ClipFramesDecibels(seed2, want, testutil.DefaultFloorSquare)
		testcheck.NoError(t, err)
		floor := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2Min))(t)
		gotMin, gotPer, err := testutil.ClipFramesDecibels(decodePNGFrames(mp4), want, testutil.DefaultFloorSquare)
		testcheck.NoError(t, err)
		t.Logf("served %s: frame0=%.2f dB, min=%.2f dB, floor=%.2f dB (seed-2=%.2f dB)",
			section, gotPer[0], gotMin, floor, seed2Min)
		if gotMin < floor {
			t.Errorf("served %s frames min %.2f dB fell below floor %.2f dB", section, gotMin, floor)
		}
	}

	// 4. Request 1: Zoom In.
	video1, _ := serve("zoom-in", latentvideo.WanRequest{
		Prompt:         posPrompt,
		NegativePrompt: negPrompt,
		Preset:         latentvideo.OfficialPresetCamera,
		Seed:           10401,
		Format:         "mp4",
		StartImage:     startContent.Descriptor.ID,
		CameraMove:     "Zoom In",
		CameraSpeed:    1.0,
	})
	if video1.ResidentRun != 1 || video1.Frames != 81 || video1.Width != 832 || video1.Height != 480 ||
		video1.Preset.Steps != 20 || video1.Preset.Shift != 8 || video1.Preset.Guidance != 6 || video1.Preset.Sampler != "uni_pc / simple" {
		t.Fatalf("request 1 metadata = {run:%d frames:%d %dx%d} preset=%+v",
			video1.ResidentRun, video1.Frames, video1.Width, video1.Height, video1.Preset)
	}
	opensAfterFirst := heldOpens
	checkFrames("camera-zoom-in", video1.Data)

	// 5. Request 2: Pan Right on the SAME resident session — re-reads no model file.
	video2, report2 := serve("pan-right", latentvideo.WanRequest{
		Prompt:         posPrompt,
		NegativePrompt: negPrompt,
		Preset:         latentvideo.OfficialPresetCamera,
		Seed:           10401,
		Format:         "mp4",
		StartImage:     startContent.Descriptor.ID,
		CameraMove:     "Pan Right",
		CameraSpeed:    1.0,
	})
	if video2.ResidentRun != 2 {
		t.Fatalf("request 2 ResidentRun=%d, want 2 (reused resident session)", video2.ResidentRun)
	}
	if heldOpens != opensAfterFirst {
		t.Errorf("request 2 re-opened held model files: opens went %d -> %d", opensAfterFirst, heldOpens)
	}
	for _, forbidden := range []string{"text encoder weights read", "text encoder run"} {
		if strings.Contains(report2, forbidden) {
			t.Errorf("request 2 unexpectedly re-ran %q:\n%s", forbidden, report2)
		}
	}
	checkFrames("camera-pan-right", video2.Data)
}
