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
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/heldfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func readWanRecordedNodePNGs(t *testing.T, refRoot, run, section, node string) [][]byte {
	t.Helper()
	var rec wanServedRecording
	raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", run, section+".json"))))(t)
	testcheck.NoError(t, json.Unmarshal(raw, &rec))
	var frames [][]byte
	for _, f := range rec.Files {
		if f.Node == node {
			frames = append(frames, testcheck.Must(os.ReadFile(filepath.Join(refRoot, run, section, f.Name)))(t))
		}
	}
	if len(frames) == 0 {
		t.Fatalf("%s/%s: no recorded PNG frames for node %s", run, section, node)
	}
	return frames
}

func encodeLosslessRGBMP4(t *testing.T, ffmpeg string, fps int, pngFrames [][]byte) []byte {
	t.Helper()
	outPath := filepath.Join(t.TempDir(), "control.mp4")
	var stdin bytes.Buffer
	for _, frame := range pngFrames {
		stdin.Write(frame)
	}
	out, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: ffmpeg, Args: []string{
		"-y", "-hide_banner", "-loglevel", "error",
		"-framerate", strconv.Itoa(fps),
		"-f", "image2pipe", "-vcodec", "png", "-i", "-",
		"-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24",
		"-movflags", "+faststart",
		outPath,
	}, Stdin: &stdin})
	if err != nil {
		t.Fatalf("ffmpeg lossless control mp4: %v\n%s", err, out)
	}
	return testcheck.Must(os.ReadFile(outPath))(t)
}

// TestAServedRequestRedrawsAClipByItsDepth serves Wan2.1-Fun-1.3B-Control
// through ModelSessionDirector and heldfile.Session:
//  1. Workbench controls expose source_clip, control_clip, start_image, and the
//     official wan-fun-control preset.
//  2. Serving a held source clip reads its depth frame-by-frame via the shared
//     Depth Anything V2 Small model (vitencoder.DepthCard), binds the depth
//     checkpoint through Beside, and records the source clip and depth reading.
//  3. Serving ComfyUI's recorded Canny control frames on the same resident
//     session re-reads no model file and meets control-published's frame floor,
//     matching wan-control-run/sample.
func TestAServedRequestRedrawsAClipByItsDepth(t *testing.T) {
	ctx := t.Context()
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.Models, declared.Name)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")
	inputsDir := filepath.Join(refRoot, "inputs")

	// 1. Workbench exposes source_clip, control_clip, start_image, and wan-fun-control.
	controls, refusal := Controls(modelrecipe.ModuleLatentVideoPrepare, wanRoot)
	if refusal != "" {
		t.Fatal(refusal)
	}
	byName := map[string]Control{}
	for _, c := range controls {
		byName[c.Name] = c
	}
	for _, slot := range []struct{ name, media, label string }{
		{"source_clip", "video", "source clip"},
		{"control_clip", "video", "control clip"},
		{"start_image", "image", "start picture"},
	} {
		c, ok := byName[slot.name]
		if !ok || c.Type != ControlArtifact || c.Media != slot.media || c.Label != slot.label {
			t.Fatalf("workbench slot %s = %+v, want %s artifact labelled %q", slot.name, c, slot.media, slot.label)
		}
	}
	presetCtrl, ok := byName[presetControl]
	if !ok || !slices.Contains(presetCtrl.Choices, latentvideo.OfficialPresetControl) {
		t.Fatalf("workbench preset choices = %v, want %q", presetCtrl.Choices, latentvideo.OfficialPresetControl)
	}

	// 2. Store the held source clip, start picture, and recorded Canny control clip.
	src := testcheck.Must(resolveVideoSource(ctx, wanRoot, nil))(t)
	modelID := testutil.ArtifactID(t, artifact.KindModel, "wan-official-fun-control-served")
	definition, extraContents, err := src.Define(modelID)
	testcheck.NoError(t, err)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	store := overgodbtest.Open(t, t.TempDir())
	publishArtifactExtent(t, store, modelID, wanRoot)

	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	profile := testcheck.Must(latentvideo.ResolveProfile(wanRoot))(t)
	sourceClipBytes := testcheck.Must(os.ReadFile(filepath.Join(inputsDir, "overgo_wan_control_clip.mp4")))(t)
	startBytes := testcheck.Must(os.ReadFile(filepath.Join(inputsDir, "overgo_wan_control_start.png")))(t)
	cannyPNGs := readWanRecordedNodePNGs(t, refRoot, "pass-1", "control-published", "overgo-save-canny")
	controlClipBytes := encodeLosslessRGBMP4(t, ffmpeg, profile.SampleFPS, cannyPNGs)

	sourceClipContent := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "video/mp4", Schema: "overgo.test-clip.v1"}.OwnedContentBytes(sourceClipBytes))(t)
	controlClipContent := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "video/mp4", Schema: "overgo.test-clip.v1"}.OwnedContentBytes(controlClipBytes))(t)
	startContent := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "image/png", Schema: "overgo.test-picture.v1"}.OwnedContentBytes(startBytes))(t)
	batchContents := append(slices.Clone(extraContents), sourceClipContent, controlClipContent, startContent)
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "test/wan-control-served-inputs", Contents: batchContents}))(t)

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

	cap := testVideoCapability(t)
	execution := modelrecipetest.CandidateExecution(t, store, program)
	posPrompt := "a red and white sailboat gliding across bright blue water under drifting white clouds, clear daylight"
	negPrompt := readWanTemplateNeg(t, testcheck.FixturePath(t, "fixtures/comfy/wan-official/wan2.1_fun_control.json"))

	decodePNGFrames := func(mp4 []byte) [][]byte {
		t.Helper()
		imgs := testcheck.Must(media.DecodeEncodedVideoCovering(ctx, mp4, ffmpeg, float64(profile.SampleFPS), 77, 960, 544))(t)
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

	// 3. Request 1: redraw held source clip by its Depth Anything V2 Small depth.
	video1, report1 := serve("depth-redraw", latentvideo.WanRequest{
		Prompt:         posPrompt,
		NegativePrompt: negPrompt,
		Preset:         latentvideo.OfficialPresetControl,
		Seed:           10301,
		Format:         "mp4",
		SourceClip:     sourceClipContent.Descriptor.ID,
		StartImage:     startContent.Descriptor.ID,
	})
	if video1.ResidentRun != 1 || video1.Frames != 77 || video1.Width != 960 || video1.Height != 544 ||
		video1.ChangedPixels <= 0 || video1.Preset.Steps != 20 || video1.Preset.Shift != 5 ||
		video1.Preset.Guidance != 6 || video1.Preset.Sampler != "uni_pc / simple" {
		t.Fatalf("depth redraw metadata = {run:%d frames:%d %dx%d changed:%d} preset=%+v",
			video1.ResidentRun, video1.Frames, video1.Width, video1.Height, video1.ChangedPixels, video1.Preset)
	}
	if video1.SourceClip != sourceClipContent.Descriptor.ID {
		t.Fatalf("depth redraw SourceClip = %s, want %s", video1.SourceClip, sourceClipContent.Descriptor.ID)
	}
	if !strings.Contains(video1.DepthReading, "depth_anything_v2_vits.pth") || !strings.Contains(video1.DepthReading, "77 frames") {
		t.Fatalf("depth redraw DepthReading = %q, want depth_anything_v2_vits.pth and 77 frames", video1.DepthReading)
	}
	if !strings.Contains(report1, "depth read") {
		t.Fatalf("depth redraw stage report missing \"depth read\":\n%s", report1)
	}
	opensAfterFirst := heldOpens

	// 4. Request 2: direct recorded Canny control frames on the SAME resident
	// session — re-reads no model file, skips depth read, and meets control-published floor.
	video2, report2 := serve("control-recorded-canny", latentvideo.WanRequest{
		Prompt:         posPrompt,
		NegativePrompt: negPrompt,
		Preset:         latentvideo.OfficialPresetControl,
		Seed:           10301,
		Format:         "mp4",
		ControlClip:    controlClipContent.Descriptor.ID,
		StartImage:     startContent.Descriptor.ID,
	})
	if video2.ResidentRun != 2 {
		t.Fatalf("control request ResidentRun=%d, want 2 (reused resident session)", video2.ResidentRun)
	}
	if heldOpens != opensAfterFirst {
		t.Errorf("control request re-opened held model files: opens went %d -> %d", opensAfterFirst, heldOpens)
	}
	for _, forbidden := range []string{"text encoder weights read", "text encoder run", "depth read"} {
		if strings.Contains(report2, forbidden) {
			t.Errorf("control request unexpectedly ran %q:\n%s", forbidden, report2)
		}
	}
	if video2.SourceClip != (artifact.ID{}) || video2.DepthReading != "" {
		t.Errorf("direct control_clip unexpectedly recorded SourceClip=%s DepthReading=%q", video2.SourceClip, video2.DepthReading)
	}
	wantPub := readWanRecordedPNGs(t, refRoot, "pass-1", "control-published")
	seed2Pub := readWanRecordedPNGs(t, refRoot, "seed-2", "control-published")
	seed2Min, _, err := testutil.ClipFramesDecibels(seed2Pub, wantPub, testutil.DefaultFloorSquare)
	testcheck.NoError(t, err)
	pubFloor := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2Min))(t)
	gotMin, gotPer, err := testutil.ClipFramesDecibels(decodePNGFrames(video2.Data), wantPub, testutil.DefaultFloorSquare)
	testcheck.NoError(t, err)
	t.Logf("served control vs control-published: frame0=%.2f dB, min=%.2f dB, floor=%.2f dB (seed-2=%.2f dB)",
		gotPer[0], gotMin, pubFloor, seed2Min)
	if gotMin < pubFloor {
		t.Errorf("served control frames min %.2f dB fell below floor %.2f dB", gotMin, pubFloor)
	}
}
