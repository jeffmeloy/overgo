//go:build modeltest

package mediacapability

import (
	"bytes"
	"cmp"
	"encoding/json"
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
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/heldfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// The official directory contains all three diffusion checkpoints. Inventory
// their common VAE and companion files once. Each pair still starts with its
// own empty store and director, and closes its sessions before the next pair.
func TestWanServedClipModes(t *testing.T) {
	started := time.Now()
	roots := testcheck.Must(dataroot.Resolve())(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(testcheck.RepoRoot(t), "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.Models, declared.Name)
	memo := testcheck.Must(servingtest.ModelMemo())(t)
	t.Cleanup(heldfile.Session.Use(memo.IdentifyHeld))
	files := wanServed{
		wanRoot: wanRoot, refRoot: roots.References("comfy", "wan-official"),
		ffmpeg: testcheck.Must(media.FFmpeg())(t),
		fps:    testcheck.Must(latentvideo.ResolveProfile(wanRoot))(t).SampleFPS,
		source: testcheck.Must(resolveVideoSource(t.Context(), wanRoot, memo.Identify))(t),
	}
	t.Logf("inventory=%s", time.Since(started))
	t.Run("picture", files.fromPicture)
	t.Run("depth", files.byDepth)
	t.Run("camera", files.moveCamera)
}

// Each subtest takes a copy of the common files. The counters and request
// state belong to that subtest alone.
type wanServed struct {
	t                     *testing.T
	wanRoot, refRoot      string
	ffmpeg                string
	fps                   int
	source                Source
	negative              string
	frames, width, height int
	store                 *overgodb.Store
	execution             modelrecipe.CapabilityEvidenceSelection
	capability            Capability
	heldOpens, firstOpens int
}

func (s *wanServed) workflow(t *testing.T, template string, frames, width, height int) {
	t.Helper()
	var workflow struct {
		Nodes []struct {
			ID            int    `json:"id"`
			Type          string `json:"type"`
			WidgetsValues []any  `json:"widgets_values"`
		} `json:"nodes"`
	}
	path := testcheck.FixturePath(t, "fixtures/comfy/wan-official/"+template)
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(path))(t), &workflow))
	var negative string
	for _, n := range workflow.Nodes {
		if n.ID == 7 && n.Type == "CLIPTextEncode" && len(n.WidgetsValues) > 0 {
			negative, _ = n.WidgetsValues[0].(string)
		}
	}
	if negative == "" {
		t.Fatalf("template %s missing negative prompt node 7", path)
	}
	s.t, s.negative = t, negative
	s.frames, s.width, s.height = frames, width, height
}

// input reads one of the recorded workflow's input files.
func (s *wanServed) input(name string) []byte {
	s.t.Helper()
	return testcheck.Must(os.ReadFile(filepath.Join(s.refRoot, "inputs", name)))(s.t)
}

// picture and clip make the stored file a request names from its bytes.
func (s *wanServed) picture(data []byte) artifact.Content {
	s.t.Helper()
	return testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "image/png", Schema: "overgo.test-picture.v1"}.OwnedContentBytes(data))(s.t)
}

func (s *wanServed) clip(data []byte) artifact.Content {
	s.t.Helper()
	return testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "video/mp4", Schema: "overgo.test-clip.v1"}.OwnedContentBytes(data))(s.t)
}

// recorded reads the PNG frames one node of a recorded ComfyUI run saved.
func (s *wanServed) recorded(run, section, node string) [][]byte {
	s.t.Helper()
	var recording struct {
		Files []struct {
			Node string `json:"node"`
			Name string `json:"name"`
		} `json:"files"`
	}
	raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(s.t, filepath.Join("fixtures/comfy/wan-official/recordings", run, section+".json"))))(s.t)
	testcheck.NoError(s.t, json.Unmarshal(raw, &recording))
	var frames [][]byte
	for _, f := range recording.Files {
		if f.Node == node {
			frames = append(frames, testcheck.Must(os.ReadFile(filepath.Join(s.refRoot, run, section, f.Name)))(s.t))
		}
	}
	if len(frames) == 0 {
		s.t.Fatalf("%s/%s: no recorded PNG frames for node %s", run, section, node)
	}
	return frames
}

// serve stores the model and the files the requests name, and starts
// counting the model files heldfile.Session opens.
func (s *wanServed) serve(model string, inputs ...artifact.Content) {
	t := s.t
	t.Helper()
	modelID := testutil.ArtifactID(t, artifact.KindModel, "wan-official-fun-"+model+"-served")
	definition, extraContents, err := s.source.Define(modelID)
	testcheck.NoError(t, err)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	s.store = overgodbtest.Open(t, t.TempDir())
	publishArtifactExtent(t, s.store, modelID, s.wanRoot)
	testcheck.Must(s.store.Commit(t.Context(), artifact.Batch{Key: "test/wan-" + model + "-served-inputs", Contents: append(slices.Clone(extraContents), inputs...)}))(t)

	origOpen := heldfile.Session.Open
	heldfile.Session.Open = func(path string) (*os.File, error) {
		f, openErr := os.Open(path)
		if openErr == nil {
			s.heldOpens++
		}
		return f, openErr
	}
	t.Cleanup(func() { heldfile.Session.Open = origOpen })
	s.capability = testVideoCapability(t)
	s.execution = modelrecipetest.CandidateExecution(t, s.store, program)
}

// execute sends one request and returns what the capability answers.
func (s *wanServed) execute(req latentvideo.WanRequest) (latentvideo.EncodedVideo, string, error) {
	s.t.Helper()
	raw := testcheck.Must(json.Marshal(req))(s.t)
	stagedCtx, stages := processmeasure.WithDeviceStages(s.t.Context(), driver.StagePeakBytes, driver.ResetStagePeakBytes)
	started := time.Now()
	output, err := s.capability.Execute(stagedCtx, s.store, s.wanRoot, s.execution, string(raw))
	if err != nil {
		return latentvideo.EncodedVideo{}, "", err
	}
	wall := time.Since(started)
	video, ok := capabilityruntime.Unwrap(output).(latentvideo.EncodedVideo)
	if !ok {
		s.t.Fatalf("output type=%T", output)
	}
	var report strings.Builder
	testcheck.Must(stages.Report(&report, wall))(s.t)
	s.t.Logf("request took %.2fs (ResidentRun=%d, heldOpens=%d process_peak_bytes=%d):\n%s", wall.Seconds(), video.ResidentRun, s.heldOpens, driver.ProcessPeakBytes(), report.String())
	return video, report.String(), nil
}

// first sends the request that loads the model and holds that it made the preset's clip with the preset's settings,
// at the steps the request states where it states them.
func (s *wanServed) first(req latentvideo.WanRequest, shift float64) (latentvideo.EncodedVideo, string) {
	s.t.Helper()
	video, report, err := s.execute(req)
	testcheck.NoError(s.t, err)
	if video.ResidentRun != 1 || video.Frames != s.frames || video.Width != s.width || video.Height != s.height ||
		video.Preset.Steps != cmp.Or(req.Steps, 20) || video.Preset.Shift != shift || video.Preset.Guidance != 6 || video.Preset.Sampler != "uni_pc / simple" {
		s.t.Fatalf("request 1 metadata = {run:%d frames:%d %dx%d} preset=%+v", video.ResidentRun, video.Frames, video.Width, video.Height, video.Preset)
	}
	s.firstOpens = s.heldOpens
	return video, report
}

// second sends a request to the resident session the first left: it opens no model file again and runs none of the
// stages a resident session keeps the result of.
func (s *wanServed) second(req latentvideo.WanRequest, kept ...string) latentvideo.EncodedVideo {
	s.t.Helper()
	video, report, err := s.execute(req)
	testcheck.NoError(s.t, err)
	if video.ResidentRun != 2 {
		s.t.Fatalf("request 2 ResidentRun=%d, want 2 (reused resident session)", video.ResidentRun)
	}
	if s.heldOpens != s.firstOpens {
		s.t.Errorf("request 2 re-opened held model files: opens went %d -> %d", s.firstOpens, s.heldOpens)
	}
	for _, forbidden := range append([]string{"text encoder weights read", "text encoder run"}, kept...) {
		if strings.Contains(report, forbidden) {
			s.t.Errorf("request 2 unexpectedly re-ran %q:\n%s", forbidden, report)
		}
	}
	return video
}

// meets holds a served clip to ComfyUI's recorded frames of one section: its worst frame is no further from the
// recording than ComfyUI's own second seed allows.
func (s *wanServed) meets(section string, video latentvideo.EncodedVideo) {
	t := s.t
	t.Helper()
	checking := time.Now()
	const saved = "overgo-save-frames-png"
	want := testcheck.Must(testutil.PNGClip(s.recorded("pass-1", section, saved)))(t)
	seed2Min, _, err := testcheck.Must(testutil.PNGClip(s.recorded("seed-2", section, saved)))(t).Decibels(want)
	testcheck.NoError(t, err)
	floor := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2Min))(t)
	images := testcheck.Must(media.DecodeEncodedVideoCovering(t.Context(), video.Data, s.ffmpeg, float64(s.fps), s.frames, s.width, s.height))(t)
	var got testutil.ClipMeans
	for _, img := range images {
		got.Add(img)
	}
	gotMin, gotPer, err := got.Decibels(want)
	testcheck.NoError(t, err)
	t.Logf("served %s: frame0=%.2f dB, min=%.2f dB, floor=%.2f dB (seed-2=%.2f dB) check=%s", section, gotPer[0], gotMin, floor, seed2Min, time.Since(checking))
	if gotMin < floor {
		t.Errorf("served %s frames min %.2f dB fell below floor %.2f dB", section, gotMin, floor)
	}
}

// fromPicture serves Wan2.1-Fun-1.3B-InP with stored start and optional end pictures
// under the official wan-fun-inp preset. Both requests must match ComfyUI's recorded frame floors, and the second
// (start picture only) must reuse the resident model.
func (wan wanServed) fromPicture(t *testing.T) {
	wan.workflow(t, "wan2.1_fun_inp.json", 81, 480, 768)
	start, end := wan.picture(wan.input("overgo_wan_inp_start.png")), wan.picture(wan.input("overgo_wan_inp_end.png"))
	wan.serve("inp", start, end)
	request := latentvideo.WanRequest{
		Prompt:         "a coastal lighthouse transitioning slowly from golden sunrise to deep twilight sky, calm ocean waves",
		NegativePrompt: wan.negative,
		Preset:         latentvideo.OfficialPresetInP,
		Seed:           10201,
		Format:         "mp4",
		StartImage:     start.Descriptor.ID,
	}
	both := request
	both.EndImage = end.Descriptor.ID
	bothVideo, _ := wan.first(both, 5)
	wan.meets("inp-published", bothVideo)
	wan.meets("inp-start-only", wan.second(request))
}

// byDepth serves Wan2.1-Fun-1.3B-Control:
//  1. Serving a held source clip, at two steps, reads its depth frame-by-frame via the shared
//     Depth Anything V2 Small model (vitencoder.DepthCard), binds the depth
//     checkpoint through Beside, and records the source clip and depth reading.
//  2. Serving ComfyUI's recorded Canny control frames on the same resident
//     session re-reads no model file and meets control-published's frame floor,
//     matching wan-control-run/sample.
func (wan wanServed) byDepth(t *testing.T) {
	wan.workflow(t, "wan2.1_fun_control.json", 77, 960, 544)
	source, start := wan.clip(wan.input("overgo_wan_control_clip.mp4")), wan.picture(wan.input("overgo_wan_control_start.png"))
	canny := wan.clip(encodeLosslessRGBMP4(t, wan.ffmpeg, wan.fps, wan.recorded("pass-1", "control-published", "overgo-save-canny")))
	wan.serve("control", source, canny, start)
	request := latentvideo.WanRequest{
		Prompt:         "a red and white sailboat gliding across bright blue water under drifting white clouds, clear daylight",
		NegativePrompt: wan.negative,
		Preset:         latentvideo.OfficialPresetControl,
		Seed:           10301,
		Format:         "mp4",
		StartImage:     start.Descriptor.ID,
	}

	// The held source clip, redrawn by its Depth Anything V2 Small depth.
	bySource := request
	bySource.SourceClip = source.Descriptor.ID
	// The redraw is held to no ComfyUI bar: its depth read, its record and a moving clip are the same at two steps.
	bySource.Steps = 2
	redrawn, report := wan.first(bySource, 5)
	if redrawn.ChangedPixels <= 0 || redrawn.SourceClip != source.Descriptor.ID {
		t.Fatalf("depth redraw changed %d pixels of source clip %s, want some of %s", redrawn.ChangedPixels, redrawn.SourceClip, source.Descriptor.ID)
	}
	if !strings.Contains(redrawn.DepthReading, "depth_anything_v2_vits.pth") || !strings.Contains(redrawn.DepthReading, "77 frames") {
		t.Fatalf("depth redraw DepthReading = %q, want depth_anything_v2_vits.pth and 77 frames", redrawn.DepthReading)
	}
	if !strings.Contains(report, "depth read") {
		t.Fatalf("depth redraw stage report missing \"depth read\":\n%s", report)
	}

	// The recorded Canny control frames, stated directly: no depth is read.
	byControl := request
	byControl.ControlClip = canny.Descriptor.ID
	controlled := wan.second(byControl, "depth read")
	if controlled.Preset.Steps != 20 {
		t.Errorf("the Canny request ran %d steps, want the preset's 20", controlled.Preset.Steps)
	}
	if controlled.SourceClip != (artifact.ID{}) || controlled.DepthReading != "" {
		t.Errorf("direct control_clip unexpectedly recorded SourceClip=%s DepthReading=%q", controlled.SourceClip, controlled.DepthReading)
	}
	wan.meets("control-published", controlled)
}

// moveCamera serves Wan2.1-Fun-1.3B-Camera:
//  1. An unlisted camera move is refused before loading any model file.
//  2. Serving "Zoom In" and then "Pan Right" on the same resident session
//     re-reads no model file on request 2 and meets both ComfyUI recorded
//     frame floors (pass-1 vs seed-2).
func (wan wanServed) moveCamera(t *testing.T) {
	wan.workflow(t, "video_wan2.1_fun_camera_v1.1_1.3B.json", 81, 832, 480)
	start := wan.picture(wan.input("overgo_wan_camera_start.png"))
	wan.serve("camera", start)
	move := func(name string) latentvideo.WanRequest {
		return latentvideo.WanRequest{
			Prompt:         "a peaceful alpine valley with a red wooden barn beside a winding river and pine trees under soft morning clouds",
			NegativePrompt: wan.negative,
			Preset:         latentvideo.OfficialPresetCamera,
			Seed:           10401,
			Format:         "mp4",
			StartImage:     start.Descriptor.ID,
			CameraMove:     name,
			CameraSpeed:    1.0,
		}
	}
	if _, _, err := wan.execute(move("Barrel Roll")); err == nil {
		t.Fatal("unlisted camera move succeeded, want refusal before loading model")
	}
	if wan.heldOpens != 0 {
		t.Fatalf("unlisted camera move opened %d held model files before refusing", wan.heldOpens)
	}
	zoomed, _ := wan.first(move("Zoom In"), 8)
	wan.meets("camera-zoom-in", zoomed)
	wan.meets("camera-pan-right", wan.second(move("Pan Right")))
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
