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

type wanServedRecording struct {
	Files []struct {
		Node string `json:"node"`
		Name string `json:"name"`
	} `json:"files"`
}

func readWanTemplateNeg(t *testing.T, path string) string {
	t.Helper()
	var wf struct {
		Nodes []struct {
			ID            int    `json:"id"`
			Type          string `json:"type"`
			WidgetsValues []any  `json:"widgets_values"`
		} `json:"nodes"`
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(path))(t), &wf))
	for _, n := range wf.Nodes {
		if n.ID == 7 && n.Type == "CLIPTextEncode" && len(n.WidgetsValues) > 0 {
			if s, ok := n.WidgetsValues[0].(string); ok && s != "" {
				return s
			}
		}
	}
	t.Fatalf("template %s missing negative prompt node 7", path)
	return ""
}

func readWanRecordedPNGs(t *testing.T, refRoot, run, section string) [][]byte {
	t.Helper()
	var rec wanServedRecording
	raw := testcheck.Must(os.ReadFile(testutil.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", run, section+".json"))))(t)
	testcheck.NoError(t, json.Unmarshal(raw, &rec))
	var frames [][]byte
	for _, f := range rec.Files {
		if f.Node == "overgo-save-frames-png" {
			frames = append(frames, testcheck.Must(os.ReadFile(filepath.Join(refRoot, run, section, f.Name)))(t))
		}
	}
	if len(frames) == 0 {
		t.Fatalf("%s/%s: no recorded PNG frames found", run, section)
	}
	return frames
}

// TestAServedRequestMakesAClipFromAPicture serves Wan2.1-Fun-1.3B-InP through
// ModelSessionDirector and the shared video file holder (heldfile.Session)
// with stored start and optional end pictures under the official wan-fun-inp
// preset, checking: workbench exposes both picture slots and official preset
// settings, served start+end and start-only requests match ComfyUI's recorded
// frame floors, and the second request re-reads no model file.
func TestAServedRequestMakesAClipFromAPicture(t *testing.T) {
	cudatest.Require(t)
	ctx := t.Context()
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.StoreModels, declared.Name)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")
	inputsDir := filepath.Join(refRoot, "inputs")

	// 1. Workbench exposes both picture slots (start_image, end_image) and the
	// official wan-fun-inp preset carrying ComfyUI's settings.
	controls, refusal := Controls(modelrecipe.ModuleLatentVideoPrepare, wanRoot)
	if refusal != "" {
		t.Fatal(refusal)
	}
	byName := map[string]Control{}
	for _, c := range controls {
		byName[c.Name] = c
	}
	for _, slot := range []struct{ name, label string }{{"start_image", "start picture"}, {"end_image", "end picture"}} {
		c, ok := byName[slot.name]
		if !ok || c.Type != ControlArtifact || c.Media != "image" || c.Label != slot.label {
			t.Fatalf("workbench slot %s = %+v, want image artifact labelled %q", slot.name, c, slot.label)
		}
	}
	presetCtrl, ok := byName[presetControl]
	if !ok || !slices.Contains(presetCtrl.Choices, latentvideo.OfficialPresetInP) {
		t.Fatalf("workbench preset choices = %v, want %q", presetCtrl.Choices, latentvideo.OfficialPresetInP)
	}

	// 2. Resolve wan-official through videoCapability, store the start and end
	// picture artifacts in overgodb, and count heldfile.Session opens.
	src := testcheck.Must(resolveVideoSource(ctx, wanRoot))(t)
	modelID := testutil.ArtifactID(t, artifact.KindModel, "wan-official-fun-inp-served")
	definition, extraContents, err := src.Define(modelID)
	testcheck.NoError(t, err)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	store := overgodbtest.Open(t, t.TempDir())
	publishArtifactExtent(t, store, modelID, wanRoot)
	startBytes := testcheck.Must(os.ReadFile(filepath.Join(inputsDir, "overgo_wan_inp_start.png")))(t)
	endBytes := testcheck.Must(os.ReadFile(filepath.Join(inputsDir, "overgo_wan_inp_end.png")))(t)
	startContent := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "image/png", Schema: "overgo.test-picture.v1"}.OwnedContentBytes(startBytes))(t)
	endContent := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "image/png", Schema: "overgo.test-picture.v1"}.OwnedContentBytes(endBytes))(t)
	batchContents := append(slices.Clone(extraContents), startContent, endContent)
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "test/wan-inp-served-inputs", Contents: batchContents}))(t)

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
	posPrompt := "a coastal lighthouse transitioning slowly from golden sunrise to deep twilight sky, calm ocean waves"
	negPrompt := readWanTemplateNeg(t, testutil.FixturePath(t, "fixtures/comfy/wan-official/wan2.1_fun_inp.json"))
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	profile := testcheck.Must(latentvideo.ResolveProfile(wanRoot))(t)

	decodePNGFrames := func(mp4 []byte) [][]byte {
		t.Helper()
		imgs := testcheck.Must(media.DecodeEncodedVideoCovering(ctx, mp4, ffmpeg, float64(profile.SampleFPS), 81, 480, 768))(t)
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

	// 3. First request: start + end pictures, official wan-fun-inp preset.
	video1, _ := serve("start+end", latentvideo.WanRequest{
		Prompt:         posPrompt,
		NegativePrompt: negPrompt,
		Preset:         latentvideo.OfficialPresetInP,
		Seed:           10201,
		Format:         "mp4",
		StartImage:     startContent.Descriptor.ID,
		EndImage:       endContent.Descriptor.ID,
	})
	if video1.ResidentRun != 1 || video1.Frames != 81 || video1.Width != 480 || video1.Height != 768 ||
		video1.Preset.Steps != 20 || video1.Preset.Shift != 5 || video1.Preset.Guidance != 6 || video1.Preset.Sampler != "uni_pc / simple" {
		t.Fatalf("request 1 metadata = %+v, preset = %+v", video1.MediaType, video1.Preset)
	}
	opensAfterFirst := heldOpens
	wantPub := readWanRecordedPNGs(t, refRoot, "pass-1", "inp-published")
	seed2Pub := readWanRecordedPNGs(t, refRoot, "seed-2", "inp-published")
	seed2PubMin, _, err := testutil.ClipFramesDecibels(seed2Pub, wantPub, testutil.DefaultFloorSquare)
	testcheck.NoError(t, err)
	pubFloor := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2PubMin))(t)
	gotPubMin, gotPubPer, err := testutil.ClipFramesDecibels(decodePNGFrames(video1.Data), wantPub, testutil.DefaultFloorSquare)
	testcheck.NoError(t, err)
	t.Logf("served start+end vs inp-published: frame0=%.2f dB, min=%.2f dB, floor=%.2f dB (seed-2=%.2f dB)",
		gotPubPer[0], gotPubMin, pubFloor, seed2PubMin)
	if gotPubMin < pubFloor {
		t.Errorf("served start+end frames min %.2f dB fell below floor %.2f dB", gotPubMin, pubFloor)
	}

	// 4. Second request: start picture only (omitting end_image) on the SAME
	// resident session — must re-read no model file and match inp-start-only.
	video2, report2 := serve("start-only", latentvideo.WanRequest{
		Prompt:         posPrompt,
		NegativePrompt: negPrompt,
		Preset:         latentvideo.OfficialPresetInP,
		Seed:           10201,
		Format:         "mp4",
		StartImage:     startContent.Descriptor.ID,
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
	wantStart := readWanRecordedPNGs(t, refRoot, "pass-1", "inp-start-only")
	seed2Start := readWanRecordedPNGs(t, refRoot, "seed-2", "inp-start-only")
	seed2StartMin, _, err := testutil.ClipFramesDecibels(seed2Start, wantStart, testutil.DefaultFloorSquare)
	testcheck.NoError(t, err)
	startFloor := testcheck.Must(testutil.FloorFromSpread(math.Inf(1), seed2StartMin))(t)
	gotStartMin, gotStartPer, err := testutil.ClipFramesDecibels(decodePNGFrames(video2.Data), wantStart, testutil.DefaultFloorSquare)
	testcheck.NoError(t, err)
	t.Logf("served start-only vs inp-start-only: frame0=%.2f dB, min=%.2f dB, floor=%.2f dB (seed-2=%.2f dB)",
		gotStartPer[0], gotStartMin, startFloor, seed2StartMin)
	if gotStartMin < startFloor {
		t.Errorf("served start-only frames min %.2f dB fell below floor %.2f dB", gotStartMin, startFloor)
	}
}
