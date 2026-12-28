//go:build modeltest

package main

import (
	"bytes"
	"encoding/json"
	"image"
	"image/png"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/heldfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// Read the tracked edit back from a fresh Studio database. Use the
// original pre-encode frames to avoid attributing chroma loss to Wan.
func savedWanBall(t *testing.T) (wanMaskReading, []image.Image, []byte) {
	t.Helper()
	roots, db := activated.Root(t)
	post, keep := editStudio(t, roots, db)
	track := ballSelection()
	track.Source = keep(propClip(t, false), media.MP4MediaType)
	var saved bookstudio.Saved
	post("create", map[string]any{"title": "Crossing", "production": bookstudio.Production{Footage: track.Source, Selections: []bookstudio.TrackedSelection{track}}}, &saved)
	studio := bookstudio.Studio{Store: db}
	film := testcheck.Must(studio.Film(t.Context(), saved.Film))(t)
	if film.Revision != saved.Revision || len(film.Production.Selections) != 1 || film.Production.Selections[0].Source != track.Source {
		t.Fatal("lost saved selection")
	}
	record, frames, mask := wanBall(t, film.Production.Selections[0])
	record.StudioReplay = saved
	return record, frames, mask
}

func TestWanSavedSelection(t *testing.T) {
	record, _, _ := savedWanBall(t)
	want := wanTrialRecord(t)
	t.Logf("Studio %+v, RGBA %s, selection %s, mask %s", record.StudioReplay, record.SourceRGBA, record.Selection, record.Mask)
	if record.StudioReplay != want.StudioReplay || record.Mask != want.Mask || record.Selection != want.Selection || record.SourceRGBA != want.SourceRGBA {
		t.Fatal("Studio replay changed the trial inputs")
	}
}

// All three draws share the original first picture, including the CLIP
// input. Measure the encoded result before any compositing or blending.
func TestWanInPSpatialMask(t *testing.T) {
	record, frames, alpha := savedWanBall(t)
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	spec := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(testcheck.RepoRoot(t), "internal/modelrecipe/wan_official_import.json")))(t)
	dir := filepath.Join(roots.Models, spec.Name)
	memo := testcheck.Must(servingtest.ModelMemo())(t)
	t.Cleanup(heldfile.Session.Use(memo.IdentifyHeld))
	src := testcheck.Must(mediacapability.Catalog()[recipe.TaskVideoGen].Resolve(ctx, dir, memo.Identify))(t)
	definition, extra, err := src.Define(src.Inventory.Manifest.ID)
	testcheck.NoError(t, err)
	record.Model = src.Inventory.Manifest.ID.String()
	record.Recipe = definition.ID.String()
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	db := overgodbtest.Open(t, t.TempDir())
	testcheck.Must(db.Commit(ctx, artifact.Batch{Key: "wan/mask", Contents: extra}))(t)
	var first bytes.Buffer
	testcheck.NoError(t, png.Encode(&first, frames[0]))
	visual := &latentvideo.WanConditioningRequest{Mode: latentvideo.WanConditioningInP, StartImages: frames[:1], StartImagePNG: first.Bytes(), CLIPVisionPath: filepath.Join(dir, "clip_vision/clip_vision_h.safetensors")}
	request := latentvideo.WanRequest{Preset: latentvideo.OfficialPresetInP, Width: propW, Height: propH, Frames: propFrames, Seed: record.Seed, Prompt: record.Prompt, Conditioning: visual}
	runtime := testcheck.Must(latentvideo.LoadWanRuntime(ctx, db, dir, program, request))(t)
	defer func() { testcheck.NoError(t, runtime.Close()) }()
	for i, arm := range []string{"whole", "intact", "neutral"} {
		if arm != "whole" {
			visual.StartImages = frames
			visual.GeneratePixels = alpha
		}
		visual.Neutralize = arm == "neutral"
		driver.ResetStagePeakBytes()
		start := time.Now()
		video := testcheck.Must(runtime.Generate(ctx, request))(t)
		run := wanMaskRun{Arm: arm, WallNS: time.Since(start).Nanoseconds(), PeakBytes: driver.StagePeakBytes(), Video: artifact.SHA256Hex(video.Data)}
		rgb := testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Stdin: bytes.NewReader(video.Data), Args: []string{"-v", "error", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"}}))(t)
		if video.Width != propW || video.Height != propH || video.Frames != propFrames || len(rgb) != len(alpha)*3 {
			t.Fatal("different output geometry")
		}
		for n, frame := range frames {
			src := frame.(*image.RGBA).Pix
			for p := range propW * propH {
				i := n*propW*propH + p
				for c := range 3 {
					d := int64(rgb[3*i+c]) - int64(src[4*p+c])
					if alpha[i] != 0 {
						run.InsideError += max(d, -d)
					} else {
						run.OutsideError += max(d, -d)
					}
				}
			}
		}
		record.Runs[i] = run
		t.Logf("%s %+v", arm, run)
	}
	t.Logf("reading %s", testcheck.Must(json.Marshal(record))(t))
	checkWanMaskRuns(t, record)
}
