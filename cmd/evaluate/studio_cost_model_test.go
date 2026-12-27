//go:build modeltest

package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"maps"
	"net/url"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// Each arm starts with an empty store. Cold here describes project artifacts,
// not the OS page cache. Compare a first look and the same one-shot change,
// then finish the changed shot and request it again. No speed threshold or
// quality promotion follows from one paired trial on a fictional portrait.
func TestStudioPreviewAndRetryCost(t *testing.T) {
	// Serial: stage peaks count all allocations on the process's card.
	var expected [sha256.Size]byte
	arms := []studioArm{{"final", 320, 384, 480, 576}, {"draft", 320, 384, 480, 576}}
	studioShots(t, arms, true, func(t *testing.T, preview string, ask studioDraw, _ []byte) {
		first := ask("cold", preview, 42, false)
		changed := ask("changed", preview, 43, false)
		if first.run == changed.run || first.pixels == changed.pixels {
			t.Fatal("the new seed reused the old shot")
		}
		final := changed
		if preview == "draft" {
			final = ask("finish", "final", 43, false)
			if (expected != [sha256.Size]byte{} && final.pixels != expected) || final.pixels == changed.pixels {
				t.Fatal("selective refinement disagreed with direct final or kept draft frames")
			}
		} else {
			expected = final.pixels
		}
		if again := ask("resume", "final", 43, true); again.id != final.id || again.run != final.run || again.pixels != final.pixels {
			t.Fatal("resumed a different run or clip", again.run, again.id, final.run, final.id)
		}
	})
}

type studioArm struct {
	name                               string
	width, height, outWidth, outHeight int
}

type studioClip struct {
	id, run artifact.ID
	pixels  [sha256.Size]byte
	data    []byte
	wall    time.Duration
	peak    uint64
}

type studioDraw func(label, preset string, seed int, replay bool) studioClip

// Each arm serves the same portrait and recording through a fresh store.
// A new seed measures a warm draw without replaying a cached answer.
func studioShots(t *testing.T, arms []studioArm, tails bool, check func(*testing.T, string, studioDraw, []byte)) {
	t.Helper()
	live := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(live.RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines")
	pic, wave := filepath.Join(dir, "ines.png"), filepath.Join(dir, "early.wav")
	pinShotFixtures(t, map[string]string{pic: inesPortrait, wave: "d25a0fa29dfbc7c17a7780b4f2b360d27b7b333e9b4b9008f7dbd46162cc7e85"})
	portrait, audio := testcheck.Must(artifact.ReadContentFile(pic))(t), testcheck.Must(artifact.ReadContentFile(wave))(t)
	scope := capabilityruntime.AnswerScope[latentvideo.Ref2VARuntime]()
	lib := testcheck.Must(driver.Open())(t)
	defer func() { testcheck.NoError(t, lib.Close()) }()
	testcheck.NoError(t, lib.Init())
	card := testcheck.Must(lib.DeviceInfo(device.DefaultOrdinal()))(t)
	t.Logf("execution %s device %+v driver %v", scope, card, testcheck.Must(lib.DriverVersion())(t))
	var model artifact.ID
	// Encode the pinned source independently. Matching the first render
	// would let both arms substitute the same unrelated sound.
	soundtrack := chainDecode(t, wave, "-map", "0:a", "-c:a", "aac", "-f", "adts")
	for _, arm := range arms {
		if !t.Run(arm.name, func(t *testing.T) {
			grid := media.MP4Shape{Width: arm.outWidth, Height: arm.outHeight, Frames: 56, FPS: inesFPS}
			// Drop the prior arm's host-side condition and playback cache as well.
			testcheck.Must(capabilityruntime.ReleaseIdleSessions(t.Context()))(t)
			roots, db := activated.Root(t)
			def := activated.Capability(t, db, live.References("bookstudio"), recipe.TaskVideoGen)
			if model.Valid() && model != def.ID {
				t.Fatal("changed recipe", model, def.ID)
			}
			model = def.ID
			catalog := maps.Clone(mediacapability.Catalog())
			video := catalog[recipe.TaskVideoGen]
			execute := video.Execute
			var stages []processmeasure.Part
			var run artifact.ID
			var load time.Duration
			video.Execute = func(ctx context.Context, store artifact.Repository, path string, selection modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
				ctx, meter := processmeasure.WithDeviceStages(ctx, driver.StagePeakBytes, driver.ResetStagePeakBytes)
				result, err := execute(ctx, store, path, selection, raw)
				if measured, ok := result.(capabilityruntime.Measured); ok {
					run, load = measured.Run, measured.Load
				}
				var measureErr error
				stages, measureErr = meter.Parts()
				return result, errors.Join(err, measureErr)
			}
			catalog[recipe.TaskVideoGen] = video
			post, keep := studioRequests(t, roots, db, catalog)
			picture, line := keep(portrait, media.PNGMediaType), keep(audio, media.WAVMediaType)
			t.Logf("recipe %s picture %s recording %s", def.ID, picture, line)
			ask := func(label, preset string, seed int, replay bool) studioClip {
				t.Helper()
				request := map[string]any{
					"engine": "minimax-h3-ref2va", "mode": "t2v", "format": "mp4", "fps": grid.FPS, "preset": preset,
					"width": arm.width, "height": arm.height, "refine_width": grid.Width, "refine_height": grid.Height,
					"seed": seed, "platos_key": true, "save_tail": tails && preset == "final", "prompt": inesPrompt + " " + inesMotion,
					"reference_images": []any{map[string]string{"role": "character", "sha256": picture.DigestHex()}},
					"driving_audio":    map[string]string{"role": "driving_audio", "sha256": line.DigestHex()},
				}
				var answer struct{ Data []struct{ URL string } }
				stages, run, load = nil, artifact.ID{}, 0
				driver.ResetStagePeakBytes()
				start := time.Now()
				defer func() {
					if t.Failed() {
						t.Logf("failed %s seed %d after %s stages %+v", label, seed, time.Since(start), stages)
					}
				}()
				post("/v1/videos/generations", request, &answer)
				wall, peak := time.Since(start), driver.StagePeakBytes()
				var passes []string
				for _, p := range stages {
					peak = max(peak, p.PeakDeviceBytes)
					if strings.HasSuffix(p.Name, " sample") || strings.HasSuffix(p.Name, "upscale") {
						for range p.Times {
							passes = append(passes, p.Name)
						}
					}
				}
				t.Logf("%s preset %s seed %d wall %s load %s peak VRAM %d process high water RSS %d run %s passes %v", label, preset, seed, wall, load, peak, testcheck.Must(processmeasure.SelfPeakWorkingSet())(t), run, passes)
				if len(answer.Data) != 1 || !run.Valid() {
					t.Fatal("missing served clip or run", answer, run)
				}
				want := []string{"pass-one sample"}
				if preset == "final" {
					want = append(want, "upscale", "refine sample")
				}
				if label == "finish" && strings.HasPrefix(scope, "identity/") {
					want[0] = "reuse pass-one sample"
				}
				if replay {
					want = nil
					if load != 0 {
						t.Fatal("replay loaded the model")
					}
				}
				if !slices.Equal(passes, want) {
					t.Fatalf("expected %v, observed %+v", want, stages)
				}
				at := testcheck.Must(url.ParseRequestURI(answer.Data[0].URL))(t)
				if at.Path != "/artifacts/content" {
					t.Fatal("unexpected served clip URL", at)
				}
				id := testcheck.Must(artifact.ParseID(at.Query().Get("id")))(t)
				raw := testcheck.Must(artifact.RequireTypedContent(t.Context(), db, id))(t)
				frames, track := readEdit(t, raw.Data, grid)
				if !bytes.Equal(soundtrack, track) {
					t.Fatal("changed the original soundtrack")
				}
				return studioClip{id, run, sha256.Sum256(frames), raw.Data, wall, peak}
			}
			check(t, arm.name, ask, soundtrack)
		}) {
			return
		}
	}
}
