//go:build modeltest

package main

import (
	"bytes"
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/mediatest"
	"overgo/internal/modeltest"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// Only local generated characters. The pinned Ines performance turns and
// speaks for the first phrase, then becomes quiet. Put a second Ines at
// half scale beside her and pass a foreground screen across the speaker.
func TestAvatarCharacterReplacement(t *testing.T) {
	live := testcheck.Must(dataroot.Resolve())(t)
	exp := live.RoleRoot(dataroot.RoleExperiments)
	base := filepath.Join(exp, "h3-video", "avatar-ines")
	early, line := filepath.Join(base, "first", "clip.mp4"), filepath.Join(base, "early.wav")
	listener, target := filepath.Join(base, "ines.png"), filepath.Join(exp, "z-image-turbo", "bookstudio-client", "portrait", "output.png")
	pinShotFixtures(t, map[string]string{
		early:    "a635b63a0a076ed75463130e2c32522ad3bbca2de6e690a0bf37ac57c7a01a37",
		line:     "d25a0fa29dfbc7c17a7780b4f2b360d27b7b333e9b4b9008f7dbd46162cc7e85",
		listener: "a74bff24309f00c882a955ed30f34f4ea2b985988fc4dbf4dfb9cb9224ae6b4c",
		target:   "003092bfc81b1ec1345a5ec4e359d0b757c68925517582d501c72bef25cbaa29",
	})
	tool := testcheck.Must(media.FFmpeg())(t)
	run := func(t *testing.T, args ...string) []byte {
		t.Helper()
		return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: tool, Args: append([]string{"-v", "error"}, args...)}))(t)
	}
	compose := func(t *testing.T, speaker string) []byte {
		t.Helper()
		path := filepath.Join(t.TempDir(), "two.mp4")
		run(t, "-i", speaker, "-i", listener, "-filter_complex",
			"[0:v]pad=720:576[stage];[1:v]scale=240:288[listener];[stage][listener]overlay=480:288,"+
				"drawbox=x=336:y=0:w=64:h=576:c=orange:t=fill:enable='between(n,23,32)',"+
				"drawbox=x=0:y=0:w=400:h=576:c=orange:t=fill:enable='between(n,26,29)'[v]",
			"-map", "[v]", "-map", "0:a", "-c:a", "copy", "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p", path)
		return testcheck.Must(os.ReadFile(path))(t)
	}
	grid := media.MP4Shape{Width: 720, Height: 576, FPS: 24, Frames: 56}
	// Validate the speech and pause on the frontal Ines fixture. Raw
	// face-to-mouth contrast does not carry across portrait styles.
	mediatest.InesSpeech(t, early, run(t, "-i", early, "-vf", "scale=144:172", "-pix_fmt", "gray", "-f", "rawvideo", "-"), [2]bool{true, false})
	source := compose(t, early)
	before, audio := readEdit(t, source, grid)
	ref := run(t, "-i", target, "-vf", "scale=480:576", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-")
	// The portrait guide fits a 5:6 box inside the painted head mask.
	box := bookstudio.MaskStroke{Tool: "box", Points: []bookstudio.MaskPoint{{X: 120. / 720, Y: 54. / 576}, {X: 360. / 720, Y: 342. / 576}}}
	head := bookstudio.MaskStroke{Tool: "paint", Width: 320. / 576, Points: []bookstudio.MaskPoint{{X: 240. / 720, Y: 160. / 576}, {X: 240. / 720, Y: 236. / 576}}}
	screen := bookstudio.MaskStroke{Tool: "erase", Width: 64. / 576, Points: []bookstudio.MaskPoint{{X: 368. / 720}, {X: 368. / 720, Y: 1}}}
	track := bookstudio.TrackedSelection{Label: "speaker", To: 1, Keys: []bookstudio.MaskKeyframe{
		{Strokes: []bookstudio.MaskStroke{box, head}},
		{At: 23. / 56, Strokes: []bookstudio.MaskStroke{box, head, screen}},
		{At: 26. / 56, Occluded: true},
		{At: 30. / 56, Strokes: []bookstudio.MaskStroke{box, head, screen}},
		{At: 33. / 56, Strokes: []bookstudio.MaskStroke{box, head}},
	}}
	marks := func(width, x, y, right, ry, mx, my float64) map[string]bookstudio.MaskPoint {
		return map[string]bookstudio.MaskPoint{"left": {X: x / width, Y: y / 576}, "right": {X: right / width, Y: ry / 576}, "mouth": {X: mx / width, Y: my / 576}}
	}
	scores := map[string]performanceScore{}
	for _, arm := range []string{"LiveEdit", "transfer", "rerender"} {
		t.Run(arm, func(t *testing.T) {
			roots, db := activated.Root(t)
			var editor artifact.ID
			if arm == "LiveEdit" {
				editor = activated.Capability(t, db, modeltest.Directory(t, "LiveEdit"), recipe.TaskVideoGen).ID
				defer func() {
					_, err := capabilityruntime.ReleaseIdleSessions(context.Background())
					testcheck.NoError(t, err)
				}()
			}
			post, keep := editStudio(t, roots, db)
			track.Source = keep(source, media.MP4MediaType)
			person := bookstudio.Presenter{ID: "astronomer", LikenessConsent: true, Layout: "full", Framing: "bust", Portrait: keep(testcheck.Must(os.ReadFile(target))(t), media.PNGMediaType)}
			var f bookstudio.Saved
			post("create", map[string]any{"title": "Visiting astronomer", "production": bookstudio.Production{Presenters: []bookstudio.Presenter{person}, Footage: track.Source, Selections: []bookstudio.TrackedSelection{track}}}, &f)
			ask := map[string]any{"film": f.Film, "revision": f.Revision, "source": track.Source}
			start := time.Now()
			switch arm {
			case "LiveEdit":
				ask["object"] = map[string]any{"recipe": editor, "replacement": person.Portrait, "instruction": "Animate the illustrated woman with round black glasses on the left speaking, then pausing silently. Keep her face, hair and glasses.", "seed": 42}
			case "transfer":
				ask["character"] = map[string]any{"presenter": person.ID, "likeness_consent": true, "neutral": 45, "source": marks(720, 176, 208, 283, 207, 229, 320), "portrait": marks(480, 191, 249, 288, 243, 242, 336)}
			case "rerender":
				t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
				out := filepath.Join(t.TempDir(), "shot")
				testcheck.NoError(t, runEvaluationCommand("-render-ref2va", "A steady frontal close-up of the woman in <Picture 1>. She speaks clearly to camera, pausing silently with her lips closed. Her head remains still. Static camera.",
					"-model-path", live.References("bookstudio"), "-ref-image", target, "-driving-audio", line, "-text-encoder", "platos-key-4b", "-seed", "42",
					"-render-set", "width=320,height=384,frames=56,refine_width=480,refine_height=576", "-media-out", out))
				ask["candidate"] = keep(compose(t, filepath.Join(out, "clip.mp4")), media.MP4MediaType)
			}
			var result artifact.ID
			post("alternate", ask, &result)
			t.Logf("%s %s, from saved mask through tracking and packaging %s", arm, result, time.Since(start))
			content, found, err := artifact.ReadContent(t.Context(), db, result)
			if err != nil || !found {
				t.Fatalf("missing alternate: %v", err)
			}
			after, sound := readEdit(t, content.Data, grid)
			if !bytes.Equal(audio, sound) {
				t.Fatal("soundtrack changed")
			}
			scores[arm] = scorePerformance(t, before, after, ref, arm == "transfer")
		})
	}
	if got, ok := scores["transfer"]; ok {
		for _, other := range []string{"LiveEdit", "rerender"} {
			if s, ok := scores[other]; ok && (got.pose >= s.pose || got.speech <= s.speech) {
				t.Errorf("transfer %+v must follow source pose and speech more closely than %s %+v", got, other, s)
			}
		}
	}
}

type performanceScore struct{ pose, speech float64 }

func scorePerformance(t *testing.T, before, after, ref []byte, require bool) performanceScore {
	t.Helper()
	const w, h = 720, 576
	const stride = w * h * 3 / 2
	// Independent of the mask rasterizer, including shared chroma.
	for n := range 56 {
		start := n * stride
		for y := range h {
			for x := range w {
				if n < 26 || n >= 30 {
					dx, dy := 2*x+1-480, max(0, 320-2*y-1, 2*y+1-472)
					if dx*dx+dy*dy < 320*320 && (n < 23 || n >= 33 || x < 336) {
						continue
					}
				}
				i := start + y*w + x
				u := start + w*h + y/2*(w/2) + x/2
				v := u + w*h/4
				if before[i] != after[i] || before[u] != after[u] || before[v] != after[v] {
					t.Fatalf("changed foreground, listener or background at %d/%d,%d", n, x, y)
				}
			}
		}
	}
	// Register each clip to its own quiet eye band. Measure lip changes
	// after removing that translation, on the very same frame clock.
	type sample struct{ x, y, lip float64 }
	observe := func(p []byte, n int) sample {
		best := math.MaxInt
		result := sample{}
		for dy := -40; dy <= 40; dy += 2 {
			for dx := -40; dx <= 40; dx += 2 {
				total := 0
				for y := 172; y < 240; y += 4 {
					for x := 140; x < 312; x += 4 {
						d := int(p[n*stride+(y+dy)*w+x+dx]) - int(p[45*stride+y*w+x])
						total += max(d, -d)
					}
				}
				if total < best {
					best = total
					result = sample{x: float64(dx), y: float64(dy)}
				}
			}
		}
		for y := 294; y < 346; y++ {
			for x := 192; x < 266; x++ {
				d := int(p[n*stride+(y+int(result.y))*w+x+int(result.x)]) - int(p[45*stride+y*w+x])
				result.lip += float64(max(d, -d))
			}
		}
		return result
	}
	var pose, still, product, xx, yy, sx, sy float64
	var sourceLips, resultLips [26]float64
	var spoken, quiet float64
	var matched int
	for n := range 56 {
		if n >= 26 && n < 30 {
			continue
		}
		a, b := observe(before, n), observe(after, n)
		pose += math.Hypot(a.x-b.x, a.y-b.y)
		still += math.Hypot(a.x, a.y)
		sx += a.lip
		sy += b.lip
		product += a.lip * b.lip
		xx += a.lip * a.lip
		yy += b.lip * b.lip
		if n < 26 {
			sourceLips[n], resultLips[n] = a.lip, b.lip
			spoken += b.lip
		} else {
			quiet += b.lip
		}
		// Check placement of this frontal overlay against its exact source
		// crop. Pixel distance cannot judge identity across framing changes
		// or the realism of a generated face during a turn.
		var old, new int64
		for y := 154; y < 276; y++ {
			for x := 132; x < 296; x++ {
				i := n*stride + (y+int(b.y))*w + x + int(b.x)
				d := int64(after[i]) - int64(before[n*stride+(y+int(a.y))*w+x+int(a.x)])
				old += d * d
				d = int64(after[i]) - int64(ref[(y+40)*480+x+10])
				new += d * d
			}
		}
		if new < old {
			matched++
		} else if require {
			t.Errorf("frame %d closer to source %d than portrait %d", n, old, new)
		}
	}
	// Centre both traces so a constant lip offset earns no credit.
	correlation := 0.
	xx -= sx * sx / 52
	yy -= sy * sy / 52
	if xx > 0 && yy > 0 {
		correlation = (product - sx*sy/52) / math.Sqrt(xx*yy)
	}
	t.Logf("closer to aligned portrait pixels %d/52, 4 hidden, eye displacement error %.1f (static %.1f), lip similarity %.4f, speaking %.0f vs quiet %.0f", matched, pose, still, correlation, spoken, quiet)
	// A time-shifted performance can get the two windows right. The
	// speaking phrase must correlate best at the original timing. A
	// circular shift leaves both means and magnitudes unchanged.
	if require {
		var aligned float64
		for shift := range sourceLips {
			var dot float64
			for i, x := range sourceLips {
				dot += x * resultLips[(i+shift)%len(resultLips)]
			}
			if shift == 0 {
				aligned = dot
			} else if dot >= aligned {
				t.Errorf("lip motion matches a shift of %d frames as well as the source clock", shift)
			}
		}
	}
	if require && (pose >= still || spoken <= quiet || correlation <= 0) {
		t.Error("lost source pose, speech or pause")
	}
	return performanceScore{pose, correlation}
}
