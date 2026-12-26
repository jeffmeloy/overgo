//go:build modeltest

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/mediatest"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// Exercise Studio's normal request, persistence, composition and edit paths.
// At the video boundary replay the two pinned Ines performances by portrait
// and recording. Render only the changed reply at the fixture canvas and seed.
type dialogueRenderer func(audio artifact.ID, speaker, portrait, prompt string) artifact.ID

func (draw dialogueRenderer) RoundTrip(r *http.Request) (*http.Response, error) {
	defer r.Body.Close()
	var req struct {
		Prompt string
		Audio  artifact.ID                      `json:"driving_audio"`
		Images []struct{ Label, SHA256 string } `json:"reference_images"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		return nil, err
	}
	if r.URL.Path != "/v1/videos/generations" || len(req.Images) != 1 || !req.Audio.Valid() {
		return nil, fmt.Errorf("unexpected dialogue request %s %+v", r.URL, req)
	}
	clip := draw(req.Audio, req.Images[0].Label, req.Images[0].SHA256, req.Prompt)
	body := fmt.Sprintf(`{"data":[{"url":"/artifacts/content?id=%s"}]}`, clip)
	return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(body))}, nil
}

func TestAvatarDirectedDialogue(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	experiments := roots.RoleRoot(dataroot.RoleExperiments)
	base := filepath.Join(experiments, "h3-video", "avatar-ines")
	portrait := filepath.Join(experiments, "z-image-turbo", "bookstudio-client", "portrait", "output.png")
	pinShotFixtures(t, map[string]string{portrait: "003092bfc81b1ec1345a5ec4e359d0b757c68925517582d501c72bef25cbaa29"})
	private, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	t.Setenv(dataroot.Env, filepath.Dir(private.Store))
	st := bookstudio.Studio{Store: store, Folder: t.TempDir(), Server: "http://127.0.0.1", Client: &http.Client{}}
	defer st.Close()
	attach := func(t *testing.T, path, kind string) artifact.ID {
		t.Helper()
		data := testcheck.Must(artifact.ReadContentFile(path))(t)
		content := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: kind, Schema: "test.dialogue.v1"}.OwnedContentBytes(data))(t)
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "dialogue/" + content.Descriptor.ID.String(), Contents: []artifact.Content{content}}))(t)
		return content.Descriptor.ID
	}
	inesPath, lateAudio, earlyClip, control := inesFixtures(t, base)
	ines := bookstudio.Presenter{ID: "ines", Portrait: attach(t, inesPath, media.PNGMediaType), Framing: "headshot", Layout: "full", LikenessConsent: true}
	star := bookstudio.Presenter{ID: "astronomer", Portrait: attach(t, portrait, media.PNGMediaType), Framing: "bust", Layout: "full", LikenessConsent: true}
	var sources [3]bookstudio.AudioSource
	clips := [3]string{earlyClip, "", filepath.Join(base, "late", "clip.mp4")}
	waves := [3]string{filepath.Join(base, "early.wav"), filepath.Join(t.TempDir(), "reply.wav"), lateAudio}
	pinShotFixtures(t, map[string]string{
		waves[0]: "d25a0fa29dfbc7c17a7780b4f2b360d27b7b333e9b4b9008f7dbd46162cc7e85",
		clips[2]: "f6e4c89914d113bac30d20a62e66ed4316a4cf4a70bd89fb039324879d892302",
	})
	tool := testcheck.Must(media.FFmpeg())(t)
	decode := func(t *testing.T, path string, args ...string) []byte {
		t.Helper()
		args = append([]string{"-v", "error", "-i", path}, args...)
		return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: tool, Args: append(args, "pipe:1")}))(t)
	}
	// Put a different generated voice on the same sample clock as both
	// recorded lines. Leave the last 26 frames silent in both cue orders.
	const rate = 44100
	const change, end = 30 * rate / 24, 56 * rate / 24
	sound := testcheck.Must(media.DecodeFloat32LE(decode(t, control, "-vn", "-ac", "1", "-ar", "44100", "-f", "f32le")))(t)
	if len(sound) < change {
		t.Fatal("short control track")
	}
	reply := make([]float32, end)
	copy(reply, sound[:change])
	testcheck.NoError(t, os.WriteFile(waves[1], testcheck.Must(media.EncodeWAVPCM16(reply, rate))(t), 0600))
	for i, file := range waves {
		sources[i] = bookstudio.AudioSource{Title: filepath.Base(file), Parts: []artifact.ID{attach(t, file, media.WAVMediaType)}}
	}
	ranges := []bookstudio.AudioRange{
		{To: end, Speaker: ines.ID},
		{From: end, To: 2 * end},
		{From: 2 * end, To: 3 * end, Speaker: ines.ID},
	}
	production := bookstudio.Production{Mode: "avatar-audio", Avatar: "minimax-h3-ref2va", Presenters: []bookstudio.Presenter{ines, star},
		Recording: sources[0].Parts[0], Sources: sources[:], Ranges: ranges}
	id := testcheck.Must(st.Create(t.Context(), bookstudio.Film{Script: bookstudio.Script{Title: "Dialogue"}, Production: production}, ""))(t).ID
	run := func(t *testing.T, expected []int, draw func(string) string) *bookstudio.State {
		t.Helper()
		st.Client.Transport = dialogueRenderer(func(audio artifact.ID, speaker, picture, prompt string) artifact.ID {
			if len(expected) == 0 {
				t.Fatal("redrew an unchanged turn")
			}
			i := expected[0]
			expected = expected[1:]
			person := ines
			if i == 1 {
				person = star
			}
			if speaker != person.ID || picture != person.Portrait.DigestHex() || audio != sources[i].Parts[0] {
				t.Fatalf("turn %d sent %s, %s, %s", i, speaker, picture, audio)
			}
			if i == 1 {
				clips[i] = draw(prompt)
			}
			return attach(t, clips[i], media.MP4MediaType)
		})
		testcheck.NoError(t, st.Run(t.Context(), id, "", bookstudio.Filming, func(s string) { t.Log(s) }))
		state := testcheck.Must(st.State(t.Context(), id))(t)
		if len(expected) != 0 || len(state.Screens) != 3 {
			t.Fatalf("missing requests %v, screens %+v", expected, state.Screens)
		}
		for i, screen := range state.Screens {
			speaker := ines.ID
			if i == 1 {
				speaker = ""
				if draw != nil {
					speaker = star.ID
				}
			}
			if screen.Sound != sources[i].Parts[0] || screen.At != i*end || screen.Samples != end || screen.Speaker != speaker {
				t.Fatalf("turn %d: %+v", i, screen)
			}
		}
		return state
	}
	edit := func(t *testing.T, i int, field, was, to string) {
		t.Helper()
		testcheck.Must(st.Edit(t.Context(), bookstudio.Edit{Film: id, At: []string{"production", "ranges", fmt.Sprint(i), field},
			Was: json.RawMessage(was), To: json.RawMessage(to)}))(t)
	}
	alone := run(t, []int{0, 2}, nil)
	if alone.Screens[0].Clip != alone.Recorded[0].Raw || !alone.Screens[0].Clip.Valid() {
		t.Fatal("the first speaker should be alone")
	}
	for _, i := range []int{0, 2} {
		edit(t, i, "performance", "null", `{"listener":"astronomer"}`)
	}
	fixed := run(t, nil, nil)
	for i, shot := range fixed.Recorded {
		if shot.Raw != alone.Recorded[i].Raw || shot.Clip == shot.Raw {
			t.Fatal("adding a listener must only recompose the existing draw")
		}
	}
	// Each 480x576 performance fills 640x768 centred in its half of the
	// 1344x768 frame. Keep the same 144x172 face scale as the speech oracle.
	const w, h = 144, 172
	thumbnail := func(path string) []byte {
		return decode(t, path, "-vf", "scale=144:172", "-pix_fmt", "gray", "-f", "rawvideo")
	}
	starFace, inesFace := thumbnail(portrait), thumbnail(inesPath)
	// Compare the central face, excluding the sky. A single portrait
	// repeats for all frames while the returning take uses its whole clip.
	faceDistance := func(pixels, ref []byte) int64 {
		var total int64
		for j, x := range pixels {
			if j%w < 36 || j%w >= 108 || j/w%h < 36 || j/w%h >= 118 {
				continue
			}
			d := int64(x) - int64(ref[j%len(ref)])
			total += d * d
		}
		return total
	}
	pair := func(t *testing.T, state *bookstudio.State, i int) []byte {
		t.Helper()
		made, found, err := artifact.ReadContent(t.Context(), store, state.Screens[i].Clip)
		testcheck.NoError(t, err)
		if !found {
			t.Fatal("missing composition")
		}
		path := filepath.Join(t.TempDir(), "pair.mp4")
		testcheck.NoError(t, os.WriteFile(path, made.Data, 0600))
		hash := func(path string) []byte {
			return decode(t, path, "-map", "0:a:0", "-c:a", "copy", "-f", "hash", "-hash", "sha256")
		}
		if !bytes.Equal(hash(clips[i]), hash(path)) {
			t.Fatal("composition replaced the speaker's audio")
		}
		requireSourceAudio(t, func(file string) []float32 {
			return testcheck.Must(media.DecodeFloat32LE(decode(t, file, "-vn", "-f", "f32le")))(t)
		}, path, waves[i])
		crop := func(x int) []byte {
			data := decode(t, path, "-an", "-vf", fmt.Sprintf("crop=640:768:%d:0,scale=%d:%d", x, w, h), "-pix_fmt", "gray", "-f", "rawvideo")
			if len(data) != 56*w*h {
				t.Fatal("wrong composition duration")
			}
			return data
		}
		active, held := crop(16), crop(688)
		activeFace, heldFace := starFace, inesFace
		if i != 1 {
			active, held = held, active
			activeFace, heldFace = heldFace, activeFace
		}
		if faceDistance(active, activeFace) >= faceDistance(active, heldFace) || faceDistance(held, heldFace) >= faceDistance(held, activeFace) {
			t.Fatalf("turn %d lost a cast member", i)
		}
		// Compression can still move a few luma levels on a held frame.
		var motion, still, contrast int
		for j := w * h; j < len(active); j++ {
			d := int(active[j]) - int(active[j-w*h])
			motion += max(d, -d)
			d = int(held[j]) - int(held[j-w*h])
			still += max(d, -d)
			d = int(held[j]) - int(held[j-1])
			contrast += max(d, -d)
		}
		t.Logf("turn %d motion %d, listener %d", i, motion, still)
		if still >= motion || still >= contrast || still >= len(held)-w*h {
			t.Fatal("listener missing or moving")
		}
		return active
	}
	t.Run("fixed", func(t *testing.T) {
		first := pair(t, fixed, 0)
		last := pair(t, fixed, 2)
		mediatest.InesSpeech(t, clips[0], first, [2]bool{true, false})
		mediatest.InesSpeech(t, clips[2], last, [2]bool{false, true})
		if faceDistance(last, first) >= faceDistance(last, starFace) {
			t.Fatal("return lost the speaking face")
		}
	})
	t.Run("reply", func(t *testing.T) {
		// Change only when the gesture is requested. Keep the speech,
		// expression, gaze, seed and canvas fixed. A natural pause or
		// head turn by itself cannot distinguish the two prompts.
		const still = "hands out of frame"
		const wave = "raises a hand beside the face and waves"
		var sides [2][2]int
		var previous artifact.ID
		edit(t, 1, "speaker", "null", `"astronomer"`)
		was := "null"
		for arm, gesture := range [][2]string{{still, wave}, {wave, still}} {
			to := fmt.Sprintf(`{"listener":"ines","cues":[
				{"from":0,"to":%d,"expression":"neutral","gaze":"at the camera","gesture":%q},
				{"from":%d,"to":%d,"expression":"closed-mouth smile","gaze":"to the right","gesture":%q}]}`,
				change, gesture[0], change, end, gesture[1])
			edit(t, 1, "performance", was, to)
			was = to
			state := run(t, []int{1}, func(prompt string) string {
				want := "From 0.000000 to 1.250000 seconds, expression: neutral. gaze: at the camera. gesture: " + gesture[0] +
					". At 1.250000 seconds the person finishes the gesture and returns to a relaxed resting pose. From 1.250000 to 2.333333 seconds, expression: closed-mouth smile. gaze: to the right. gesture: " + gesture[1] + "."
				if !strings.HasSuffix(prompt, want) {
					t.Fatalf("wrong cue clock or actor: %q", prompt)
				}
				out := filepath.Join(t.TempDir(), "reply")
				testcheck.NoError(t, runEvaluationCommand("-render-ref2va", prompt,
					"-model-path", roots.References("bookstudio"), "-ref-image", portrait, "-driving-audio", waves[1], "-text-encoder", "platos-key-4b", "-seed", "42",
					"-render-set", "width=320,height=384,frames=56,refine_width=480,refine_height=576", "-media-out", out))
				return filepath.Join(out, "clip.mp4")
			})
			if len(state.Recorded) != 3 || state.Recorded[0] != fixed.Recorded[0] || state.Recorded[2] != fixed.Recorded[1] || state.Recorded[1].Raw == previous {
				t.Fatal("the reply alone must change")
			}
			previous = state.Recorded[1].Raw
			pixels := pair(t, state, 1)
			var lips [2]int
			for window, start := range []int{0, 30} {
				for n := start + 1; n <= start+24; n++ {
					for y := h / 4; y < 3*h/4; y++ {
						for x := range w {
							i := (n*h+y)*w + x
							d := int(pixels[i]) - int(pixels[i-w*h])
							if x < w/5 || x >= 4*w/5 {
								sides[arm][window] += max(d, -d)
							}
							if x >= w*2/5 && x < w*3/5 && y >= h/2 && y < 2*h/3 {
								lips[window] += max(d, -d)
							}
						}
					}
				}
			}
			t.Logf("arm %d, mouth motion %v, side motion %v", arm, lips, sides[arm])
			if lips[0] <= lips[1] {
				t.Errorf("arm %d: expected speech before the pause", arm)
			}
		}
		if sides[0][1] <= sides[0][0] || sides[1][0] <= sides[0][0] || sides[1][1] >= sides[0][1] {
			t.Fatal("side motion did not follow the gesture edit")
		}
	})
}
