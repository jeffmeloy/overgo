//go:build modeltest

package latentvideo

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"io"
	"math"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/mediatest"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
)

// Pin the receipts, including their file and source identities, measured stage costs and generation settings.
var avatarShots = []struct{ name, wav, receipt string }{
	{"first", "early.wav", "2d93fd592cf19362b4dedd17a18d789ea51eacc659624eb49d36fd4590c5604f"},
	{"late", "late.wav", "f16e0cbaa2b354273552667c265fe3b46699b2fea2816dd518dc27b58e5d62cc"},
	{"control", "", "bbf8649e033d6989435e8a1394b25587405e41eec4d14dc73c6294343f958405"},
}

type avatarFixture struct {
	runtime               Ref2VARuntime
	request               Ref2VAShot
	clips                 Ref2VAClips
	mp4                   []byte
	first, refine, decode time.Duration
}

func savedAvatar(t testing.TB, index int) avatarFixture {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines")
	tc := avatarShots[index]
	dir := filepath.Join(base, tc.name)
	raw := testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, "shot.json")))(t)
	if artifact.SHA256Hex(raw) != tc.receipt {
		t.Fatal("changed avatar receipt", tc.name)
	}
	var shot struct {
		Prompt        string
		Seed          int64
		Canvases      [2]image.Point
		Frames        int
		Inputs, Files map[string]artifact.ID
		References    []artifact.ID
		Stages        []processmeasure.Part
	}
	testcheck.NoError(t, json.Unmarshal(raw, &shot))
	store := overgodbtest.Open(t, t.TempDir())
	f := avatarFixture{runtime: Ref2VARuntime{root: roots.References("bookstudio"), store: store}}
	attach := func(name, kind string, want artifact.ID) artifact.ID {
		data := testcheck.Must(artifact.ReadContentFile(filepath.Join(base, name)))(t)
		content := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: kind, Schema: "test.avatar.v1"}.OwnedContentBytes(data))(t)
		if content.Descriptor.ID != want {
			t.Fatal("changed avatar input", name)
		}
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "avatar/" + name, Contents: []artifact.Content{content}}))(t)
		return want
	}
	a, b := shot.Canvases[0], shot.Canvases[1]
	f.request = Ref2VAShot{Prompt: shot.Prompt, Seed: shot.Seed, Width: a.X, Height: a.Y, RefineWidth: b.X, RefineHeight: b.Y,
		PlatosKey: true, Picture1: attach("ines.png", "image/png", shot.References[0])}
	if tc.wav != "" {
		f.request.DrivingAudio = attach(tc.wav, "audio/wav", shot.Inputs["driving_audio"])
	} else {
		f.request.Frames = shot.Frames
	}
	testcheck.NoError(t, f.request.Validate())
	draw := testcheck.Must(f.runtime.prepare(t.Context(), f.request))(t)
	testcheck.NoError(t, f.runtime.Close())
	if draw.Draft || draw.Frames != shot.Frames {
		t.Fatalf("default shot draft=%t frames=%d", draw.Draft, draw.Frames)
	}
	file := func(name string) string {
		path := filepath.Join(dir, name)
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t) != shot.Files[name] {
			t.Fatal("changed saved file", path)
		}
		return path
	}
	f.mp4 = testcheck.Must(artifact.ReadContentFile(file("clip.mp4")))(t)
	f.clips = Ref2VAClips{First: file("pass-one/clip.safetensors"), Refined: file("refine/clip.safetensors"), driving: draw.DrivingAudio}
	for i, path := range []string{f.clips.First, f.clips.Refined} {
		_, _, grid, _, err := readRef2VALatents(path)
		testcheck.NoError(t, err)
		if grid[0] != fl2vaLatentFrames(shot.Frames) || image.Pt(grid[2]*fl2vaStride, grid[1]*fl2vaStride) != shot.Canvases[i] {
			t.Fatalf("wrong clip grid %v for %s", grid, path)
		}
	}
	for _, part := range shot.Stages {
		switch part.Name {
		case "pass-one condition", "pass-one sample":
			f.first += part.Wall
		case "upscale", "refine condition", "refine sample":
			f.refine += part.Wall
		case "decode":
			f.decode += part.Wall
		}
	}
	t.Logf("%s saved pass one %s, upscale and refinement %s, decode and mux %s, stage sum %s", tc.name, f.first, f.refine, f.decode, f.first+f.refine+f.decode)
	return f
}

const avatarWidth, avatarHeight, avatarFrames = 480, 576, 56
const avatarPlane = avatarWidth * avatarHeight

// MP4 publication precedes playback. Time the first entire decoded luma plane, and drain both tracks
// without pacing. Hash the decoded soundtrack to catch even a one-sample displacement between arms.
type avatarPlayback struct {
	pixels      []byte
	audio       string
	start       time.Time
	first, wall time.Duration
}

func (p *avatarPlayback) Write(data []byte) (int, error) {
	if len(p.pixels)+len(data) > cap(p.pixels) {
		return 0, io.ErrShortBuffer
	}
	p.pixels = append(p.pixels, data...)
	if p.first == 0 && len(p.pixels) >= avatarPlane {
		p.first = time.Since(p.start)
	}
	return len(data), nil
}

func playAvatar(t testing.TB, data []byte) avatarPlayback {
	t.Helper()
	want := media.MP4Shape{Width: avatarWidth, Height: avatarHeight, Frames: avatarFrames, FPS: refFPS}
	if got := testcheck.Must(media.DecodeMP4Shape(data))(t); got != want {
		t.Fatalf("playback geometry %+v, want %+v", got, want)
	}
	p := avatarPlayback{pixels: make([]byte, 0, avatarFrames*avatarPlane)}
	var audio bytes.Buffer
	cmd := processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Stdin: bytes.NewReader(data), Stdout: &p, Stderr: &audio,
		Args: []string{"-v", "error", "-i", "pipe:0", "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1",
			"-map", "0:a:0", "-f", "hash", "-hash", "sha256", "pipe:2"}}
	p.start = time.Now()
	result, err := processcontrol.Run(t.Context(), cmd)
	p.wall = time.Since(p.start)
	p.audio = audio.String()
	if err != nil || result.ExitCode != 0 || !bytes.HasPrefix(audio.Bytes(), []byte("SHA256=")) || len(p.pixels) != cap(p.pixels) {
		t.Fatalf("playback exit=%d error=%v luma bytes=%d audio=%q", result.ExitCode, err, len(p.pixels), p.audio)
	}
	return p
}

// Fixed regions cover the three frontal shots at delivery size. Correlation to the refined face measures
// appearance. Horizontal contrast in the inner mouth is a proxy for tooth detail that also includes
// closed lips. Measure motion error across the lips, window joins across the whole
// picture, and high-frequency flicker on the static sky, away from intentional motion.
type avatarDifference struct {
	FaceCorrelation, EyesMAE, LipsMAE, LipMotionMAE, JoinMAE float64
	TeethEdges, SkyShimmer                                   [2]float64
}

func compareAvatar(final, draft []byte) avatarDifference {
	eyes, lips := image.Rect(120, 162, 331, 234), image.Rect(155, 274, 304, 374)
	teeth := image.Rect(193, 300, 266, 347)
	face := image.Rect(113, 115, 350, 392)
	sky := image.Rect(0, 0, 64, 300)
	var d avatarDifference
	var x, y, xx, yy, xy float64
	var joins int
	for frame := range avatarFrames {
		start := frame * avatarPlane
		for j := face.Min.Y; j < face.Max.Y; j++ {
			for i := face.Min.X; i < face.Max.X; i++ {
				at := start + j*avatarWidth + i
				a, b := float64(final[at]), float64(draft[at])
				x, y, xx, yy, xy = x+a, y+b, xx+a*a, yy+b*b, xy+a*b
				point := image.Pt(i, j)
				if point.In(eyes) {
					d.EyesMAE += math.Abs(a - b)
				}
				if point.In(lips) {
					d.LipsMAE += math.Abs(a - b)
					if frame > 0 {
						d.LipMotionMAE += math.Abs((a - float64(final[at-avatarPlane])) - (b - float64(draft[at-avatarPlane])))
					}
				}
				if point.In(teeth) {
					d.TeethEdges[0] += math.Abs(a - float64(final[at-1]))
					d.TeethEdges[1] += math.Abs(b - float64(draft[at-1]))
				}
			}
		}
		if frame >= 2 {
			for k, arm := range [][]byte{final, draft} {
				for j := 0; j < sky.Max.Y; j++ {
					for i := 0; i < sky.Max.X; i++ {
						at := start + j*avatarWidth + i
						d.SkyShimmer[k] += math.Abs(float64(arm[at]) - 2*float64(arm[at-avatarPlane]) + float64(arm[at-2*avatarPlane]))
					}
				}
			}
		}
		// Include both edges of each five-frame crossfade, excluding the final window's tail.
		if frame >= fl2vaKeep && frame < avatarFrames-fl2vaOverlap && frame%fl2vaKeep <= fl2vaOverlap {
			joins++
			for at := start; at < start+avatarPlane; at++ {
				d.JoinMAE += math.Abs(float64(final[at]) - float64(final[at-avatarPlane]) - float64(draft[at]) + float64(draft[at-avatarPlane]))
			}
		}
	}
	count := func(r image.Rectangle, n int) float64 { return float64(r.Dx() * r.Dy() * n) }
	n := count(face, avatarFrames)
	d.FaceCorrelation = (xy - x*y/n) / math.Sqrt((xx-x*x/n)*(yy-y*y/n))
	d.EyesMAE /= count(eyes, avatarFrames)
	d.LipsMAE /= count(lips, avatarFrames)
	d.LipMotionMAE /= count(lips, avatarFrames-1)
	d.JoinMAE /= float64(joins * avatarPlane)
	for i := range 2 {
		d.TeethEdges[i] /= count(teeth, avatarFrames)
		d.SkyShimmer[i] /= count(sky, avatarFrames-2)
	}
	return d
}

func TestAvatarDecoderFixtures(t *testing.T) {
	var first avatarPlayback
	for i, tc := range avatarShots {
		f := savedAvatar(t, i)
		p := playAvatar(t, f.mp4)
		t.Logf("%s saved MP4 first frame %s, complete playback %s", tc.name, p.first, p.wall)
		if i == 0 {
			first = p
		}
		d := compareAvatar(first.pixels, p.pixels)
		t.Logf("first vs %s: %+v", tc.name, d)
		identical := i == 0
		if (first.audio == p.audio) != identical || (d.EyesMAE == 0) != identical || (d.LipsMAE == 0) != identical || (d.LipMotionMAE == 0) != identical || (d.JoinMAE == 0) != identical || !(d.FaceCorrelation > 0 && d.TeethEdges[1] > 0 && d.SkyShimmer[1] > 0) {
			t.Fatal("playback failed to distinguish the shifted pause or control")
		}
	}
}

// The control was saved with only 93 whole audio ticks. Re-encode that
// prefix against the saved picture to verify the original soundtrack, then
// supply the missing fraction of a tick independently. AAC's final packets
// depend on the tail, so trimming decoded AAC would change the comparison.
func controlSound(t *testing.T, f avatarFixture, saved string, video EncodedVideo) string {
	t.Helper()
	ctx := t.Context()
	_, tracks, err := openRef2VADecode(ctx, f.runtime.root, f.clips.Refined, f.clips.First)
	testcheck.NoError(t, err)
	wave := testcheck.Must(tracks.audio(ctx))(t)
	const original = 93 * 800
	const end = avatarFrames * 32000 / 24
	if wave.Format.SampleRate != 32000 || wave.Format.Channels != 2 || len(wave.Samples) != end*2 {
		t.Fatalf("control audio format %+v, %d samples", wave.Format, len(wave.Samples))
	}
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	encode := func(samples []float32) string {
		t.Helper()
		tracks.audio = func(context.Context) (media.DecodedAudio, error) {
			return media.DecodedAudio{Format: wave.Format, Samples: samples}, nil
		}
		mux := testcheck.Must(replaceRef2VASound(ctx, ffmpeg, EncodedVideo{Data: f.mp4}, tracks))(t)
		return playAvatar(t, mux.Data).audio
	}
	pcm := wave.Samples
	if got := encode(pcm[:2*original]); got != saved {
		t.Fatalf("control before endpoint correction: %q, want saved %q", got, saved)
	}
	// This shot has unity gain. Mirror both channels with the same fade.
	for i := range end - original {
		gain := float32(end-original-1-i) / float32(end-original)
		for ear := range 2 {
			if pcm[2*(original+i)+ear] != pcm[2*(original-1-i)+ear]*gain {
				t.Fatalf("control tail sample %d channel %d", i, ear)
			}
		}
	}
	checkMux(t, video, mp4Clip, pcm)
	return encode(pcm)
}

// TestAvatarDecoderTradeoff keeps the full H3 VAE in both arms. The saved runs spent more wall in
// conditioning and sampling than pixels. No Sol-H3 24L, FastH3 8L or NanoVSR weights accompanied them.
// Alternate the order and include file reads, weight uploads, tile transfers, resize and mux in decode.
// Only the live draft below is a whole request. The replay projections share measured earlier stages.
func TestAvatarDecoderTradeoff(t *testing.T) {
	var first avatarFixture
	var preview avatarPlayback
	var firstFinal []byte
	var firstDiff avatarDifference
	for i, tc := range avatarShots {
		f := savedAvatar(t, i)
		var played [2]avatarPlayback
		for j := range 2 {
			arm := (j + i) % 2
			clips := f.clips
			prefix := f.first + f.refine
			steps := len(Ref2VA().Sigmas) - 1
			canvas := image.Pt(avatarWidth, avatarHeight)
			if arm == 1 {
				clips.preview = canvas
				clips.Refined = ""
				canvas = image.Pt(f.request.Width, f.request.Height)
				prefix = f.first
			} else {
				steps += Ref2VA().RefineSteps
			}
			ctx, ledger := processmeasure.WithDeviceStages(t.Context(), driver.StagePeakBytes, driver.ResetStagePeakBytes)
			before := driver.ProcessCurrentBytes()
			start := time.Now()
			video := testcheck.Must(f.runtime.decode(ctx, clips))(t)
			wall := time.Since(start)
			parts := testcheck.Must(ledger.Parts())(t)
			if len(parts) != 1 || parts[0].PeakDeviceBytes <= before || driver.ProcessCurrentBytes() != before || video.Preset.Steps != steps || video.ChangedPixels == 0 {
				t.Fatalf("%s unexpected decode %+v, stages %+v", tc.name, video.Preset, parts)
			}
			p := playAvatar(t, video.Data)
			if arm == 1 {
				thumb := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Stdin: bytes.NewReader(video.Data), Args: []string{"-v", "error", "-i", "pipe:0", "-an", "-vf", "scale=144:172", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"}}))(t)
				mediatest.InesSpeech(t, tc.name, thumb, [2]bool{tc.name != "late", tc.name != "first"})
			}
			if arm == 0 {
				saved := playAvatar(t, f.mp4)
				want := saved.audio
				if tc.wav == "" {
					want = controlSound(t, f, saved.audio, video)
				}
				if p.audio != want || !bytes.Equal(p.pixels, saved.pixels) {
					t.Errorf("%s final replay audio %q, want %q, picture difference %+v", tc.name, p.audio, want, compareAvatar(saved.pixels, p.pixels))
				}
			}
			played[arm] = p
			projected := prefix + wall + p.wall
			t.Logf("%s %s: decode including transfers and mux %s, RGB pipe %d bytes, MP4 %d bytes, peak device %d bytes, first playable from replay %s, playback %s, projected total %s",
				tc.name, video.Preset.String(), wall, canvas.X*canvas.Y*video.Frames*media.RGBChannels, len(video.Data), parts[0].PeakDeviceBytes, wall+p.first, p.wall, projected)
		}
		final, draft := played[0], played[1]
		d := compareAvatar(final.pixels, draft.pixels)
		t.Logf("%s final vs draft (8-bit luma, paired values final then draft) %+v", tc.name, d)
		if final.audio != draft.audio || !(d.LipsMAE > 0 && d.TeethEdges[1] > 0) {
			t.Errorf("%s missing distinct preview or changed soundtrack", tc.name)
		}
		if i == 0 {
			first, preview, firstFinal, firstDiff = f, draft, final.pixels, d
		} else {
			checkPerformancePair(t, tc.name, firstDiff, d, compareAvatar(final.pixels, preview.pixels), compareAvatar(firstFinal, draft.pixels))
		}
	}
	// Verify the served runtime really skips both refinement stages and the latent upscaler, preserves
	// the recorded source line, and delivers the same pixels as replaying that shot's first pass.
	ctx, ledger := processmeasure.WithDeviceStages(t.Context(), driver.StagePeakBytes, driver.ResetStagePeakBytes)
	r := &first.runtime
	defer func() { testcheck.NoError(t, r.Close()) }()
	first.request.Preset = "draft"
	start := time.Now()
	testcheck.NoError(t, first.request.Validate())
	draw := testcheck.Must(r.prepare(ctx, first.request))(t)
	clips := testcheck.Must(r.integrate(ctx, draw))(t)
	video := testcheck.Must(r.decode(ctx, clips))(t)
	testcheck.NoError(t, r.Close())
	wall := time.Since(start)
	p := playAvatar(t, video.Data)
	parts := testcheck.Must(ledger.Parts())(t)
	t.Logf("live draft prepare through close %s, first playable %s, total incl. unpaced playback %s, stages %s", wall, wall+p.first, wall+p.wall, testcheck.Must(json.Marshal(parts))(t))
	if len(parts) != 3 || parts[0].Name != "pass-one condition" || parts[1].Name != "pass-one sample" || parts[2].Name != "decode" || clips.Upscaled != "" || clips.Refined != "" || clips.Tail != "" {
		t.Fatal("draft ran additional stages")
	}
	if p.audio != preview.audio || !bytes.Equal(p.pixels, preview.pixels) {
		t.Fatalf("live draft differs from first-pass replay: %+v", compareAvatar(preview.pixels, p.pixels))
	}
}

// Isolate the host cost of resizing and muxing a preview. Use downsampled delivered pixels as encoder
// input only. The quality comparison above always starts from the two original latents.
func BenchmarkAvatarDraftMux(b *testing.B) {
	f := savedAvatar(b, 0)
	w, h := f.request.Width, f.request.Height
	frames := testcheck.Must(media.DecodeEncodedVideoCovering(b.Context(), f.mp4, "", refFPS, avatarFrames, w, h))(b)
	pixels := testcheck.Must(packComfyScaledPlanar(frames, nil, w, h, avatarFrames))(b)
	tracks := fl2vaTracks{preview: image.Pt(avatarWidth, avatarHeight), clip: FL2VAClip{Format: mp4Clip, Video: SourceVideo{
		Width: w, Height: h, Frames: avatarFrames, Channels: media.RGBChannels, Pixels: pixels}},
		audio: func(context.Context) (media.DecodedAudio, error) { return *f.clips.driving, nil }}
	o := FL2VAOutput{profile: FL2VA(true, false, false)}
	var video EncodedVideo
	b.ReportAllocs()
	for b.Loop() {
		video = testcheck.Must(o.mux(b.Context(), tracks))(b)
	}
	if video.Width != avatarWidth || video.Height != avatarHeight || video.ChangedPixels == 0 || playAvatar(b, video.Data).audio != playAvatar(b, f.mp4).audio {
		b.Fatal("resized MP4 lost its canvas, motion or soundtrack")
	}
}

func checkPerformancePair(t *testing.T, name string, firstDiff, d, other, swapped avatarDifference) {
	t.Helper()
	// Compare the two assignments as pairs. A quieter final can give a smaller
	// temporal residual for both drafts even when the timing is wrong.
	for _, pair := range [][2]avatarDifference{{firstDiff, other}, {d, swapped}} {
		match, mismatch := pair[0], pair[1]
		if !(match.FaceCorrelation > mismatch.FaceCorrelation && match.EyesMAE < mismatch.EyesMAE && match.LipsMAE < mismatch.LipsMAE) {
			t.Fatalf("first vs %s: matched %+v, mismatched %+v", name, match, mismatch)
		}
	}
	if !(firstDiff.JoinMAE+d.JoinMAE < other.JoinMAE+swapped.JoinMAE && firstDiff.LipMotionMAE+d.LipMotionMAE < other.LipMotionMAE+swapped.LipMotionMAE) {
		t.Fatalf("first vs %s: seam and lip motion errors do not distinguish assignments: matched %+v %+v, swapped %+v %+v", name, firstDiff, d, other, swapped)
	}
}
