//go:build modeltest

package latentvideo

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

func TestAudioVAEDecodeAndMP4Mux(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := roots.References("minimax-h3", "74f340a66930dc5c")
	output := FL2VAOutput{
		profile:   FL2VA(true, false, false),
		audioPath: FL2VAAudioPath(root),
		audioID:   testcheck.Must(artifact.ParseID("file:sha256:8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"))(t),
	}
	const frames, height, width = 5, 32, 64
	v := SourceVideo{Frames: frames, Height: height, Width: width, Channels: 3, Pixels: make([]float32, frames*height*width*3)}
	for i, pixels := range movingClip(frames, height, width) {
		testcheck.NoError(t, media.CopyPlanarFrames(v.Pixels, frames, i, pixels, 1, 0, 3, 1, width*height))
	}
	clip := FL2VAClip{Video: v, AudioLatent: make([]float32, 8*64)}
	for i := range clip.AudioLatent {
		clip.AudioLatent[i] = float32((i*37+13)%127-63) / 32
	}
	testcheck.NoError(t, clip.Validate())
	missing := output
	missing.audioPath = filepath.Join(t.TempDir(), "missing.safetensors")
	failed := testcheck.Must(missing.integrate(t.Context(), fl2vaPrepared{clip: clip}))(t)
	if video, err := missing.mux(t.Context(), failed); !errors.Is(err, os.ErrNotExist) || len(video.Data) != 0 {
		t.Fatalf("missing audio VAE yielded %d video bytes, error %v", len(video.Data), err)
	}
	// Reuse the same decoded PCM when checking the two containers.
	decode := func(clip FL2VAClip) (fl2vaTracks, media.DecodedAudio) {
		tracks := testcheck.Must(output.integrate(t.Context(), fl2vaPrepared{clip: clip}))(t)
		a := testcheck.Must(tracks.audio(t.Context()))(t)
		tracks.audio = func(context.Context) (media.DecodedAudio, error) { return a, nil }
		return tracks, a
	}
	tracks, a := decode(clip)
	if a.Format.SampleRate != 32000 || a.Format.Channels != 2 || a.Format.Encoding != "pcm-f32le" || len(a.Samples) != 2*6666 {
		t.Fatalf("audio format %+v, samples %d", a.Format, len(a.Samples))
	}
	// MiniMaxH3::AudioVAERunner::decode at 532d2c15, ggml CPU,
	// [8,2,32,1] as filled above. RMS per 800 samples and signed edge
	// samples of each stream. ggml rounds im2col to half, Go keeps F32.
	want := [2][8]float64{
		{.609123, .709276, .719409, .542204, .657993, .697028, .517852, .372270},
		{.635054, .510573, .369749, .674822, .720629, .603917, .674849, .604180},
	}
	// Allow one binary16 rounding at each of the seven upsamplers
	// and the final projection. RMS averages over the output hop.
	rounding := math.Ldexp(1, -11)
	peakError := float64(len(audioStrides)+1) * rounding
	for stream, bands := range want {
		for tick, rms := range bands {
			var energy float64
			for i := range 800 {
				x := float64(a.Samples[(tick*800+i)*2+stream])
				energy += x * x
			}
			if got := math.Sqrt(energy / 800); math.IsNaN(got) || math.Abs(got-rms) > peakError {
				t.Fatalf("stream %d tick %d RMS %.6f, reference %.6f", stream, tick, got, rms)
			}
		}
	}
	for i, want := range map[int]float32{0: -.229334, 1: -.311435, 6400: .078352, 6401: -.976853, 12798: -.173271, 12799: -.049859} {
		if diff := math.Abs(float64(a.Samples[i] - want)); diff > peakError {
			t.Errorf("sample %d differs by %g", i, diff)
		}
	}
	// Preserve the model samples above. Only the uncovered 266 samples
	// per ear may be supplied by a tapered reflection of the last tick.
	for i := range 266 {
		for ch := range 2 {
			want := a.Samples[(6399-i)*2+ch] * (float32(265-i) / 266)
			if a.Samples[(6400+i)*2+ch] != want {
				t.Fatalf("wrong endpoint at %d channel %d", i, ch)
			}
		}
	}
	for _, format := range []ClipFormat{mp4Clip, webmClip} {
		tracks.clip.Format = format
		video := testcheck.Must(output.mux(t.Context(), tracks))(t)
		checkMux(t, video, format, a.Samples)
		quiet := clip
		quiet.Silent, quiet.Format = true, format
		plain := testcheck.Must(missing.integrate(t.Context(), fl2vaPrepared{clip: quiet}))(t)
		muted := testcheck.Must(missing.mux(t.Context(), plain))(t)
		checkMux(t, muted, format, nil)
		if format == mp4Clip {
			old := testcheck.Must(WriteClip(t.Context(), mp4Clip, ClipFinish{}, 24, SignedUnitPixels, func(sink VideoFrameSink) error {
				for i, pixels := range movingClip(frames, height, width) {
					if err := sink(i, pixels, height, width); err != nil {
						return err
					}
				}
				return nil
			}))(t)
			if !bytes.Equal(muted.Data, old.Data) {
				t.Fatal("silent MP4 changed")
			}
		}
	}
	// Fantasi rounds two and five seconds to 56 and 124 frames. The
	// 107-frame continuation also rounds down. 39 frames fit exactly.
	for _, tc := range []struct{ frames, ticks, samples int }{{39, 65, 52000}, {56, 93, 74666}, {107, 178, 142666}, {124, 207, 165333}} {
		long := clip
		long.Video.Frames = tc.frames
		long.Video.Pixels = make([]float32, tc.frames*height*width*3)
		long.AudioLatent = make([]float32, tc.ticks*64)
		for i := range long.AudioLatent {
			long.AudioLatent[i] = clip.AudioLatent[i%len(clip.AudioLatent)]
		}
		testcheck.NoError(t, long.Validate())
		tracks, a := decode(long)
		if len(a.Samples) != tc.samples*2 {
			t.Fatal("wrong audio trim")
		}
		for _, format := range []ClipFormat{mp4Clip, webmClip} {
			tracks.clip.Format = format
			checkMux(t, testcheck.Must(output.mux(t.Context(), tracks))(t), format, a.Samples)
		}
	}
}

func checkMux(t *testing.T, video EncodedVideo, format ClipFormat, pcm []float32) {
	t.Helper()
	published := testcheck.Must(VideoContent(video))(t)
	var replayed EncodedVideo
	testcheck.NoError(t, replayed.DecodeContent(published))
	if replayed.Frames != video.Frames || replayed.FPS != 24 || replayed.Width != video.Width || replayed.Height != video.Height || replayed.MediaType != "video/"+string(format) {
		t.Fatalf("wrong %s replay geometry", format)
	}
	run := func(path string, args ...string) []byte {
		t.Helper()
		result, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: path, Args: args, Stdin: bytes.NewReader(video.Data)})
		if err != nil {
			t.Fatalf("%s: %v: %s", path, err, result)
		}
		return result
	}
	var probe struct {
		Format struct {
			Name string `json:"format_name"`
		}
		Streams []struct {
			Codec    string `json:"codec_name"`
			FPS      string `json:"avg_frame_rate"`
			Count    string `json:"nb_read_frames"`
			Rate     string `json:"sample_rate"`
			Channels int
		}
		Frames []struct {
			Stream   int    `json:"stream_index"`
			PTS      string `json:"pts_time"`
			Duration string `json:"duration_time"`
		}
	}
	testcheck.NoError(t, json.Unmarshal(run("ffprobe", "-v", "error", "-count_frames", "-show_entries", "format=format_name:stream=codec_name,avg_frame_rate,nb_read_frames,sample_rate,channels:frame=stream_index,pts_time,duration_time", "-of", "json", "pipe:0"), &probe))
	count, codec, sound, rate := 1, "h264", "aac", "32000"
	if format == webmClip {
		codec, sound, rate = "vp9", "opus", "48000"
	}
	if pcm != nil {
		count++
	}
	if !strings.Contains(probe.Format.Name, string(format)) || len(probe.Streams) != count || probe.Streams[0].Codec != codec || probe.Streams[0].FPS != "24/1" || probe.Streams[0].Count != strconv.Itoa(video.Frames) {
		t.Fatalf("%s container or video clock: %+v %+v", format, probe.Format, probe.Streams)
	}
	if pcm != nil && (probe.Streams[1].Codec != sound || probe.Streams[1].Rate != rate || probe.Streams[1].Channels != 2) {
		t.Fatalf("%s audio: %+v", format, probe.Streams)
	}
	var ends [2]float64
	// WebM PTS and duration each resolve to milliseconds.
	stampError := (2 * time.Millisecond).Seconds()
	// A legacy fragmented silent MP4 starts at the H.264 reordering delay.
	var origin float64
	for _, frame := range probe.Frames {
		at := testcheck.Must(strconv.ParseFloat(frame.PTS, 64))(t)
		if pcm == nil && format == mp4Clip && ends[0] == 0 {
			origin = at
		}
		at -= origin
		duration := testcheck.Must(strconv.ParseFloat(frame.Duration, 64))(t)
		if math.Abs(at-ends[frame.Stream]) > stampError {
			t.Fatalf("%s stream %d timestamp %f, expected %f", format, frame.Stream, at, ends[frame.Stream])
		}
		ends[frame.Stream] = at + duration
	}
	t.Logf("%s %v, decoded endpoints %v", format, probe.Streams, ends)
	// The MP4 edit list is on the PCM clock. WebM reports milliseconds.
	audioError := stampError
	if format == mp4Clip {
		audioError = 1.0 / audioRate
	}
	if math.Abs(ends[0]-float64(video.Frames)/float64(video.FPS)) > stampError || pcm != nil && math.Abs(ends[0]-ends[1]) > audioError {
		t.Fatalf("%s A/V end times %v", format, ends)
	}
	if pcm == nil {
		return
	}
	decoded := testcheck.Must(media.DecodeFloat32LE(run(testcheck.Must(media.FFmpeg())(t), "-v", "error", "-i", "pipe:0", "-map", "0:a:0", "-ar", "32000", "-f", "f32le", "pipe:1")))(t)
	if len(decoded) < len(pcm) {
		t.Fatalf("short %s waveform: %d", format, len(decoded))
	}
	// The lossy stereo round trip must beat a downmix to mono.
	var residual, mono float64
	for i, v := range pcm {
		x, y := float64(v), float64(decoded[i])
		side := (x - float64(pcm[i^1])) / 2
		residual += (x - y) * (x - y)
		mono += side * side
	}
	if !(residual < mono) {
		t.Fatalf("%s stereo residual %f, mono residual %f", format, residual, mono)
	}
}

// Compare decoded pictures against their source at Fantasi width. Repeated
// draws with the same pixels must still publish the same WebM bytes.
func TestH3WebMTileWorkers(t *testing.T) {
	const width, height, frames = 864, 96, fl2vaKeep + fl2vaOverlap
	input := movingClip(frames, height, width)
	feed := func(sink VideoFrameSink) error {
		signed := make([]float32, len(input[0]))
		for i, frame := range input {
			for j, v := range frame {
				signed[j] = 2*v - 1
			}
			if err := sink(i, signed, height, width); err != nil {
				return err
			}
		}
		return nil
	}
	ctx := t.Context()
	ffmpeg := testcheck.Must(media.ResolveFFmpeg("", "libvpx-vp9"))(t)
	baseline := testcheck.Must(NewMP4Encoder(ctx, ffmpeg, 24, SignedUnitPixels))(t)
	baseline.webm = true
	baseline.codec = []string{"-c:v", "libvpx-vp9", "-threads", "2", "-fflags", "+bitexact"}
	old := testcheck.Must(writeClip(ctx, baseline, feed))(t)
	tracks := fl2vaTracks{clip: FL2VAClip{Format: webmClip}}
	got := testcheck.Must(tracks.muxClip(ctx, 24, feed))(t)
	again := testcheck.Must(tracks.muxClip(ctx, 24, feed))(t)
	if !bytes.Equal(got.Data, again.Data) || got.ChangedPixels == 0 || got.ChangedPixels != old.ChangedPixels || got.Frames != frames {
		t.Fatal("inconsistent VP9 replay")
	}
	before, after := readBackRatio(t, old, ffmpeg, input), readBackRatio(t, got, ffmpeg, input)
	if !(after > before) {
		t.Fatalf("VP9 quality %.3f dB, previous %.3f dB", after, before)
	}
}
