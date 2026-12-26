package latentvideo

import (
	"context"
	"errors"
	"image"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

func TestRef2VALocationReference(t *testing.T) {
	recordedRuntimes(t, media.ClipRuntimes{})
	ctx := t.Context()
	ffmpeg := testcheck.Must(media.ResolveFFmpeg("", "libx264", "aac"))(t)
	for _, tc := range []struct {
		video, audio, start string
		indices             []int
	}{
		// The video clock chooses the start even when the audio runs longer.
		{"9.25", "10", "1.250000", []int{0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22, 24, 25, 27, 28, 30, 31}},
		// torch.round selects frame 4 at the midpoint of a ten-frame cut.
		{"2.5", "2.5", "0", []int{0, 2, 4, 7, 9}},
		{"1", "1", "0", []int{0}},
	} {
		dir := t.TempDir()
		run := func(args ...string) {
			t.Helper()
			_, err := processcontrol.Output(ctx, processcontrol.Command{Path: ffmpeg, Dir: dir, Args: append([]string{"-v", "error"}, args...)})
			testcheck.NoError(t, err)
		}
		read := func(name string) []byte { return testcheck.Must(os.ReadFile(filepath.Join(dir, name)))(t) }
		run("-f", "lavfi", "-i", "testsrc2=s=128x72:r=24:d="+tc.video,
			"-f", "lavfi", "-i", "aevalsrc=sin(220*t)|sin(330*t):s=48000:d="+tc.audio,
			"-c:v", "libx264", "-c:a", "aac", "take.mp4")
		raw := read("take.mp4")
		got := testcheck.Must(decodeLocationReference(ctx, raw))(t)
		if len(got.Frames) != len(tc.indices) || got.Sound == nil {
			t.Fatalf("%ss: got %d frames, audio %t", tc.video, len(got.Frames), got.Sound != nil)
		}

		// Compare both tracks to the separate v14 compositor cuts.
		run("-ss", tc.start, "-i", "take.mp4", "-t", "8", "-vf", "fps=4,scale=640:360",
			"-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p", "-an", "cut.mp4")
		run("-ss", tc.start, "-i", "take.mp4", "-vn", "-t", "8", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", "cut.wav")
		frames := testcheck.Must(locationFrames(ctx, dir, ffmpeg))(t)
		for i, index := range tc.indices {
			want := testcheck.Must(media.ResizeLikeComfyUI(frames.rgb(index), 640, 352))(t)
			if got.Frames[i].Bounds().Size() != image.Pt(640, 352) || media.PixelDigest(got.Frames[i]) != media.PixelDigest(want) {
				t.Fatalf("%ss: frame %d differs from resized cut frame %d", tc.video, i, index)
			}
		}
		sound := testcheck.Must(DecodeRef2VASound(ctx, read("cut.wav")))(t)
		if got.Sound.Format != sound.Format || !slices.Equal(got.Sound.Samples, sound.Samples) {
			t.Fatalf("%ss: stereo PCM differs from the paired cut", tc.video)
		}
		if tc.video == "1" {
			for _, invalid := range [][]byte{read("cut.mp4"), raw[:len(raw)/2], nil} {
				if _, err := decodeLocationReference(ctx, invalid); err == nil {
					t.Fatal("accepted a silent, truncated or empty take")
				}
			}
			canceled, cancel := context.WithCancel(ctx)
			cancel()
			if _, err := decodeLocationReference(canceled, raw); !errors.Is(err, context.Canceled) {
				t.Fatalf("canceled cut: %v", err)
			}
		}
	}
}
