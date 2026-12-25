//go:build modeltest

package latentvideo

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestDecodeClipSource pins the decode convention round-trip: solid
// per-channel frames encoded to MP4 come back as planar [channel]
// [frame][height][width] signed values in [-1, 1] within codec tolerance, and that one
// stream gives the same values whatever place its tag gives its colour samples
// (media.ResizeSiting).
func TestDecodeClipSource(t *testing.T) {
	ffmpeg, err := media.ResolveFFmpeg("")
	if err != nil {
		t.Fatal("FFmpeg is unavailable on this host")
	}
	ctx := t.Context()
	const frames, height, width = 5, 32, 48
	encoder := testcheck.Must(NewMP4Encoder(ctx, ffmpeg, 8, UnitPixels))(t)
	levels := [3]float32{0.8, 0.4, 0.2}
	frame := make([]float32, 3*height*width)
	for channel := range 3 {
		for pixel := range height * width {
			frame[channel*height*width+pixel] = levels[channel]
		}
	}
	for index := range frames {
		testcheck.NoError(t, encoder.Add(index, frame, height, width))
	}
	encoded := testcheck.Must(encoder.Finish())(t)
	path := filepath.Join(t.TempDir(), "solid.mp4")
	testcheck.NoError(t, os.WriteFile(path, encoded.Data, 0o600))
	decoded := testcheck.Must(DecodeClipSource(ctx, ffmpeg, path, SourceVideoShape{Channels: 3, Frames: frames, Height: height, Width: width}))(t)
	spatial := height * width
	for channel := range 3 {
		var sum float64
		for f := range frames {
			for pixel := range spatial {
				sum += float64(decoded[(channel*frames+f)*spatial+pixel])
			}
		}
		// A signed value's place in [0, 1], where the levels are written.
		mean := (sum/float64(frames*spatial) + 1) / 2
		if math.Abs(mean-float64(levels[channel])) > 0.05 {
			t.Fatalf("channel %d mean %.4f, want %.2f within codec tolerance", channel, mean, levels[channel])
		}
	}
	var sources [][]float32
	stream := []string{"-f", "lavfi", "-i", "testsrc2=size=160x96:rate=8:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p"}
	for _, tag := range []string{"0", "1"} {
		tagged := filepath.Join(t.TempDir(), "tagged.mp4")
		receipt, err := processcontrol.Run(ctx, processcontrol.Command{Path: ffmpeg,
			Args: append(append([]string{"-hide_banner", "-loglevel", "error"}, stream...), "-bsf:v", "h264_metadata=chroma_sample_loc_type="+tag, tagged)})
		if err != nil || receipt.ExitCode != 0 {
			t.Fatalf("tag a clip = (%+v, %v)", receipt, err)
		}
		sources = append(sources, testcheck.Must(DecodeClipSource(ctx, ffmpeg, tagged, SourceVideoShape{Channels: 3, Frames: frames, Height: height, Width: width}))(t))
		stream = []string{"-i", tagged, "-c", "copy"}
	}
	if !slices.Equal(sources[0], sources[1]) {
		t.Error("one stream's values differ with the tag of its colour samples")
	}
}
