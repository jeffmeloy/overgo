//go:build modeltest

package latentvideo

import (
	"crypto/sha256"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func TestFL2VAVideoDecoder(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	o := FL2VAOutput{profile: FL2VA(false, false, false),
		videoPath: FL2VAVideoPath(roots.References("minimax-h3", "74f340a66930dc5c")),
		videoID:   testcheck.Must(artifact.ParseID("file:sha256:7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"))(t)}
	// MiniMaxH3VideoVAERunner at 532d2c15, CPU, converted to signed TCHW.
	clip := FL2VAClip{Video: SourceVideo{Channels: 3, Width: 64, Height: 64, Frames: 5}, VideoLatent: make([]float32, 24*2*4*4), Format: webmClip}
	for i := range clip.VideoLatent {
		clip.VideoLatent[i] = float32(2*((405*i+17)%1024)-1023) / 1024
	}
	testcheck.NoError(t, clip.Validate())
	data := testcheck.Must(os.ReadFile(filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "vae-golden", "reference", "expected.f32")))(t)
	if fmt.Sprintf("%x", sha256.Sum256(data)) != "b653fe0c30af503999274d70b7095fb2061cbab3b00f449e6ac2a1ba85b61401" {
		t.Fatal("unexpected CPU reference")
	}
	want := testcheck.Must(media.DecodeFloat32LE(data))(t)
	low, high := media.SignedUnitBounds32()
	level := float64(high-low) / math.MaxUint8
	video := testcheck.Must(muxClip(t.Context(), clip.Format, o.profile.FPS, media.DecodedAudio{}, func(sink VideoFrameSink) error {
		return o.decodeVideo(t.Context(), clip, 0, func(i int, frame []float32, height, width int) error {
			var sum float64
			for j, v := range frame {
				delta := float64(v - want[i*len(frame)+j])
				sum += delta * delta
			}
			rms := math.Sqrt(sum / float64(len(frame)))
			t.Logf("frame %d RMS %.6g", i, rms)
			if !(rms <= level) {
				return fmt.Errorf("frame %d RMS %g exceeds one 8-bit level", i, rms)
			}
			return sink(i, frame, height, width)
		})
	}))(t)
	if video.Frames != 5 || video.Height != 64 || video.Width != 64 {
		t.Fatal("wrong decoded geometry")
	}
	checkMux(t, video, webmClip, nil)
}
