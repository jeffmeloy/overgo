//go:build modeltest

package latentvideo

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// ComfyUI 892d255e7's VAEDecode and VAEDecodeAudio of ref2va-sample's pass-one clip, and its VAEDecodeAudio of a loud
// chord's latent, which it scales down (golden.py beside the fixtures). ComfyUI's own decode moves by 8.7e-4 on the
// frames and 1.0e-3 and 1.9e-4 on the waveforms between its node defaults (an F16 video VAE, TF32 convolutions) and
// exact arithmetic. Measured when this was written: the waveforms at 1.0e-3 and 5.8e-4 of ComfyUI's, the frames at
// 6.7e-3 about mid grey, which is 55 dB. The frames agree to 3.5e-4 of a level wherever one tile decodes them; the
// rest is the fileset decoder's smootherstep feather over tile overlaps where ComfyUI ramps linearly. A clip one frame
// late lands at 0.13, a loud waveform left unscaled at 1.05.
func TestRef2VADecodeAgainstComfy(t *testing.T) {
	const frameReach, audioReach = 2e-2, 4e-3
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video")
	clip, loud, golden := filepath.Join(dir, "ref2va-sample", "golden.safetensors"), filepath.Join(dir, "ref2va-decode", "loud.safetensors"), filepath.Join(dir, "ref2va-decode", "decoded.safetensors")
	for path, digest := range map[string]string{
		clip:   "80b04af2c9d59d48b24ce99f20e8f58682b698bb885b2f5f2d2d7fb30d85a516",
		loud:   "aacb1d1cb76d874b440b8e1479cd99311fd299b3c412ebc37de0b648012da0de",
		golden: "a5099202aba82cc929dec75a3842d2dce2ac716286fc7e4ca2811a8de592bfb5",
	} {
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != digest {
			t.Fatalf("unexpected fixture %s", path)
		}
	}
	want := testcheck.Must(safetensors.OpenFile(golden))(t)
	defer func() { testcheck.NoError(t, want.Close()) }()
	root := roots.References("bookstudio")
	o, tracks, err := openRef2VADecode(t.Context(), root, clip, "")
	testcheck.NoError(t, err)
	v := tracks.clip.Video
	frames := want.Tensors["frames"]
	if !slices.Equal(frames.Shape, []uint64{uint64(v.Frames), uint64(v.Height), uint64(v.Width), 3}) {
		t.Fatalf("ComfyUI decoded %v, native %dx%dx%d", frames.Shape, v.Frames, v.Height, v.Width)
	}
	comfy := testcheck.Must(safetensors.ReadF32(frames))(t)
	var gap, size float64
	plane := v.Height * v.Width
	testcheck.NoError(t, o.decodeVideo(t.Context(), tracks.clip, 0, func(index int, frame []float32, h, w int) error {
		for i := range plane {
			for c := range 3 {
				// ComfyUI's frames are unit pixels with the channel last, native's signed with the channel first.
				y := float64(comfy[(index*plane+i)*3+c]) - 0.5
				d := float64(frame[c*plane+i])/2 - y
				gap, size = gap+d*d, size+y*y
			}
		}
		return nil
	}))
	t.Logf("frames: %.2e of ComfyUI's decode about mid grey", math.Sqrt(gap/size))
	if !(gap <= frameReach*frameReach*size) {
		t.Fatal("frames diverged from ComfyUI's decode")
	}
	// ComfyUI decodes every tick; native cuts the waveform to the video's length.
	heard := func(name string, tracks fl2vaTracks) {
		wave := testcheck.Must(tracks.audio(t.Context()))(t)
		comfy := testcheck.Must(safetensors.ReadF32(want.Tensors[name]))(t)
		n, total := len(wave.Samples)/audioStreams, len(comfy)/audioStreams
		if wave.Format.SampleRate != audioRate || n != v.Frames*audioRate/24 || total < n {
			t.Fatalf("%s: %d samples at %d Hz, ComfyUI's %d", name, n, wave.Format.SampleRate, total)
		}
		var gap, size float64
		for i := range n {
			for c := range audioStreams {
				y := float64(comfy[c*total+i])
				d := float64(wave.Samples[i*audioStreams+c]) - y
				gap, size = gap+d*d, size+y*y
			}
		}
		t.Logf("%s: %.2e of ComfyUI's decode at rms %.4f", name, math.Sqrt(gap/size), math.Sqrt(size/float64(n*audioStreams)))
		if !(gap <= audioReach*audioReach*size) {
			t.Fatalf("%s diverged from ComfyUI's decode", name)
		}
	}
	heard("audio", tracks)
	// BookStudio pairs a refined clip's video with its first pass's audio; here the other clip is the loud chord.
	_, paired, err := openRef2VADecode(t.Context(), root, clip, loud)
	testcheck.NoError(t, err)
	heard("loud", paired)
}
