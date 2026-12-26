//go:build modeltest

package main

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// A seven-latent window advances by five, emitting 17 frames. Only its
// first five decoded pictures blend with the previous window. Prepending
// five latents can change those five opening pictures, but the 22-frame
// hold removes them. Check the actual inputs to every retained window,
// then check the encoded outputs for a benefit that survived the trim.
func TestH3CausalVAEDecodeLeadIn(t *testing.T) {
	dir := chainDir(t)
	var ids string
	pin := func(name string) string {
		path := filepath.Join(dir, name)
		ids += testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex()
		return path
	}
	pin("color/control.go")
	for _, hop := range []string{"a", "b"} {
		latent := func(i string) []float32 {
			v, _ := readShotClip(t, pin(hop+i+"/refine/clip.safetensors"), 17, 42, 72, 93)
			return v
		}
		prev, cur := latent("4"), latent("5")
		const cells = 42 * 72
		for c := range 24 {
			p := prev[c*17*cells:][:17*cells]
			v := cur[c*17*cells:][:17*cells]
			// Keep the final 39 frames of the previous clip. Take the shared
			// seven latents from that clip, then only the new ten from this one.
			warm := slices.Concat(p[5*cells:], v[7*cells:])
			for _, start := range []int{0, 5, 10} {
				if !slices.Equal(warm[(start+5)*cells:][:7*cells], v[start*cells:][:7*cells]) {
					t.Fatalf("%s window %d changed", hop, start)
				}
			}
		}
		last := chainPicture(t, pin(hop+"4/clip.mp4"), chainFrames)
		decode := func(arm string) chainReading {
			name := "color/" + hop + "5-" + arm + ".mp4"
			return readChainJoin(t, name, last, chainPicture(t, pin(name), chainFrames))
		}
		cold, warm := decode("cold"), decode("history")
		if !(math.Abs(warm.cold) < math.Abs(cold.cold) && warm.cut >= cold.cut) {
			t.Fatal("reassess cold-start brightness against the retained join")
		}
	}
	if digest := artifact.SHA256Hex([]byte(ids)); digest != "24324061a3dcacd020563ee09f611d940094f9595522ac6af524ac4c99531af0" {
		t.Fatal(digest)
	}
}
