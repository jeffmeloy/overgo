//go:build modeltest

package main

import (
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// Check both the clean latent hold and the first actually displayed
// transition. Decoder history can differ even on identical latents.
// Compare a cut to the two neighbouring 17-frame motion cycles.
// The paired captures replay only the refinement, on identical upscales.
// With consecutive seeds and equal widths the previous draw owns each
// overlap noise row. Recreate its suffix from that seed on restart. The
// new body keeps its original noise. Every solver step overwrites the
// held rows before prediction, so only the initial pin can affect output.
func TestH3Pass2ChainRefinementLock(t *testing.T) {
	var ids string
	lock := filepath.Join(chainDir(t), "lock")
	pin := func(path string) {
		ids += testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex()
	}
	pin(filepath.Join(lock, "sample.go"))
	pin(filepath.Join(lock, "capture.go"))
	for _, n := range []int{chainFrames, longFrames} {
		dir := chainDir(t)
		latent, ticks := 17, 93
		if n == longFrames {
			dir = filepath.Join(dir, "span")
			latent, ticks = 32, 178
		}
		for pass, file := range []string{"first.mp4", "clip.mp4"} {
			layer := []string{"pass-one", "refine"}[pass]
			pictures := map[string][]chainFrame{}
			tails := map[string][]float32{}
			for _, name := range chainHops {
				path := filepath.Join(dir, name, file)
				clip := filepath.Join(dir, name, layer, "clip.safetensors")
				pin(path)
				pin(clip)
				curr := chainPicture(t, path, n)
				shape, _, err := spliceInput(t.Context(), path, false)
				testcheck.NoError(t, err)
				v, audio := readShotClip(t, clip, uint64(latent), uint64(shape.Height/16), uint64(shape.Width/16), uint64(ticks))
				cells := len(v) / (24 * latent)
				var tail []float32
				prev := chainParent(name)
				for c := range 24 {
					channel := v[c*latent*cells : (c+1)*latent*cells]
					if name != "a1" && !slices.Equal(channel[:7*cells], tails[prev][c*7*cells:(c+1)*7*cells]) {
						t.Fatal("changed overlap", name, layer)
					}
					tail = append(tail, channel[len(channel)-7*cells:]...)
				}
				tails[name] = tail
				pictures[name] = curr[n-17:]
				if name == "a1" {
					continue
				}
				before, after := pictures[prev], curr[chainHeld:chainHeld+17]
				var peak, step, sum float64
				for _, cycle := range [][]chainFrame{before, after} {
					for i := 1; i < len(cycle); i++ {
						d, _ := chainDifference(cycle[i-1], cycle[i])
						peak = max(peak, d)
						step = max(step, math.Abs(cycle[i-1].mean-cycle[i].mean))
						sum += d
					}
				}
				d, _ := chainDifference(before[16], after[0])
				jump := math.Abs(before[16].mean - after[0].mean)
				t.Logf("%d %s %s L1 %.3f peak %.3f ratio %.2f jump %.3f peak %.3f", n, layer, name, d, peak, d/(sum/32), jump, step)
				if pass == 1 && ((n == chainFrames && name[1] == '3') || (n == longFrames && name[1] == '4')) {
					base := filepath.Join(lock, fmt.Sprintf("%d-%s", n, name))
					pin(base + ".mp4")
					pin(base + ".safetensors")
					alt, sound := readShotClip(t, base+".safetensors", uint64(latent), uint64(shape.Height/16), uint64(shape.Width/16), uint64(ticks))
					for c := range 24 {
						at := c * latent * cells
						if !slices.Equal(v[at:at+7*cells], alt[at:at+7*cells]) {
							t.Fatal("reopened video", base)
						}
					}
					held := ticks - int(math.Round(float64(n-chainHeld)*5/3))
					for c := range 64 {
						at := c * ticks
						if !slices.Equal(audio[at:at+held], sound[at:at+held]) {
							t.Fatal("reopened sound", base)
						}
					}
					trial := chainPicture(t, base+".mp4", n)
					stock, shared := measureSpan(curr, before[16]), measureSpan(trial, before[16])
					sharedStep := math.Abs(trial[chainHeld].mean - before[16].mean)
					if !(shared.seam < stock.seam) {
						t.Fatal("lost small cut improvement", base)
					}
					if n == chainFrames && name == "b3" && !(d > peak && shared.seam > peak && sharedStep > jump && shared.detail < stock.detail) {
						t.Fatal("reassess short sunset seam")
					}
					if n == longFrames && name == "a4" && !(sharedStep > jump && shared.variation > stock.variation) {
						t.Fatal("reassess long steady seam")
					}
					t.Logf("%d %s stock %+v shared %+v step %.4f", n, name, stock, shared, sharedStep)
				}
			}
		}
	}
	if digest := artifact.SHA256Hex([]byte(ids)); digest != "b82f06c9c9ad8344be5e2ce433d599eeb5c42f81594eb8ea89c08d65311e89e2" {
		t.Fatal(digest)
	}
}
