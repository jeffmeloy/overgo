//go:build modeltest

package main

import (
	"math"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// The final steady-light cut has the lowest retained/previous detail
// ratio among the seven distinct refined joins. Replay from its saved
// upscale and conditions. Only the end of the dense query range changes.
// 813 text + 756 picture + 186 audio rows place the 64-row key
// boundary at block 28. Fourteen video latents move the query end
// to block 193, including 13 rows of the following block of patches.
// Compare the final frames against the opening view as a snapback proxy.
func TestH3SparseJoinDenseWindow(t *testing.T) {
	dir := chainDir(t)
	var ids string
	pin := func(name string) string {
		path := filepath.Join(dir, name)
		ids += testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex()
		return path
	}
	pin("dense/control.go")
	pin("dense/window.diff")
	prev := chainPicture(t, pin("a4/clip.mp4"), chainFrames)
	ref := chainPicture(t, pin("a1/clip.mp4"), chainFrames)[0]
	var sound string
	var base chainReading
	var head, tail, reference float64
	for _, arm := range []string{"stock", "window"} {
		file := pin("dense/a5-" + arm + ".mp4")
		audio := artifact.SHA256Hex(chainDecode(t, file, "-map", "0:a", "-c:a", "copy", "-f", "adts"))
		if arm == "stock" {
			pinShotFixtures(t, map[string]string{file: "c0a832a17632c7b95ba14d2b8a0ffba0c180cb2e3e7e2f247216d827c8ca55a1"})
			sound = audio
		} else if sound != audio {
			t.Fatal("changed sound")
		}
		frames := chainPicture(t, file, chainFrames)
		r := readChainJoin(t, arm, prev, frames)
		var early, late, nearest float64
		nearest = math.Inf(1)
		for j, frame := range frames[chainHeld:] {
			if j < 24 {
				early += frame.detail / 24
				continue
			}
			late += frame.detail / (chainNew - 24)
			d, _ := chainDifference(ref, frame)
			nearest = min(nearest, d)
		}
		t.Logf("%s detail in first 24 %.4f later %.4f nearest late L1 to reference %.4f", arm, early, late, nearest)
		if arm == "stock" {
			base, head, tail, reference = r, early, late, nearest
			continue
		}
		if !(early > head && late < tail && r.cut > base.cut && math.Abs(r.step) > math.Abs(base.step) && nearest > reference) {
			t.Fatal("reassess the extra query blocks on this join")
		}
	}
	if digest := artifact.SHA256Hex([]byte(ids)); digest != "14a4e902dc05b49849d0dedfdef2f8e69375bae79276f5b7f0930c55757c437e" {
		t.Fatal(digest)
	}
}
