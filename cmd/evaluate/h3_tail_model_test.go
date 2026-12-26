//go:build modeltest

package main

import (
	"math"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// Compare the two last full cycles of non-final shots. A constant
// brightness offset or a change of contrast should not count as motion.
// Normalise each luma plane separately before measuring frame changes.
func TestH3SeventeenFrameTailDrop(t *testing.T) {
	var ids string
	measure := func(n int, name string, frames []chainFrame) (float64, float64, float64) {
		var motion, detail, raw, late []float64
		for off := chainHeld; off < len(frames); off += 17 {
			var change, edges, diff, end float64
			for j, f := range frames[off : off+17] {
				edges += f.detail
				if j > 0 {
					d, c := chainDifference(frames[off+j-1], f)
					diff += d
					m := math.Sqrt(2 * (1 - c))
					change += m
					if j > 12 {
						end += m
					}
				}
			}
			motion = append(motion, change/16)
			detail = append(detail, edges/17)
			raw = append(raw, diff/16)
			late = append(late, end/4)
		}
		at := len(motion) - 1
		t.Logf("%d %s motion %.4f ratio %.3f last four %.4f ratio %.3f edges %.3f ratio %.3f raw %.3f ratio %.3f", n, name, motion, motion[at]/motion[at-1], late, late[at]/late[at-1], detail, detail[at]/detail[at-1], raw, raw[at]/raw[at-1])
		return motion[at] / motion[at-1], detail[at], late[at] / late[at-1]
	}
	for _, n := range []int{chainFrames, longFrames} {
		dir := chainDir(t)
		if n == longFrames {
			dir = filepath.Join(dir, "span")
		}
		slower := 0
		for _, name := range []string{"a1", "a2", "a3", "a4", "b3", "b4"} {
			path := filepath.Join(dir, name, "clip.mp4")
			ids += testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex()
			frames := chainPicture(t, path, n)
			ratio, detail, end := measure(n, name, frames)
			if ratio < 1 {
				slower++
			}
			if n == chainFrames && (name == "a4" || name == "b4") {
				read := func(folder string) chainShot {
					var s chainShot
					receipt := filepath.Join(folder, "shot.json")
					ids += testcheck.Must(artifact.IdentifyFile(artifact.KindFile, receipt))(t).DigestHex()
					testcheck.NoError(t, jsonfile.Decode(receipt, &s))
					pinShotFixtures(t, map[string]string{filepath.Join(folder, "clip.mp4"): s.Files["clip.mp4"].DigestHex()})
					var elapsed float64
					for _, stage := range s.Stages {
						elapsed += stage.Wall.Seconds()
					}
					t.Logf("%s %.2fs", folder, elapsed)
					return s
				}
				original := read(filepath.Join(dir, name))
				folder := filepath.Join(dir, "drop", name)
				longer := read(folder)
				if original.Seed != longer.Seed || original.Prompt != longer.Prompt || longer.Frames != n+17 || original.Inputs["tail.h3latent"] != longer.Inputs["tail.h3latent"] || original.Inputs["drift.json"] != longer.Inputs["drift.json"] {
					t.Fatal("mismatched extension", name)
				}
				extended := chainPicture(t, filepath.Join(folder, "clip.mp4"), n+17)
				alt, edges, last := measure(n+17, name, extended[:n])
				t.Logf("%s ratios %.3f to %.3f detail %.3f to %.3f last four %.3f to %.3f", name, ratio, alt, detail, edges, end, last)
				if !(alt > ratio && last > end && edges < detail) {
					t.Fatal("reassess motion versus detail", name)
				}
			}
		}
		if n == chainFrames && slower != 3 || n == longFrames && slower != 0 {
			t.Fatalf("%d frames: %d slower endings", n, slower)
		}
	}
	if got := artifact.SHA256Hex([]byte(ids)); got != "4f74e45411dbfa9a935d728c99f12ccfcf5e89ed49d28db3a590fd2cc4d1e2b9" {
		t.Fatal(got)
	}
}
