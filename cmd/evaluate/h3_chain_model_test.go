//go:build modeltest

package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

const (
	chainFrames = 56
	chainHeld   = 22
	chainNew    = chainFrames - chainHeld
)

type chainFrame struct {
	y            []byte
	mean, detail float64
	backdrop     [3]float64
}

// Keep the native luma plane. Measure colour only in the upper outer
// eighths of the locked shot, clear of the rotating pot and table.
func chainPicture(t *testing.T, path string, frames int) []chainFrame {
	t.Helper()
	shape, n, err := spliceInput(t.Context(), path, false)
	testcheck.NoError(t, err)
	if n != frames {
		t.Fatalf("%s has %d frames, want %d", path, n, frames)
	}
	raw := chainDecode(t, path, "-map", "0:v:0", "-pix_fmt", "yuv420p", "-f", "rawvideo")
	return chainPlanes(t, path, raw, shape.Width, shape.Height, frames)
}

func chainPlanes(t *testing.T, path string, raw []byte, w, h, frames int) []chainFrame {
	t.Helper()
	size := w * h
	if len(raw) != frames*size*3/2 {
		t.Fatalf("%s picture size %d", path, len(raw))
	}
	out := make([]chainFrame, frames)
	for i := range out {
		f := &out[i]
		f.y = raw[:size]
		var sum, detail int64
		for j, b := range f.y {
			sum += int64(b)
			if j >= w && j%w != 0 {
				x, y := int64(b)-int64(f.y[j-1]), int64(b)-int64(f.y[j-w])
				detail += x*x + y*y
			}
		}
		f.mean = float64(sum) / float64(size)
		f.detail = math.Sqrt(float64(detail) / float64(2*(w-1)*(h-1)))
		for c, p := range [][]byte{f.y, raw[size : size+size/4], raw[size+size/4 : size*3/2]} {
			stride := w
			if c > 0 {
				stride /= 2
			}
			var level int
			for y := range len(p) / stride / 8 {
				row := p[y*stride:][:stride]
				for x := range stride / 8 {
					level += int(row[x]) + int(row[stride-1-x])
				}
			}
			f.backdrop[c] = float64(level) / float64(2*(stride/8)*(len(p)/stride/8))
		}
		raw = raw[size*3/2:]
	}
	return out
}

func chainDecode(t *testing.T, path string, args ...string) []byte {
	t.Helper()
	args = append([]string{"-v", "error", "-threads", "1", "-i", path}, args...)
	return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Args: append(args, "pipe:1")}))(t)
}

func chainDifference(a, b chainFrame) (l1, corr float64) {
	var abs, xx, yy, xy int64
	for i, v := range a.y {
		x, y := int64(v), int64(b.y[i])
		abs += max(x-y, y-x)
		xx += x * x
		yy += y * y
		xy += x * y
	}
	n := float64(len(a.y))
	return float64(abs) / n, (float64(xy)/n - a.mean*b.mean) / math.Sqrt((float64(xx)/n-a.mean*a.mean)*(float64(yy)/n-b.mean*b.mean))
}

type chainReading struct {
	color                                             [3]float64
	overlap, corr, cold, cut, step, sharpness, motion float64
}

func readChainJoin(t *testing.T, name string, prev, shot []chainFrame) chainReading {
	var r chainReading
	for _, f := range shot[chainHeld:] {
		for c, v := range f.backdrop {
			r.color[c] += v / chainNew
		}
	}
	if prev != nil {
		for i, f := range shot[:chainHeld] {
			d, c := chainDifference(prev[chainNew+i], f)
			r.overlap += d / chainHeld
			r.corr += c / chainHeld
		}
		r.cold = shot[0].mean - prev[chainNew].mean
		r.cut, _ = chainDifference(prev[chainFrames-1], shot[chainHeld])
		r.step = shot[chainHeld].mean - prev[chainFrames-1].mean
		r.sharpness = shot[chainHeld].detail / prev[chainFrames-1].detail
	}
	// Compare the 16 internal transitions of each 17-frame cycle.
	// Excluding both boundaries keeps a flash from inflating motion.
	var change [2]float64
	for k := range change {
		at := chainHeld + k*17
		for j := at + 1; j < at+17; j++ {
			d, _ := chainDifference(shot[j-1], shot[j])
			change[k] += d
		}
	}
	r.motion = change[1] / change[0]
	t.Logf("%s backdrop YUV %.2f overlap L1 %.3f r %.5f cold ΔY %+.2f retained L1 %.3f ΔY %+.2f detail ratio %.3f tail change ratio %.3f", name, r.color, r.overlap, r.corr, r.cold, r.cut, r.step, r.sharpness, r.motion)
	return r
}

// Compare the centre of the shared sound, avoiding AAC padding and the
// decoder's edges. A positive offset places the matching sample later
// in the new hop. Search two 800-sample audio ticks in either direction.
func chainSound(t *testing.T, name string, prev, shot []float32) float64 {
	minimum := 1.0
	for c := range 2 {
		best, offset := -2., 0
		for lag := -1600; lag <= 1600; lag++ {
			var xx, yy, xy float64
			for i := 8000; i < 21000; i += 3 {
				x, y := float64(prev[(chainNew*32000/24+i)*2+c]), float64(shot[(i+lag)*2+c])
				xx += x * x
				yy += y * y
				xy += x * y
			}
			if r := xy / math.Sqrt(xx*yy); r > best {
				best, offset = r, lag
			}
		}
		minimum = min(minimum, best)
		t.Logf("%s channel %d overlap lag %d samples (%+.3f ms) r %.4f", name, c, offset, float64(offset)/32, best)
		// 34 frames span 56 2/3 ticks. A held 36 of 93 audio ticks
		// begins at tick 57, or sample 45600 on the old clock.
		if offset != chainNew*32000/24-57*800 {
			t.Fatalf("%s lost the measured phase on channel %d", name, c)
		}
	}
	return minimum
}

type chainShot struct {
	shotReceipt
	Files, Inputs map[string]artifact.ID
	Seed, Frames  int
	Prompt        string
}

func chainDir(t *testing.T) string {
	return filepath.Join(testcheck.Must(dataroot.Resolve())(t).RoleRoot(dataroot.RoleExperiments), "h3-video", "long-controls")
}

// a is the locked shot. b shares the first two draws, then requests
// sunset light. r repeats a3 independently with the very same a2 tail.
func TestH3LongTakeSeamAndDriftBaseline(t *testing.T) {
	dir := chainDir(t)
	var ids string
	pin := func(path string) {
		ids += testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex()
	}
	worstSound := 1.0
	shots := map[string]chainShot{}
	readings := map[string][2]chainReading{}
	for _, name := range []string{"a1", "a2", "a3", "a4", "a5", "b3", "b4", "b5", "r3"} {
		i := int(name[1] - '0')
		prev := fmt.Sprintf("%c%d", name[0], i-1)
		if i == 3 {
			prev = "a2"
		}
		folder := filepath.Join(dir, name)
		receipt := filepath.Join(folder, "shot.json")
		pin(receipt)
		pin(filepath.Join(folder, "first.mp4"))
		var s chainShot
		testcheck.NoError(t, jsonfile.Decode(receipt, &s))
		if s.Seed != 41+i || s.Frames != chainFrames || i > 1 && (s.Inputs["tail.h3latent"] != shots[prev].Files["tail.h3latent"] || s.Inputs["drift.json"] != shots["a1"].Files["drift.json"]) {
			t.Fatalf("%s changed seed, length or parent", name)
		}
		shots[name] = s
		for path, id := range s.Files {
			pinShotFixtures(t, map[string]string{filepath.Join(folder, path): id.DigestHex()})
		}
		var elapsed float64
		var peak uint64
		for _, stage := range s.Stages {
			elapsed += stage.Wall.Seconds()
			peak = max(peak, stage.PeakDeviceBytes)
		}
		t.Logf("%s %.2fs peak card %.2f GiB host %.2f GiB", name, elapsed, float64(peak)/(1<<30), float64(s.Resident)/(1<<30))
		var pair [2]chainReading
		for pass, file := range []string{"first.mp4", "clip.mp4"} {
			var last []chainFrame
			if i > 1 {
				last = chainPicture(t, filepath.Join(dir, prev, file), chainFrames)
				latent := []string{"pass-one", "refine"}[pass]
				held := func(hop string, from int) []float32 {
					v, _ := readShotClip(t, filepath.Join(dir, hop, latent, "clip.safetensors"), 17, []uint64{20, 42}[pass], []uint64{36, 72}[pass], 93)
					cells := len(v) / (24 * 17)
					var block []float32
					for c := range 24 {
						at := (c*17 + from) * cells
						block = append(block, v[at:at+7*cells]...)
					}
					return block
				}
				if !slices.Equal(held(prev, 10), held(name, 0)) {
					t.Fatalf("%s %s reopened latent overlap", name, latent)
				}
			}
			pair[pass] = readChainJoin(t, name+"/"+file, last, chainPicture(t, filepath.Join(folder, file), chainFrames))
		}
		readings[name] = pair
		if i > 1 {
			sound := func(hop string) []float32 {
				return testcheck.Must(media.DecodeFloat32LE(chainDecode(t, filepath.Join(dir, hop, "clip.mp4"), "-map", "0:a:0", "-f", "f32le")))(t)
			}
			worstSound = min(worstSound, chainSound(t, name, sound(prev), sound(name)))
		}
	}
	// The repeat bounds sampling spread independently of the change of light.
	if shots["r3"].Prompt != shots["a3"].Prompt || shots["b3"].Prompt == shots["a3"].Prompt {
		t.Fatal("unmatched controls")
	}
	if readings["r3"] != readings["a3"] {
		t.Fatal("repeat measurements differ")
	}
	// Pin extrema at the precision of the control readings below.
	// Each is a comparison limit for this scene only.
	minCorr, minDetail, minMotion := 1., 1., 1.
	var maxOverlap, maxCold, maxStep float64
	for pass, repeat := range readings["r3"] {
		original := readings["a3"][pass]
		t.Logf("pass %d repeat ΔY %.4f Δcut %.4f Δmotion %.4f", pass+1, repeat.color[0]-original.color[0], repeat.cut-original.cut, repeat.motion-original.motion)
		drift := readings["a5"][pass].color[0] - readings["a1"][pass].color[0]
		warmth := readings["b5"][pass].color[2] - readings["a5"][pass].color[2]
		t.Logf("pass %d static ΔY %.3f requested sunset ΔV %.3f", pass+1, drift, warmth)
		if !(drift < -3 && warmth > 45) {
			t.Fatal("lost stable-background drift or the positive lighting control")
		}
		for _, hop := range []string{"a2", "a3", "a4", "a5"} {
			v := readings[hop][pass]
			maxOverlap = max(maxOverlap, v.overlap)
			maxCold = max(maxCold, math.Abs(v.cold))
			maxStep = max(maxStep, math.Abs(v.step))
			minCorr = min(minCorr, v.corr)
			minDetail = min(minDetail, v.sharpness)
			minMotion = min(minMotion, v.motion)
		}
	}
	got := [...]float64{math.Round(maxOverlap * 1000), math.Round(minCorr * 100000), math.Round(maxCold * 100), math.Round(maxStep * 100), math.Round(minDetail * 1000), math.Round(minMotion * 1000), math.Round(worstSound * 10000)}
	if got != [7]float64{993, 99920, 25, 65, 959, 706, 9981} {
		t.Fatalf("changed static extrema or sound correlation %v", got)
	}
	var cutError, stepError float64
	for _, arm := range []string{"a", "b"} {
		path := filepath.Join(dir, arm+".mov")
		pin(path)
		const n = chainFrames + 4*chainNew
		cut := chainPicture(t, path, n)
		audio := chainDecode(t, path, "-map", "0:a:0", "-f", "s16le")
		if len(audio) != n*2000*2*2 {
			t.Fatalf("%s changed final mix length", arm)
		}
		for i := range 4 {
			at := chainFrames + i*chainNew
			d, c := chainDifference(cut[at-1], cut[at])
			// BookStudio fades generated sound on each side of an ordinary cut.
			// A phase offset inside the discarded overlap need not be audible.
			for c := range 2 {
				sample := func(j int) int { return int(int16(binary.LittleEndian.Uint16(audio[(j*2+c)*2:]))) }
				if sample(at*2000) != sample(at*2000-1) {
					t.Fatalf("%s frame %d ch %d PCM discontinuity", arm, at, c)
				}
			}
			// Re-encoding in the chapter moved each retained seam by less
			// than 0.03 code values in both the mean and the pixel L1.
			hop := fmt.Sprintf("%s%d", arm, i+2)
			if i == 0 {
				hop = "a2"
			}
			cutError = max(cutError, math.Abs(d-readings[hop][1].cut))
			stepError = max(stepError, math.Abs(cut[at].mean-cut[at-1].mean-readings[hop][1].step))
			t.Logf("%s frame %d final L1 %.3f r %.5f ΔY %+.2f", arm, at, d, c, cut[at].mean-cut[at-1].mean)
		}
	}
	t.Logf("assembly spread L1 %.6f ΔY %.6f", cutError, stepError)
	if math.Round(cutError*1000) != 26 || math.Round(stepError*1000) != 29 {
		t.Fatal("changed chapter splice spread")
	}
	if digest := artifact.SHA256Hex([]byte(ids)); digest != "96b9022f203a8439280d3c26c839421a520ffa2cb1e13c006ea7558913cf377e" {
		t.Fatalf("unexpected shot receipts, first decodes or final cuts %s", digest)
	}
}
