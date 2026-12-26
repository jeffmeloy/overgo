//go:build modeltest

package latentvideo

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/capabilityruntime"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/heldfile"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// The original fictional Ines portrait and the same line spoken thirty
// frames later, as in cmd/evaluate TestH3DrivenSpeech. Hold all other
// inputs fixed. Observe completed transformer calls inside the callback,
// so a full draw followed by an incremental decode cannot pass.
func TestCausalAvatarWindows(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := roots.References("bookstudio")
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines")
	read := func(name, digest string) []byte {
		data := testcheck.Must(os.ReadFile(filepath.Join(dir, name)))(t)
		if fmt.Sprintf("%x", sha256.Sum256(data)) != digest {
			t.Fatalf("changed %s", name)
		}
		return data
	}
	portrait := testcheck.Must(png.Decode(bytes.NewReader(read("ines.png", "a74bff24309f00c882a955ed30f34f4ea2b985988fc4dbf4dfb9cb9224ae6b4c"))))(t)
	const w, h = 320, 384
	r := RealitaRequest{Portrait: portrait, Width: w, Height: h, Seed: 42,
		Prompt: "A steady frontal close-up of the woman in <Picture 1>. Static camera.",
		Motion: "She speaks clearly to camera, pausing silently with her lips closed. Her head remains still.",
	}
	ref := testcheck.Must(media.ResizeLikeComfyUI(portrait, w, h))(t)
	release := testcheck.Must(heldfile.Session.Own(root))(t)
	defer func() { testcheck.NoError(t, release()) }()
	renderer := RealitaRenderer()
	var motion [2][2]float64
	for take, name := range []string{"early.wav", "late.wav"} {
		raw := read(name, []string{"d25a0fa29dfbc7c17a7780b4f2b360d27b7b333e9b4b9008f7dbd46162cc7e85", "3f761f5546c5a1b1782374ecda1f6e27b3c7e78eab8fb4d7ed0ce53280e0481c"}[take])
		line, _, err := media.DecodeAudio(t.Context(), raw, 4*uint64(len(raw)))
		testcheck.NoError(t, err)
		if line.Format.SampleRate != 44100 || line.Format.Channels != 1 {
			t.Fatal("expected mono 44.1 kHz speech")
		}
		r.DrivingAudio = line
		deviceBefore := driver.ProcessCurrentBytes()
		ctx, stages := processmeasure.WithDeviceStages(t.Context(), driver.StagePeakBytes, driver.ResetStagePeakBytes)
		start := time.Now()
		frames, samples := 0, 0
		var mouth, face [2]int
		previous := make([]byte, 3*w*h)
		current := make([]byte, len(previous))
		seen := map[[32]byte]bool{}
		err = renderer.Stream(ctx, root, media.AvatarRequest(r), func(f RealitaFrame) error {
			end := min((frames+1)*44100/24, len(line.Samples))
			if f.Index != frames || f.SampleStart != samples || f.SampleEnd != end || samples >= end || len(f.RGB) != len(current) {
				return fmt.Errorf("frame %d at [%d,%d), %d RGB values, want %d at [%d,%d)", f.Index, f.SampleStart, f.SampleEnd, len(f.RGB), frames, samples, end)
			}
			if frames%17 == 0 {
				// streaming.py chunks [0,5), [5,10), [10,15),
				// [15,17). The last two latents complete window three.
				count := 0
				for _, part := range testcheck.Must(stages.Parts())(t) {
					if take > 0 && part.Name == "Realita conditioning" {
						return fmt.Errorf("re-encoded an unchanged portrait and prompts")
					}
					if part.Name == "Realita sample" {
						count = part.Times
					}
				}
				if count != min(2+frames/17, 4) {
					return fmt.Errorf("frame %d delivered after %d of four sample chunks", frames, count)
				}
				t.Logf("%s frame %d after %d chunks in %s, %d device bytes", name, frames, count, time.Since(start), driver.ProcessCurrentBytes())
			}
			for i, x := range f.RGB {
				if !(x >= -1 && x <= 1) {
					return fmt.Errorf("invalid RGB at frame %d", frames)
				}
				current[i] = media.SignedUnitF32ToU8(x)
			}
			hash := sha256.Sum256(current)
			if seen[hash] {
				return fmt.Errorf("repeated display frame %d", frames)
			}
			seen[hash] = true
			// A framing and appearance control for this fixed shot.
			// Compare the head region with the portrait and with the
			// corresponding part of the upside-down portrait.
			var matched, inverted int
			for y := h / 8; y < h/2; y++ {
				for x := w / 4; x < 3*w/4; x++ {
					_, g, _, _ := ref.At(x, y).RGBA()
					_, flipped, _, _ := ref.At(x, h-1-y).RGBA()
					v := int(current[w*h+y*w+x])
					a, b := v-int(g>>8), v-int(flipped>>8)
					matched += a * a
					inverted += b * b
				}
			}
			if matched >= inverted {
				return fmt.Errorf("frame %d lost portrait layout, squared errors %d vs %d", frames, matched, inverted)
			}
			for j, first := range []int{0, 30} {
				if frames > first && frames <= first+24 {
					eyes, lips := inesMotion(previous[w*h:], current[w*h:])
					face[j] += eyes
					mouth[j] += lips
				}
			}
			current, previous = previous, current
			frames++
			samples = end
			return nil
		})
		testcheck.NoError(t, err)
		// Exercise eviction between takes. The visual inputs remain cached on
		// the host even if another model needs the whole device.
		if n := testcheck.Must(capabilityruntime.ReleaseIdleSessions(ctx))(t); n == 0 {
			t.Fatal("no completed video session to evict")
		}
		if frames != 56 || samples != len(line.Samples) || driver.ProcessCurrentBytes() != deviceBefore {
			t.Fatalf("%s delivered %d frames, %d/%d samples, device bytes before %d after %d", name, frames, samples, len(line.Samples), deviceBefore, driver.ProcessCurrentBytes())
		}
		for j := range face {
			if face[j] == 0 {
				t.Fatal("no facial motion")
			}
			motion[take][j] = float64(mouth[j]) / float64(face[j])
		}
		t.Logf("%s mouth/face changes %v, stages %+v", name, motion[take], testcheck.Must(stages.Parts())(t))
	}
	if !(motion[0][0] > motion[1][0] && motion[1][1] > motion[0][1]) {
		t.Fatalf("mouth motion did not follow the delayed line: early %v late %v", motion[0], motion[1])
	}
}

// At 320x384, the portrait's eyes are around row 122 and lips around
// row 171. Register translation on the eyes and nose, then compare the
// mouth under that same translation. Use green as the luminance proxy.
func inesMotion(prev, now []byte) (int, int) {
	const w = 320
	change := func(top, offset int) int {
		sum := 0
		for y := top; y < top+60; y += 2 {
			for x := 100; x < 220; x += 2 {
				i := y*w + x
				d := int(now[i]) - int(prev[i+offset])
				sum += max(d, -d)
			}
		}
		return sum
	}
	best, shift := math.MaxInt, 0
	for dy := -12; dy <= 12; dy++ {
		for dx := -12; dx <= 12; dx++ {
			if v := change(92, dy*w+dx); v < best {
				best, shift = v, dy*w+dx
			}
		}
	}
	return best, change(152, shift)
}

// Exercise both edges of the moving convolution window on a short line.
// The original full pass is the reference, including its padding at each cut.
func TestRealitaSpeechFeatures(t *testing.T) {
	root := testcheck.Must(dataroot.Resolve())(t).References("bookstudio")
	source := testcheck.Must(safetensors.OpenFile(FL2VAAudioPath(root)))(t)
	defer func() { testcheck.NoError(t, source.Close()) }()
	const window = 150 // slide the left boundary on the last two chunks
	plan := testcheck.Must(NewRealitaPlan(107))(t)
	var line media.DecodedAudio
	line.Format.SampleRate, line.Format.Channels = audioRate, 1
	line.Samples = make([]float32, plan.AudioLatents*audioHop)
	for i := range line.Samples {
		line.Samples[i] = float32((i*37)%127-63) / 64
	}
	d := audioDecoder{ctx: t.Context(), source: source, streams: 1}
	var previous []float32
	for i := range plan.Chunks {
		chunk := testcheck.Must(plan.Chunk(i))(t)
		begin := time.Now()
		previous = testcheck.Must(d.audioFeatures(line, previous, chunk, window))(t)
		elapsed := time.Since(begin)
		begin = time.Now()
		cold := audioDecoder{ctx: t.Context(), source: source, streams: 1}
		full := cold.encoder(line.Samples[max(0, chunk.AudioEnd-window)*audioHop : chunk.AudioEnd*audioHop])
		testcheck.NoError(t, cold.err)
		t.Logf("chunk %d incremental %s full %s", i, elapsed, time.Since(begin))
		if len(previous) != min(chunk.AudioEnd, window)*audioLatentWidth || !slices.Equal(previous, full) {
			t.Fatalf("chunk %d changed convolutional features", i)
		}
	}
}

// The stereo path provides the original two independent encoder passes.
func TestRealitaMonoMatchesDualMono(t *testing.T) {
	root := testcheck.Must(dataroot.Resolve())(t).References("bookstudio")
	const ticks = 8
	var line media.DecodedAudio
	line.Format.SampleRate = audioRate
	encode := func(channels int) []float32 {
		line.Format.Channels = uint32(channels)
		line.Samples = make([]float32, channels*(ticks*audioHop+13))
		for i := range line.Samples {
			line.Samples[i] = float32((i/channels*37)%127-63) / 64
		}
		start := time.Now()
		z, shape, err := EncodeRef2VAAudio(t.Context(), FL2VAAudioPath(root), line)
		testcheck.NoError(t, err)
		if !slices.Equal(shape, []int{audioChannels, audioStreams, ticks}) || len(z) != audioChannels*audioStreams*ticks {
			t.Fatalf("unexpected encoded shape %v, %d values", shape, len(z))
		}
		t.Logf("%d input channels in %v", channels, time.Since(start))
		return z
	}
	if !slices.Equal(encode(2), encode(1)) {
		t.Fatal("mono encoding changed the stereo conditioning")
	}
}
