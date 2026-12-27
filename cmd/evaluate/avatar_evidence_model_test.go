//go:build modeltest

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestStudioVocalGuideAgainstMix compares the installed FFmpeg dialogue
// filter with a plain downmix on known sources, before any portrait draw.
// The center of a stereo image need not be the selected presenter.
func TestStudioVocalGuideAgainstMix(t *testing.T) {
	root := testcheck.Must(dataroot.Resolve())(t).RoleRoot(dataroot.RoleExperiments)
	line := filepath.Join(root, "h3-video", "studio-whisper-30f98825e", "late.wav")
	other := filepath.Join(root, "drama3", "served-0.wav")
	pinShotFixtures(t, map[string]string{
		line:  "4339ba5c7e3b4b6f376c6553c4d12f1b8767ab75f8d79066cd5db1f825f7d850",
		other: "c5e9d62ed5d3149fa7c7073d2c7e4eaea0310aa374f21b8463ff739899884096",
	})
	mono := func(path string) []float32 {
		audio, _, err := media.DecodeAudio(t.Context(), testcheck.Must(artifact.ReadContentFile(path))(t), 8*inesRate)
		testcheck.NoError(t, err)
		if audio.Format.Channels != 1 || audio.Format.SampleRate != inesRate {
			t.Fatal("changed source format", audio.Format)
		}
		return audio.Samples
	}
	voice, competing := mono(line), mono(other)
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	center := func(input []float32, delay int) []float32 {
		t.Helper()
		var raw bytes.Buffer
		testcheck.NoError(t, binary.Write(&raw, binary.LittleEndian, input))
		filter := fmt.Sprintf("apad=pad_len=%d,dialoguenhance=original=1:enhance=0,pan=mono|c0=FC,atrim=start_sample=%d", delay, delay)
		out := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: ffmpeg, Stdin: &raw, Args: []string{
			"-v", "error", "-f", "f32le", "-ar", strconv.Itoa(inesRate), "-ac", "2", "-i", "pipe:0", "-af", filter, "-f", "f32le", "pipe:1",
		}}))(t)
		y := testcheck.Must(media.DecodeFloat32LE(out))(t)
		if 2*len(y) != len(input) {
			t.Fatal("guide changed duration", len(input)/2, len(y))
		}
		return y
	}
	// Calibrate delay and gain on an isolated pulse, never by aligning
	// to the target words. Check the very last sample survives flushing.
	pulse := make([]float32, 2*inesRate)
	at := inesRate / 2
	pulse[2*at], pulse[2*at+1] = 1, 1
	raw := center(pulse, 0)
	gain := slices.Max(raw)
	delay := slices.Index(raw, gain) - at
	if gain <= 0 || delay < 0 {
		t.Fatal("no causal center pulse", gain, delay)
	}
	pulse[len(pulse)-2], pulse[len(pulse)-1] = 1, 1
	aligned := center(pulse, delay)
	t.Logf("delay %d samples at %d Hz, gain %.4f, end pulse %.4f", delay, inesRate, gain, aligned[len(aligned)-1])
	if aligned[at] <= 0 || aligned[at] != slices.Max(aligned[:inesRate-1]) ||
		aligned[len(aligned)-1] <= 0 || aligned[len(aligned)-1] != slices.Max(aligned[at+1:]) {
		t.Fatal("lost or mistimed a pulse")
	}

	rms := func(samples []float32) float32 {
		var energy float64
		for _, x := range samples {
			energy += float64(x) * float64(x)
		}
		return float32(math.Sqrt(energy / float64(len(samples))))
	}
	const pause = 30 * inesRate / inesFPS
	if len(voice) != 8*inesRate || rms(voice[:pause]) != 0 {
		t.Fatal("expected the eight-second whisper with a quiet lead-in")
	}
	level := rms(voice)
	// Match power over the complete mix, including the repeated portion.
	interference := make([]float32, len(voice))
	for i := range interference {
		interference[i] = competing[i%len(competing)]
	}
	scale := level / rms(interference)
	for i := range interference {
		interference[i] *= scale
	}
	rng := rand.New(rand.NewPCG(44, 55))
	db := func(got, want []float32) float64 { return testcheck.Must(testutil.LatentDecibels(got, want))(t) }
	for _, name := range []string{"noise", "competing left", "target left"} {
		stereo, mix := make([]float32, 2*len(voice)), make([]float32, len(voice))
		for i, x := range voice {
			y := interference[i]
			left, right := x+y, x
			switch name {
			case "noise":
				left, right = x+level*float32(rng.NormFloat64()), x+level*float32(rng.NormFloat64())
			case "target left":
				right = y
			}
			stereo[2*i], stereo[2*i+1] = left, right
			mix[i] = (left + right) / 2
		}
		guide := center(stereo, delay)
		for i := range guide {
			guide[i] /= gain
		}
		before, after := db(mix, voice), db(guide, voice)
		oldGap, newGap := rms(mix[:pause]), rms(guide[:pause])
		t.Logf("%s: mix %.2f dB, guide %.2f dB, leakage RMS during pause %.6f to %.6f", name, before, after, oldGap, newGap)
		if name == "target left" {
			wrong := db(guide, interference)
			t.Logf("guide vs competing voice %.2f dB", wrong)
			if after >= before || wrong <= after {
				t.Fatal("expected the centered competitor to defeat selection")
			}
		} else if after <= before || newGap >= oldGap {
			t.Fatal("no center separation", name)
		}
	}
}

func TestAvatarCaptureControls(t *testing.T) {
	var runs [4]avatarCapture
	for i := range runs {
		engine, phase := []string{"h3", "vidu"}[i/2], []string{"cold", "warm"}[i%2]
		start := time.Second
		c := avatarCapture{Engine: engine, Phase: phase, Device: "local", Residents: "none", Delivery: "RGB",
			Recipe: fmt.Sprintf("%x", sha256.Sum256([]byte(engine))), RGB: engine,
			Portrait: inesPortrait, PCM: inesPCM, Prompt: inesPrompt, Motion: inesMotion,
			Seed: 42, Width: 288, Height: 384, FPS: 24, Startup: &start, Total: 8 * time.Second, RAM: 1, VRAM: 1}
		for frame := 1; frame <= 120; frame++ {
			c.Ready = append(c.Ready, start+time.Duration(frame)*time.Second/24+time.Duration(i))
			c.SampleEnds = append(c.SampleEnds, frame*44100/24)
		}
		testcheck.NoError(t, c.request(engine, phase))
		testcheck.NoError(t, c.timing())
		runs[i] = c
	}
	testcheck.NoError(t, matchAvatarCaptures(runs))
	for name, change := range map[string]func(*avatarCapture){
		"audio":           func(c *avatarCapture) { c.PCM = inesPortrait },
		"portrait":        func(c *avatarCapture) { c.Portrait = inesPCM },
		"prompt":          func(c *avatarCapture) { c.Prompt += "!" },
		"seed":            func(c *avatarCapture) { c.Seed++ },
		"scale":           func(c *avatarCapture) { c.Width = 320 },
		"phase":           func(c *avatarCapture) { c.Phase = "cold" },
		"unidentified":    func(c *avatarCapture) { c.Recipe = "" },
		"hardware":        func(c *avatarCapture) { c.Device = "other" },
		"delivery":        func(c *avatarCapture) { c.Delivery = "file" },
		"residents":       func(c *avatarCapture) { c.Residents = "chat" },
		"recipe":          func(c *avatarCapture) { c.Recipe = inesPCM },
		"startup":         func(c *avatarCapture) { c.Startup = nil },
		"memory":          func(c *avatarCapture) { c.VRAM = 0 },
		"samples":         func(c *avatarCapture) { c.SampleEnds[72]++ },
		"missing picture": func(c *avatarCapture) { c.Ready = c.Ready[:119] },
		"early":           func(c *avatarCapture) { c.Ready[0] = time.Nanosecond },
		"reversed":        func(c *avatarCapture) { c.Ready[90] = c.Ready[15] },
		"total":           func(c *avatarCapture) { c.Total = c.Ready[119] - 1 },
		"reused timing":   func(c *avatarCapture) { c.Ready = runs[2].Ready },
		"reused output":   func(c *avatarCapture) { c.RGB = runs[0].RGB },
	} {
		bad := runs
		c := &bad[3]
		c.SampleEnds = slices.Clone(c.SampleEnds)
		c.Ready = slices.Clone(c.Ready)
		change(c)
		if c.request("vidu", "warm") == nil && c.timing() == nil && matchAvatarCaptures(bad) == nil {
			t.Errorf("accepted %s", name)
		}
	}
}

func TestAvatarImageAndAudioMeasurement(t *testing.T) {
	// Change just the sky at 3 seconds. Pulse the lips exactly three
	// frames after each audio pulse. Only one pixel tags frame identity.
	const frame = 288 * 384 * 3
	rgb := make([]byte, 120*frame)
	green := make([]byte, 288*384)
	samples := make([]float32, 5*44100)
	for _, i := range []int{16, 24, 37, 60, 79, 85, 99} {
		for k := i * 44100 / 24; k < (i+1)*44100/24; k++ {
			samples[k] = 1
		}
	}
	var lips byte
	for i := range 120 {
		now := rgb[i*frame : (i+1)*frame]
		if i >= 3 && samples[(i-3)*44100/24] > 0 {
			lips ^= 48
		}
		for y := range 192 {
			for x := range 288 {
				j := y*288 + x
				if x < 72 || x >= 216 {
					if i >= 72 {
						now[3*j] = 144
					}
					continue
				}
				green[j] = 100
				now[3*j+1] = 100
				if y >= 148 && x >= 96 && x < 192 {
					now[3*j+1] += lips
				}
			}
		}
		now[frame-1] = byte(i)
	}
	c := avatarCapture{RGB: fmt.Sprintf("%x", sha256.Sum256(rgb))}
	testcheck.NoError(t, c.pictures(rgb))
	s := measureInes(rgb, green, samples)
	if s.unique != 120 || s.lost != 0 || s.drift != [2]float64{0, 48} || s.jitter != [2]float64{0, 1} || s.lag != 3 || s.best != 1 || s.zero >= s.best || s.mouth[0] != 0 || s.mouth[1] <= 0 {
		t.Fatalf("wrong drift or speech alignment %+v", s)
	}
	rgb[0]++
	if c.pictures(rgb) == nil || c.pictures(rgb[:len(rgb)-1]) == nil {
		t.Error("accepted changed or partial RGB")
	}
}
