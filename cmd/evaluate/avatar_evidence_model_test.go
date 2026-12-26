//go:build modeltest

package main

import (
	"crypto/sha256"
	"fmt"
	"slices"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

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
