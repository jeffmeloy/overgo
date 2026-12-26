//go:build modeltest

package main

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"image/png"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

const (
	inesPortrait                    = "a74bff24309f00c882a955ed30f34f4ea2b985988fc4dbf4dfb9cb9224ae6b4c"
	inesPCM                         = "de10f2dad5c34cd7c3115f48755037d28a9965cc7788930f061463be45bc854d"
	inesPrompt                      = "A steady frontal close-up of the woman in <Picture 1>. Static camera."
	inesMotion                      = "She speaks clearly to camera, pausing silently with her lips closed. Her head remains still."
	inesW, inesH, inesFPS, inesRate = 288, 384, 24, 44100
	inesFrames                      = 5 * inesFPS
)

// TestAvatarEngineComparison reads a local, non-production benchmark only.
// Neither the reference engine nor its output enters a model or training path.
// In experiments/h3-video/avatar-ines/comparison, save h3-cold, h3-warm,
// vidu-cold and vidu-warm, each as <stem>.json (avatarCapture below) and
// <stem>.rgb (120 contiguous top-down RGB24 pictures in display order).
// Capture cold from before commissioning, then warm on the same setup.
// Use original ines.png and drive and play the same mono 44100 Hz WAV on
// both sides. Use early.wav twice then 14700 silent samples to meet the reference's
// half-second grid. Hash the signed little-endian 16-bit PCM without headers.
// Prompt and motion are the shared shot intent above. Pin each engine's native
// text formatting, weights, executable and render options in recipe_sha256,
// the hash of <engine>-manifest.json. Use lowercase hex SHA-256 throughout.
//
// Device names the local GPU UUID, model and driver. Name any co-resident
// models (or "none") and the common delivery sink. Measure peak host and GPU
// bytes over the whole workload. Record cumulative exclusive source sample
// ends from playback and monotonic elapsed ns from run start to setup complete,
// each playable picture and completion. A resident warm run can specify
// startup_ns = 0. Never substitute video PTS for ready times. Omit
// unavailable readings so the comparison reports the gap.
func TestAvatarEngineComparison(t *testing.T) {
	roots := replayRoots(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines")
	pic, wave := filepath.Join(dir, "ines.png"), filepath.Join(dir, "early.wav")
	pinShotFixtures(t, map[string]string{pic: inesPortrait, wave: "d25a0fa29dfbc7c17a7780b4f2b360d27b7b333e9b4b9008f7dbd46162cc7e85"})
	portrait := testcheck.Must(png.Decode(bytes.NewReader(testcheck.Must(artifact.ReadContentFile(pic))(t))))(t)
	ref := testcheck.Must(media.ResizeLikeComfyUI(portrait, inesW, inesH))(t)
	green := make([]byte, inesW*inesH)
	for i := range green {
		_, g, _, _ := ref.At(i%inesW, i/inesW).RGBA()
		green[i] = byte(g >> 8)
	}
	line, _, err := media.DecodeAudio(t.Context(), testcheck.Must(artifact.ReadContentFile(wave))(t), 102900)
	testcheck.NoError(t, err)
	samples := append(slices.Repeat(line.Samples, 2), make([]float32, 14700)...)
	pcm := testcheck.Must(media.EncodeWAVPCM16(samples, inesRate))(t)
	if line.Format.SampleRate != inesRate || line.Format.Channels != 1 || len(samples) != 5*inesRate || fmt.Sprintf("%x", sha256.Sum256(pcm[len(pcm)-2*len(samples):])) != inesPCM {
		t.Fatal("changed driving PCM")
	}
	// Freeze the observed delivery times, memory readings and RGB digests together.
	captures := filepath.Join(dir, "comparison")
	pinShotFixtures(t, map[string]string{
		filepath.Join(captures, "h3-cold.json"):   "83b4df69cbbf9bcbf5698c0be04046e29c399b45ee75d590a7257d805c6ccd06",
		filepath.Join(captures, "h3-warm.json"):   "dc4ec45af1d001bffe21d2a1ee9d27ab95174b98c9dc8956f8972231d1c59bd8",
		filepath.Join(captures, "vidu-cold.json"): "3a6d32ba51c4530864b84a7e0d56f2fd2183ac8b99ab04a4c7d974f72087efd3",
		filepath.Join(captures, "vidu-warm.json"): "acfaea0bc3242943a337f019c95c84dfaaf04b045cdbe737fde0a3c16e288ed2",
	})
	var runs [4]avatarCapture
	var scores [4]inesScore
	for i, engine := range []string{"h3", "vidu"} {
		for j, phase := range []string{"cold", "warm"} {
			name := engine + "-" + phase
			stem := filepath.Join(captures, name)
			c := &runs[2*i+j]
			t.Run(name, func(t *testing.T) {
				testcheck.NoError(t, jsonfile.DecodeStrict(stem+".json", c))
				t.Logf("device %q residents %q delivery %q recipe %s RGB %s", c.Device, c.Residents, c.Delivery, c.Recipe, c.RGB)
				testcheck.NoError(t, c.request(engine, phase))
				pinShotFixtures(t, map[string]string{filepath.Join(captures, engine+"-manifest.json"): c.Recipe})
				timingErr := c.timing()
				if timingErr != nil {
					t.Error(timingErr)
					if c.Startup != nil {
						t.Logf("reported startup %s", *c.Startup)
					}
					if len(c.Ready) > 0 {
						t.Logf("reported first picture %s", c.Ready[0])
					}
					t.Logf("reported total %s, peak VRAM/RAM %d/%d bytes (zero means unavailable)", c.Total, c.VRAM, c.RAM)
				}
				rgb := testcheck.Must(artifact.ReadContentFile(stem + ".rgb"))(t)
				testcheck.NoError(t, c.pictures(rgb))
				score := measureInes(rgb, green, samples)
				scores[2*i+j] = score
				t.Logf("unique %d/%d, lost portrait layout %d, background RGB MAE before 3s (n=71) and from 3s (n=48) from first %.3f and adjacent %.3f", score.unique, inesFrames, score.lost, score.drift, score.jitter)
				if timingErr == nil {
					buffered := time.Duration(0)
					for i, at := range c.Ready {
						buffered = max(buffered, at-time.Duration(i)*time.Second/inesFPS)
					}
					t.Logf("startup %s first picture %s earliest continuous start %s total %s %.3f unique fps including startup, peak VRAM/RAM %d/%d bytes", *c.Startup, c.Ready[0], buffered, c.Total, c.fps(score), c.VRAM, c.RAM)
				}
				if score.lost != 0 || math.IsNaN(score.zero) || math.IsInf(score.zero, 0) {
					t.Fatal("portrait layout or variable mouth motion unavailable for sync comparison")
				}
				t.Logf("registered mouth MAE sounding/silent %.3f, RMS correlation at zero %.3f, best %.3f at %+d frames (positive means picture late)", score.mouth, score.zero, score.best, score.lag)
			})
		}
	}
	if t.Failed() {
		t.Fatal("incomplete evidence, no matched comparison")
	}
	testcheck.NoError(t, matchAvatarCaptures(runs))
	if runs[0].Residents == "none" {
		t.Log("video only, co-resident memory unknown")
	}
	for _, pair := range [][2]avatarCapture{{runs[0], runs[1]}, {runs[2], runs[3]}} {
		cold, warm := pair[0], pair[1]
		t.Logf("%s cold minus warm startup %s, first picture %s, total %s", cold.Engine, *cold.Startup-*warm.Startup, cold.Ready[0]-warm.Ready[0], cold.Total-warm.Total)
	}
	for i := range 2 {
		h, v := runs[i], runs[i+2]
		a, b := scores[i], scores[i+2]
		t.Logf("%s Vidu minus H3 first picture %s, total %s, unique fps %+.3f, background drift from 3s %+.3f, zero-lag correlation %+.3f", h.Phase, v.Ready[0]-h.Ready[0], v.Total-h.Total, v.fps(b)-h.fps(a), b.drift[1]-a.drift[1], b.zero-a.zero)
	}
	t.Log("one cold and one warm draw per engine. Mouth motion is a sync proxy. No conversational playback or repeatable advantage established.")
}

func (c avatarCapture) fps(s inesScore) float64 { return float64(s.unique) / c.Total.Seconds() }

type avatarCapture struct {
	Engine     string          `json:"engine"`
	Phase      string          `json:"phase"`
	Device     string          `json:"device"`
	Residents  string          `json:"residents"`
	Delivery   string          `json:"delivery"`
	Recipe     string          `json:"recipe_sha256"`
	Portrait   string          `json:"portrait_sha256"`
	PCM        string          `json:"pcm_sha256"`
	RGB        string          `json:"rgb_sha256"`
	Prompt     string          `json:"prompt"`
	Motion     string          `json:"motion"`
	Seed       int             `json:"seed"`
	Width      int             `json:"width"`
	Height     int             `json:"height"`
	FPS        int             `json:"fps"`
	SampleEnds []int           `json:"sample_ends"`
	Ready      []time.Duration `json:"ready_ns"`
	Startup    *time.Duration  `json:"startup_ns"`
	Total      time.Duration   `json:"total_ns"`
	VRAM       uint64          `json:"peak_vram_bytes"`
	RAM        uint64          `json:"peak_ram_bytes"`
}

func (c avatarCapture) request(engine, phase string) error {
	if c.Engine != engine || c.Phase != phase {
		return fmt.Errorf("got %s-%s, want %s-%s", c.Engine, c.Phase, engine, phase)
	}
	if c.Portrait != inesPortrait || c.PCM != inesPCM || c.Prompt != inesPrompt || c.Motion != inesMotion {
		return errors.New("expected the pinned Ines portrait, five-second PCM, prompt and motion")
	}
	if c.Seed != 42 || c.Width != inesW || c.Height != inesH || c.FPS != inesFPS {
		return fmt.Errorf("got seed %d, %dx%d at %d fps, want seed 42 and 288x384 at 24 fps", c.Seed, c.Width, c.Height, c.FPS)
	}
	if !artifact.ValidHexDigest(c.Recipe) || c.Recipe != strings.ToLower(c.Recipe) || c.Recipe == strings.Repeat("0", 64) {
		return errors.New("missing recipe pin")
	}
	for name, s := range map[string]string{"device": c.Device, "delivery": c.Delivery, "residents": c.Residents} {
		if strings.TrimSpace(s) == "" || strings.EqualFold(strings.TrimSpace(s), "unknown") {
			return fmt.Errorf("missing %s", name)
		}
	}
	return nil
}

func (c avatarCapture) timing() error {
	var gaps []error
	if c.VRAM == 0 || c.RAM == 0 {
		gaps = append(gaps, fmt.Errorf("incomplete peak VRAM/RAM %d/%d bytes", c.VRAM, c.RAM))
	}
	if c.Startup == nil || *c.Startup < 0 || c.Phase == "cold" && *c.Startup == 0 || c.Total <= 0 {
		gaps = append(gaps, errors.New("missing or invalid startup/total time"))
	}
	if len(c.Ready) != inesFrames || len(c.SampleEnds) != inesFrames {
		gaps = append(gaps, fmt.Errorf("got %d ready times and %d sample ends, want %d each", len(c.Ready), len(c.SampleEnds), inesFrames))
	} else {
		for i, at := range c.Ready {
			if at <= 0 || at > c.Total || i > 0 && at < c.Ready[i-1] || c.Startup != nil && at < *c.Startup || c.SampleEnds[i] != (i+1)*inesRate/inesFPS {
				gaps = append(gaps, fmt.Errorf("wrong clock at picture %d, ready %s sample end %d", i, at, c.SampleEnds[i]))
				break
			}
		}
	}
	return errors.Join(gaps...)
}

func (c avatarCapture) pictures(rgb []byte) error {
	if len(rgb) != inesFrames*inesW*inesH*3 || fmt.Sprintf("%x", sha256.Sum256(rgb)) != c.RGB {
		return fmt.Errorf("incomplete or changed RGB, got %d bytes", len(rgb))
	}
	return nil
}

func matchAvatarCaptures(runs [4]avatarCapture) error {
	for i, c := range runs {
		if c.Device != runs[0].Device || c.Residents != runs[0].Residents || c.Delivery != runs[0].Delivery {
			return fmt.Errorf("unmatched hardware, residents or delivery for %s-%s", c.Engine, c.Phase)
		}
		for _, prev := range runs[:i] {
			if (c.Engine == prev.Engine) != (c.Recipe == prev.Recipe) || slices.Equal(c.Ready, prev.Ready) || c.Engine != prev.Engine && c.RGB == prev.RGB {
				return fmt.Errorf("changed recipe or reused evidence for %s-%s", c.Engine, c.Phase)
			}
		}
	}
	return nil
}

type inesScore struct {
	unique, lost         int
	drift, jitter, mouth [2]float64
	zero, best           float64
	lag                  int
}

func measureInes(rgb, green []byte, samples []float32) (s inesScore) {
	const frame = 3 * inesW * inesH
	var energy, motion [inesFrames]float64
	var count [2]int
	seen := make(map[[32]byte]bool)
	for i := range inesFrames {
		now := rgb[i*frame : (i+1)*frame]
		seen[sha256.Sum256(now)] = true
		// The inverted portrait is the same layout control as TestCausalAvatarWindows.
		var direct, inverted int64
		for y := inesH / 8; y < inesH/2; y++ {
			for x := inesW / 4; x < 3*inesW/4; x++ {
				v := int64(now[3*(y*inesW+x)+1])
				d, f := v-int64(green[y*inesW+x]), v-int64(green[(inesH-1-y)*inesW+x])
				direct += d * d
				inverted += f * f
			}
		}
		if direct >= inverted {
			s.lost++
		}
		window := samples[i*inesRate/inesFPS : (i+1)*inesRate/inesFPS]
		for _, v := range window {
			energy[i] += float64(v) * float64(v)
		}
		energy[i] = math.Sqrt(energy[i] / float64(len(window)))
		if i == 0 {
			continue
		}
		prev := rgb[(i-1)*frame : i*frame]
		// Sky on either side of the head, above the shoulders. Keep both
		// accumulated drift and consecutive-frame wobble in 8-bit RGB units.
		period := 0
		if i >= 3*inesFPS {
			period = 1
		}
		for y := range inesH / 2 {
			for _, x := range []int{0, 3 * inesW / 4} {
				start := 3 * (y*inesW + x)
				for j := start; j < start+3*inesW/4; j++ {
					v := int(now[j])
					d, f := v-int(rgb[j]), v-int(prev[j])
					s.drift[period] += float64(max(d, -d))
					s.jitter[period] += float64(max(f, -f))
				}
			}
		}
		motion[i] = registeredMouth(prev, now)
		// The pinned line has exact digital silence in each pause.
		group := 0
		if energy[i] == 0 {
			group = 1
		}
		count[group]++
		s.mouth[group] += motion[i]
	}
	s.unique = len(seen)
	for i, n := range []int{3*inesFPS - 1, inesFrames - 3*inesFPS} {
		size := float64(n * 3 * inesW * inesH / 4)
		s.drift[i] /= size
		s.jitter[i] /= size
		s.mouth[i] /= float64(count[i])
	}
	// Search half a second either way on the same interior transitions.
	// Positive lag pairs later visible movement with earlier audio.
	const radius = inesFPS / 2
	interior := motion[radius : inesFrames-radius]
	if slices.Min(interior) == slices.Max(interior) {
		s.zero = math.NaN()
		return s
	}
	s.best = math.Inf(-1)
	for lag := -radius; lag <= radius; lag++ {
		var x, y, xx, yy, xy float64
		for i := radius; i < inesFrames-radius; i++ {
			a, b := energy[i-lag], motion[i]
			x += a
			y += b
			xx += a * a
			yy += b * b
			xy += a * b
		}
		const n = inesFrames - 2*radius
		r := (n*xy - x*y) / math.Sqrt((n*xx-x*x)*(n*yy-y*y))
		if lag == 0 {
			s.zero = r
		}
		if r > s.best {
			s.best, s.lag = r, lag
		}
	}
	return s
}

// At 288x384 the eyes are at row 122 and the mouth at 171. As in the
// causal trial, find translation on eyes and nose within 12 pixels, then
// use the same shift under the lips. Compare green on a two-pixel grid.
func registeredMouth(prev, now []byte) float64 {
	change := func(top, shift int) int {
		sum := 0
		for y := top; y < top+48; y += 2 {
			for x := inesW/2 - 48; x < inesW/2+48; x += 2 {
				i := 3*(y*inesW+x) + 1
				d := int(now[i]) - int(prev[i+shift])
				sum += max(d, -d)
			}
		}
		return sum
	}
	best, shift := change(98, 0), 0
	for dy := -12; dy <= 12 && best > 0; dy++ {
		for dx := -12; dx <= 12; dx++ {
			offset := 3 * (dy*inesW + dx)
			if d := change(98, offset); d < best {
				best, shift = d, offset
			}
		}
	}
	return float64(change(148, shift)) / (24 * 48)
}
