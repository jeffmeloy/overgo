//go:build modeltest

package latentvideo

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/cuda/driver"
	"overgo/internal/graphruntime"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

type wanPlacement struct {
	Budget, PeakDevice, PeakPinned, H2D, D2H uint64
	Plan                                     graphruntime.StreamPlan
	Positive, Negative, Latent, Frames       string
	ReferenceDB                              float64
}

// The frozen exact clip pins supply precomputed contexts. Use the authors'
// prompt-form fox clip to exercise both encoder passes and all nine VAE frames.
// Each arm needs a fresh allocator, prompt cache and process RSS high water mark.
func TestWanBudgetedClip(t *testing.T) {
	const output = "OVERGO_TEST_WAN_PLACEMENT"
	if path := os.Getenv(output); path != "" {
		result := measureWanPlacement(t)
		testcheck.NoError(t, os.WriteFile(path, testcheck.Must(json.Marshal(result))(t), 0600))
		return
	}
	run := func(gib string) wanPlacement {
		path := filepath.Join(t.TempDir(), "clip.json")
		var logs bytes.Buffer
		receipt, err := processcontrol.Run(t.Context(), processcontrol.Command{
			Path: os.Args[0], Args: []string{"-test.run=^TestWanBudgetedClip$", "-test.timeout=0"},
			Env:    append(os.Environ(), output+"="+path, "OVERGO_DEVICE_BUDGET_GIB="+gib),
			Stdout: &logs, Stderr: &logs,
		})
		if err != nil || receipt.ExitCode != 0 {
			t.Fatalf("Wan cap %q: %v exit %d\n%s", gib, err, receipt.ExitCode, logs.Bytes())
		}
		var m wanPlacement
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(path))(t), &m))
		t.Logf("Wan cap %q GiB, peak RSS %d bytes, wall %d ns, %+v", gib, receipt.PeakResidentBytes, receipt.WallNS, m)
		if receipt.PeakResidentBytes == 0 || m.PeakDevice == 0 || m.H2D == 0 || m.D2H == 0 {
			t.Fatal("missing Wan memory or transfer measurements")
		}
		return m
	}
	// Seven GiB holds the generator but cannot hold the BF16 encoder stack.
	limited, full := run("7"), run("")
	if limited.Budget != 7<<30 || full.Budget != 0 || limited.PeakDevice > limited.Budget || full.PeakDevice <= limited.Budget {
		t.Fatal("Wan did not bring the resident peak within the declared cap")
	}
	p := limited.Plan
	staged := uint64(p.StreamedBlocks) * p.BlockBytes
	// Only the suffix crosses PCIe a second time for the second prompt.
	if full.Plan.StreamedBlocks != 0 || p.StagingSlots != 2 || staged == 0 || limited.PeakPinned < staged || limited.H2D < full.H2D+staged {
		t.Fatal("missing Wan encoder prefetch or repeated suffix upload")
	}
	if limited.Positive == limited.Negative || limited.Positive != full.Positive || limited.Negative != full.Negative || limited.Latent != full.Latent || limited.Frames != full.Frames {
		t.Fatal("Wan placement changed conditioning, denoised latent or decoded float32 RGB")
	}
}

func measureWanPlacement(t *testing.T) wanPlacement {
	var own struct {
		Width, Height, Steps, Square int
		Shift                        float64
		Clips                        []struct {
			Prompt     string
			Seed       int64
			Frames     int
			GuideScale float64 `json:"guide_scale"`
			Means      []byte
		}
	}
	testcheck.NoError(t, jsonfile.Decode(testcheck.FixturePath(t, "fixtures/wan/own_generation.json"), &own))
	if len(own.Clips) != 1 || own.Square <= 0 || own.Width%own.Square != 0 || own.Height%own.Square != 0 {
		t.Fatal("invalid Wan fox reference")
	}
	clip := own.Clips[0]
	ctx, dir := t.Context(), wanModelDir(t)
	release := testcheck.Must(ownModelDirectories(nil, dir))(t)
	defer func() { testcheck.NoError(t, release()) }()
	profile := testcheck.Must(ResolveProfile(dir))(t)
	req := testcheck.Must(profile.complete(WanRequest{
		Prompt: clip.Prompt, Seed: uint64(clip.Seed), Width: own.Width, Height: own.Height,
		Frames: clip.Frames, Steps: own.Steps, Shift: own.Shift, GuideScale: clip.GuideScale,
	}))(t)
	cfg := testcheck.Must(LoadDenoiserConfig(dir, profile.Policy))(t)
	spec := WanTextConditioningSpec(dir, cfg.TextLen)
	spec.Card = true
	encoder := testcheck.Must(promptEncoderFor(spec))(t)
	positive, negative, err := new(wanConditioning).contexts(ctx, spec, req)
	testcheck.NoError(t, err)
	card := encoder.card.(*umt5Device)
	stats := testcheck.Must(card.session.Stats())(t)
	m := wanPlacement{
		Budget: card.budget, PeakPinned: stats.Device.PeakPinnedHostBytes,
		Positive: artifact.SHA256Hex(driver.Bytes(positive)), Negative: artifact.SHA256Hex(driver.Bytes(negative)),
	}
	if card.blocks != nil {
		m.Plan = card.blocks.Plan
	}
	if testcheck.Must(ReleaseCardEncoders(ctx))(t) != 1 || driver.ProcessCurrentBytes() != 0 {
		t.Fatal("Wan encoder retained device weights before generator load")
	}
	g := testcheck.Must(NewGenerator(GeneratorConfig{
		ModelDirectory: dir, Policy: profile.Policy, LatentStats: profile.LatentStats,
		Frames: req.Frames, Width: req.Width, Height: req.Height, CodecLibrary: true,
		Precision: DenoiserPrecision{MatmulWeights: dtype.BF16, RoundAttentionStorage: profile.Precision.RoundAttentionStorage},
	}))(t)
	defer func() { testcheck.NoError(t, g.Close()) }()
	noise := testcheck.Must(newEditNoiseStream(clip.Seed, 0))(t)
	plan, _, err := noise.plan(g.Geometry().Elements())
	testcheck.NoError(t, err)
	frames := sha256.New()
	means := make([]float64, len(clip.Means))
	side := own.Square
	result := testcheck.Must(g.Generate(ctx, GenerateRequest{
		Steps: req.Steps, Shift: req.Shift, GuideScale: req.GuideScale, Sampler: req.Sampler, Schedule: req.Schedule,
		CondContext: positive, UncondContext: negative, Noise: plan,
		Sink: func(i int, frame []float32, h, w int) error {
			if h != req.Height || w != req.Width || len(frame) != media.RGBChannels*h*w || len(frame)*req.Frames != len(means)*side*side {
				return fmt.Errorf("unexpected Wan frame %d geometry %dx%d", i, w, h)
			}
			if !checked.AllFinite32(frame) {
				return fmt.Errorf("non-finite Wan frame %d", i)
			}
			frames.Write(driver.Bytes(frame))
			for j, pixel := range frame {
				c, y, x := j/(h*w), j/w%h, j%w
				block := (i*h/side+y/side)*(w/side) + x/side
				means[block*media.RGBChannels+c] += float64(media.SignedUnitF32ToU8(pixel)) / float64(side*side)
			}
			return nil
		},
	}))(t)
	if result.Decode.OutputFrames != req.Frames || len(result.Denoise.Latent) != g.Geometry().Elements() {
		t.Fatal("incomplete Wan clip")
	}
	var squared float64
	for i, mean := range means {
		delta := mean - float64(clip.Means[i])
		squared += delta * delta
	}
	// TestServedGenerationMatchesTheModelsOwnClip calibrates the fox floor at
	// 38 dB over 16-pixel squares. Measure here before GIF palette rounding.
	m.ReferenceDB = 20 * math.Log10(math.MaxUint8/math.Sqrt(squared/float64(len(means))))
	if m.ReferenceDB < 38 {
		t.Errorf("Wan reference agreement %.2f dB below 38 dB", m.ReferenceDB)
	}
	m.Latent, m.Frames = artifact.SHA256Hex(driver.Bytes(result.Denoise.Latent)), fmt.Sprintf("%x", frames.Sum(nil))
	decode := testcheck.Must(g.decoder.worker.ExecutionStats())(t)
	m.H2D = stats.Execution.HostToDeviceBytes + result.Execution.HostToDeviceBytes + decode.HostToDeviceBytes
	m.D2H = stats.Execution.DeviceToHostBytes + result.Execution.DeviceToHostBytes + decode.DeviceToHostBytes
	m.PeakDevice = driver.ProcessPeakBytes()
	return m
}
