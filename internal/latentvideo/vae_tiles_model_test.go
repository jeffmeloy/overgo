//go:build modeltest

package latentvideo

import (
	"errors"
	"fmt"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/media"
	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

func TestWanBoundedCodec(t *testing.T) {
	dir := wanModelDir(t)
	id := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, AutoencoderWeights(dir)))(t)
	if id.DigestHex() != "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981" {
		t.Fatalf("unexpected Wan2.1 VAE %s", id)
	}
	start := driver.ProcessCurrentBytes()
	r := testcheck.Must(LoadAutoencoderRuntime(dir))(t)
	defer func() {
		testcheck.NoError(t, r.Close(t.Context()))
		if driver.ProcessCurrentBytes() != start {
			t.Error("Wan VAE leaked device allocations")
		}
	}()
	for _, s := range []*vaeDecoderCUDASession{r.encoder.codec, r.decoder} {
		for _, op := range s.Plan.Operations {
			// Wan uses one 384-wide spatial head. Splitting it into
			// flash-sized heads would change the softmax.
			if op.Operator == media.CodecAttention && executor.BF16CacheAttention(uint64(op.InputChannels)) {
				t.Fatalf("add a flash control for supported head width %d", op.InputChannels)
			}
		}
	}
	// The nine different crops exercise the first-frame skip, the zero
	// prefix on the second latent, and both live cache slots on the third.
	// A single 720p picture crosses the old shared-memory launch limit.
	for _, tc := range []struct {
		frames, h, w int
		budget       uint64
	}{{9, 64, 96, 32 << 20}, {1, 720, 1280, 1 << 30}} {
		t.Run(fmt.Sprintf("%dx%dx%d", tc.w, tc.h, tc.frames), func(t *testing.T) {
			shape := SourceVideoShape{Channels: media.RGBChannels, Frames: tc.frames, Height: tc.h, Width: tc.w}
			plan := testcheck.Must(CompileSourceCodecBoundary(SourceCodecProfile{InputChannels: r.graph.InputChannels, LatentChannels: r.graph.LatentChannels, Stride: r.graph.Stride, LatentStats: r.stats}, shape))(t)
			// Repeat the same digest-checked production frame for 720p.
			crop := shape
			crop.Height, crop.Width = min(tc.h, 480), min(tc.w, 832)
			source := loadRealSourceCrops(t, crop)
			if crop != shape {
				original := source
				source = make([]float32, testcheck.Must(plan.SourceElements())(t))
				for j := range source {
					c, y, x := j/(tc.h*tc.w), j/tc.w%tc.h, j%tc.w
					source[j] = original[(c*crop.Height+y%crop.Height)*crop.Width+x%crop.Width]
				}
			}
			var control []float32
			encode := func() ([]float32, error) {
				z, stats, err := r.encoder.Encode(t.Context(), plan, source)
				if err == nil && (stats.SourceChunks != len(plan.SourceChunks) || stats.LatentFrames != plan.Latent.Frames) {
					t.Fatal("incorrect source chunk schedule")
				}
				return z, err
			}
			decode := func() ([]float32, error) {
				var pixels []float32
				latent := plan.Latent
				stats, err := r.decoder.DecodeContext(t.Context(), r.stats, control, latent.Frames, latent.Height, latent.Width, func(i int, frame []float32, h, w int) error {
					if h != tc.h || w != tc.w || len(frame) != shape.Channels*h*w || i*len(frame) != len(pixels) {
						return fmt.Errorf("unexpected frame %d at %dx%d", i, w, h)
					}
					pixels = append(pixels, frame...)
					return nil
				})
				if err == nil && stats.OutputFrames != tc.frames {
					t.Fatal("incomplete decode")
				}
				return pixels, err
			}
			compare := func(s *vaeDecoderCUDASession, run func() ([]float32, error)) []float32 {
				t.Helper()
				s.workspaceLimit = 1
				held := driver.ProcessCurrentBytes()
				_, err := run()
				refused, ok := errors.AsType[*executor.MemoryCapacityError](err)
				if !ok || refused.Available != 1 || refused.Required > tc.budget || driver.ProcessCurrentBytes() != held {
					t.Fatalf("expected preflight refusal before workspace allocation, got %v", err)
				}
				measure := func(budget uint64) ([]float32, uint64) {
					t.Helper()
					s.workspaceLimit = budget
					before := testcheck.Must(s.worker.ResetPeakBytes())(t)
					values := testcheck.Must(run())(t)
					peak := testcheck.Must(s.MemoryStats())(t).PeakBytes - before.CurrentBytes
					if len(values) == 0 || !checked.AllFinite32(values) || peak == 0 {
						t.Fatal("missing or invalid codec output")
					}
					if tc.h == 720 {
						scores := s.buffers[media.ProgramCodecWorkspace(media.CodecWorkspaceScratch, libraryAttentionSlot)].elements
						plane := plan.Latent.Height * plan.Latent.Width
						if scores == 0 || (scores == plane*plane) != (budget == 0) {
							t.Fatalf("720p global attention used %d scores under budget %d", scores, budget)
						}
					}
					if budget == 0 {
						if s.tiles.strips != nil {
							t.Fatal("control was tiled")
						}
					} else if peak > budget || s.buffers[media.ProgramCodecWorkspace(media.CodecWorkspaceActivation, 2)].elements == 0 {
						t.Fatalf("peak %d, budget %d, missing spatial strips or exceeded budget", peak, budget)
					}
					testcheck.NoError(t, s.releaseWorkspace())
					if driver.ProcessCurrentBytes() != held {
						t.Fatal("retained codec workspace")
					}
					return values, peak
				}
				want, full := measure(0)
				got, limited := measure(tc.budget)
				diff := sourceCodecMaxAbs(got, want)
				t.Logf("%s workspace %d -> %d, budget %d, max absolute error %g", s.Plan.Operations[0].Name, full, limited, tc.budget, diff)
				// A strip preserves every local reduction. With global attention
				// the query split changes SGEMM accumulation order. Allow one
				// unit-scale F32 epsilon per operation on each path there.
				var tolerance float64
				if tc.h == 720 {
					tolerance = 2 * float64(len(s.Plan.Operations)) * roundoff.F32Epsilon
				}
				if limited >= full || diff > tolerance {
					t.Fatal("Wan tiling lost memory or F32 parity")
				}
				return want
			}
			control = compare(r.encoder.codec, encode)
			compare(r.decoder, decode)
		})
	}
}
