//go:build modeltest

package mosstrain

import (
	"context"
	"math/rand/v2"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/cuda/device"
	"overgo/internal/latentimage"
	"overgo/internal/optimizer"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// BenchmarkMOSSAdapterStepOnTheCheckpoint measures one adapter step of the real
// transformer: its wall, its peak device memory and whether its loss falls on
// the example it stepped on. Its output is a measurement, which it logs and
// checks nothing of, so no lane runs it (lanes list no benchmark); it runs on
// demand:
//
//	go test -tags modeltest -run '^$' -bench '^BenchmarkMOSSAdapterStepOnTheCheckpoint$' -benchtime=1x ./internal/mosstrain
func BenchmarkMOSSAdapterStepOnTheCheckpoint(b *testing.B) {
	root := testutil.ModelArtifactDir(b, "MOSS-Image-SFT-797fa8e678b4f")
	spec := testcheck.Must(latentimage.ReadRotaryTransformer(root))(b)
	source := testcheck.Must(safetensors.OpenSource(filepath.Join(root, "transformer")))(b)
	defer source.Close()
	options := Options{Rank: 16, Alpha: 16}
	config := optimizer.Config{BaseLearningRate: 1e-3, Momentum: 0.9, Schedule: optimizer.ScheduleConstant}
	started := time.Now()
	trainer := testcheck.Must(New(b.Context(), spec, options, func(name string) ([]float32, error) {
		tensor, ok := source.Tensors[name]
		if !ok {
			return nil, context.Canceled
		}
		return safetensors.ReadF32(tensor)
	}, InitialAdapter(spec, options, 42), config))(b)
	defer trainer.Close()
	b.Logf("placed in %.1fs", time.Since(started).Seconds())
	for b.Loop() {
		for _, extent := range []int{32, 64} {
			geometry := Geometry{Height: extent, Width: extent, Text: 64}
			if extent == 32 {
				testcheck.NoError(b, trainer.Reserve(b.Context(), Geometry{Height: 64, Width: 64, Text: 64}))
			}
			stream := rand.New(rand.NewPCG(1, 2))
			values := func(count int) []float32 {
				out := make([]float32, count)
				for index := range out {
					out[index] = float32(stream.NormFloat64())
				}
				return out
			}
			latent, noise := values(geometry.image()*spec.InChannels), values(geometry.image()*spec.InChannels)
			example := Example{Geometry: geometry, Latent: latent, Refined: values(geometry.Text * spec.Hidden)}
			noised, target := FlowPath(latent, noise, 0.5)
			testcheck.NoError(b, trainer.Clear())
			started = time.Now()
			loss := testcheck.Must(trainer.Accumulate(b.Context(), example, noised, target, 500))(b)
			forwardBackward := time.Since(started)
			norm := testcheck.Must(trainer.Gather(1))(b)
			started = time.Now()
			if _, err := trainer.Apply(loss, norm); err != nil {
				b.Fatal(err)
			}
			applied := time.Since(started)
			after := testcheck.Must(trainer.Loss(b.Context(), example, noised, target, 500))(b)
			var peak uint64
			testcheck.NoError(b, trainer.worker.Do(b.Context(), func(state *device.State) error {
				peak = state.Driver.MemoryStats().PeakBytes
				return nil
			}))
			b.Logf("picture %d square: forward and backward %.2fs, apply %.2fs, loss %.5f then %.5f, gradient %.4g, peak %.2f GiB", extent*16, forwardBackward.Seconds(), applied.Seconds(), loss, after, norm, float64(peak)/(1<<30))
		}
	}
}
