//go:build modeltest

package sensenovarecipe

import (
	"context"
	"errors"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/mediatest"
	"overgo/internal/testcheck"
)

func TestSenseNovaCancellationRecovery(t *testing.T) {
	// Assertions use owned allocations and exact outputs; shared admission suffices.
	_, _, generator := newProductionGenerationFixture(t)
	var oracle generationLeadershipOracle
	testcheck.NoError(t, jsonfile.Decode(senseNovaGenerationGold, &oracle))
	request := GenerationRequest{Prompt: oracle.Request.Prompt, Width: oracle.Request.Width, Height: oracle.Request.Height, Steps: oracle.Request.Steps, Seed: oracle.Request.Seed, CFGScale: oracle.Request.CFGScale, TimestepShift: oracle.Request.TimestepShift}
	var library *driver.Library
	testcheck.NoError(t, generator.worker.Do(t.Context(), func(state *device.State) error { library = state.Driver; return nil }))
	// The first request's picture is held to its pin, and each after a cancellation to the first's.
	var wantPNG string
	checkImage := func(t testing.TB, image latentimage.EncodedImage) {
		t.Helper()
		hash := senseNovaPicture(t, image.Data)
		if wantPNG == "" {
			mediatest.HoldExactPin(t, senseNovaProductionPin, hash, mediatest.NoReference)
			wantPNG = hash
		}
		if hash != wantPNG || image.Width != request.Width || image.Height != request.Height {
			t.Fatalf("recovered native PNG differs: %s (want %s) %dx%d", hash, wantPNG, image.Width, image.Height)
		}
	}
	generate := func(t testing.TB) generationFeatures {
		t.Helper()
		plan := testcheck.Must(generator.prepare(t.Context(), request))(t)
		features := testcheck.Must(generator.integrate(t.Context(), plan))(t)
		image := testcheck.Must(generator.decode(t.Context(), features))(t)
		checkImage(t, image)
		return features
	}
	features := generate(t)
	idle := library.MemoryStats()
	t.Logf("initial idle bytes=%d", idle.CurrentBytes)
	for _, phase := range []string{"prepare", "integrate"} {
		t.Run(phase, func(t *testing.T) {
			var plan *generationPlan
			var err error
			if phase == "integrate" {
				plan = testcheck.Must(generator.prepare(t.Context(), request))(t)
			}
			probe, cancel := cudatest.CancelAfterDeviceWork(t.Context(), library)
			defer cancel(context.Canceled)
			if phase == "prepare" {
				_, err = generator.prepare(probe, request)
			} else {
				_, err = generator.integrate(probe, plan)
			}
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("%s did not cancel after executed device work: %v", phase, err)
			}
			testcheck.NoError(t, generator.Reset(t.Context(), request))
			after := library.MemoryStats()
			if after.CurrentBytes != idle.CurrentBytes {
				t.Errorf("%s cancellation retained device allocation: before=%d after=%d", phase, idle.CurrentBytes, after.CurrentBytes)
			}
			features = generate(t)
			recovered := library.MemoryStats()
			if recovered.CurrentBytes != idle.CurrentBytes {
				t.Fatal("recovered request increased retained device bytes")
			}
			t.Logf("%s canceled after CUDA work; idle bytes=%d; recovered native PNG=%s", phase, after.CurrentBytes, wantPNG)
		})
	}
	canceled, cancel := context.WithCancelCause(t.Context())
	cancel(context.Canceled)
	if _, err := generator.decode(canceled, features); !errors.Is(err, context.Canceled) {
		t.Fatal("decode ignored canceled request", err)
	}
	image := testcheck.Must(generator.decode(t.Context(), features))(t)
	checkImage(t, image)
	if err := generator.Close(canceled); err != nil {
		t.Fatal("close failed with canceled request context", err)
	}
	closed := library.MemoryStats()
	if closed.CurrentBytes != 0 {
		t.Fatalf("closed generator retains %d bytes", closed.CurrentBytes)
	}
	t.Logf("canceled decode recovered; peak_device=%d closed_device=%d", closed.PeakBytes, closed.CurrentBytes)
}
