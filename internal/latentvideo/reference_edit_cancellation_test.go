//go:build modeltest

package latentvideo

import (
	"context"
	"errors"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/testcheck"
)

func TestLiveEditCancellationRecovery(t *testing.T) {
	// Assertions use owned allocations and exact outputs; shared admission suffices.
	runtime, text, source, initial := newLiveEditRuntimeFixture(t)
	workers := []*device.Worker{runtime.encoder.codec.worker, runtime.denoiser.worker, runtime.decoder.worker}
	libraries := make([]*driver.Library, len(workers))
	for index, worker := range workers {
		testcheck.NoError(t, worker.Do(t.Context(), func(state *device.State) error { libraries[index] = state.Driver; return nil }))
	}
	// generate runs the request whole and returns its latent's and decoded frames' digests; a run after a cancellation
	// is held to the uncanceled run's, whose own are TestLiveEditDeviceRuntime's pins.
	generate := func(t testing.TB) [2]string {
		t.Helper()
		var frames [][]float32
		result := testcheck.Must(runtime.Run(t.Context(), text, 0, source, initial, func(_ int, frame []float32, _, _ int) error {
			frames = append(frames, append([]float32(nil), frame...))
			return nil
		}))(t)
		if len(frames) != runtime.sourcePlan.Source.Frames {
			t.Fatalf("the run decoded %d frames; want %d", len(frames), runtime.sourcePlan.Source.Frames)
		}
		return [2]string{hashReferenceEditValues(result.Latent), hashReferenceEditFrames(frames)}
	}
	native := generate(t)
	recovers := func(t testing.TB) {
		t.Helper()
		if recovered := generate(t); recovered != native {
			t.Fatalf("recovery changed the native latent or decoded frames: %v, uncanceled %v", recovered, native)
		}
	}
	idle := make([]uint64, len(libraries))
	for index, library := range libraries {
		idle[index] = library.MemoryStats().CurrentBytes
	}
	for index, phase := range []string{"source", "denoise", "decode"} {
		t.Run(phase, func(t *testing.T) {
			// Re-encode the same source to exercise cancellation after native
			// encoder work. A canceled encode must not populate the cache.
			if phase == "source" {
				runtime.sourceLatent = nil
			}
			ctx, cancel := cudatest.CancelAfterDeviceWork(t.Context(), libraries[index])
			defer cancel(context.Canceled)
			frames := 0
			_, err := runtime.Run(ctx, text, 0, source, initial, func(_ int, _ []float32, _, _ int) error { frames++; return nil })
			if !errors.Is(err, context.Canceled) || frames != 0 {
				t.Fatalf("%s cancellation err=%v published_frames=%d", phase, err, frames)
			}
			if phase == "source" && runtime.sourceLatent != nil {
				t.Fatal("canceled encoding populated the source cache")
			}
			recovers(t)
			for owner, library := range libraries {
				if got := library.MemoryStats().CurrentBytes; got != idle[owner] {
					t.Fatalf("%s recovery changed owner %d retained memory: %d -> %d", phase, owner, idle[owner], got)
				}
			}
			t.Logf("%s canceled after CUDA work; retry preserved native latent and frames; owned bytes=%v", phase, idle)
		})
	}
	t.Run("frame_publication", func(t *testing.T) {
		ctx, cancel := context.WithCancelCause(t.Context())
		defer cancel(context.Canceled)
		frames := 0
		_, err := runtime.Run(ctx, text, 0, source, initial, func(_ int, _ []float32, _, _ int) error { frames++; cancel(context.Canceled); return nil })
		if !errors.Is(err, context.Canceled) || frames != 1 {
			t.Fatalf("frame publication cancellation err=%v frames=%d", err, frames)
		}
		recovers(t)
	})
	testcheck.NoError(t, runtime.Close())
	for owner, library := range libraries {
		stats := library.MemoryStats()
		if stats.CurrentBytes != 0 {
			t.Fatalf("closed owner %d retains %d bytes", owner, stats.CurrentBytes)
		}
		t.Logf("closed owner=%d peak_bytes=%d current_bytes=%d", owner, stats.PeakBytes, stats.CurrentBytes)
	}
}
