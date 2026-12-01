//go:build modeltest

package diffusionimage

import (
	"context"
	"slices"
	"testing"
	"time"

	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestRealResidentForwardLeadership(t *testing.T) {
	cudatest.Require(t)
	model := loadArtifactModel(t)
	golden := loadGolden[struct {
		B, H, W int
		X, Out  []float32
	}](t, "fixtures/simplediffusion/real_forward.json")
	if golden.B != 1 {
		t.Fatalf("resident graph currently requires batch 1, got %d", golden.B)
	}
	hostDurations := make([]time.Duration, 3)
	var hostOutput []float32
	for index := range hostDurations {
		started := time.Now()
		hostOutput = testcheck.Must(model.Forward(golden.X, 1, golden.H, golden.W))(t)
		hostDurations[index] = time.Since(started)
	}
	compileStarted := time.Now()
	forward := testcheck.Must(CompileResidentForward(t.Context(), model, 0, 1, golden.H, golden.W))(t)
	defer forward.Close(context.Background())
	compileWall := time.Since(compileStarted)
	before := testcheck.Must(forward.Stats(t.Context()))(t)
	coldStarted := time.Now()
	deviceOutput := testcheck.Must(forward.Execute(t.Context(), golden.X))(t)
	coldWall := time.Since(coldStarted)
	warmDurations := make([]time.Duration, 3)
	for index := range warmDurations {
		started := time.Now()
		deviceOutput = testcheck.Must(forward.Execute(t.Context(), golden.X))(t)
		warmDurations[index] = time.Since(started)
	}
	after := testcheck.Must(forward.Stats(t.Context()))(t)
	slices.Sort(hostDurations)
	slices.Sort(warmDurations)
	hostMedian, warmMedian := hostDurations[1], warmDurations[1]
	hostDiff := testutil.MaxAbsDiff(hostOutput, golden.Out)
	deviceDiff := testutil.MaxAbsDiff(deviceOutput, golden.Out)
	hostToDeviceCopies := after.Execution.HostToDeviceCopies - before.Execution.HostToDeviceCopies
	hostToDeviceBytes := after.Execution.HostToDeviceBytes - before.Execution.HostToDeviceBytes
	t.Logf("real SimpleDiffusion resident forward: compile=%s cold=%s warm_median=%s host_median=%s", compileWall, coldWall, warmMedian, hostMedian)
	t.Logf("quality: host_max=%.3e cuda_max=%.3e static=%.3f MiB held=%.3f MiB peak=%.3f MiB h2d=%d copies/%.3f MiB", hostDiff, deviceDiff, float64(after.StaticBytes)/(1<<20), float64(after.HeldBytes)/(1<<20), float64(after.Device.PeakBytes)/(1<<20), hostToDeviceCopies, float64(hostToDeviceBytes)/(1<<20))
	if hostDiff > tolReal || deviceDiff > 2e-5 {
		t.Fatalf("resident quality exceeds gates: host=%.3e cuda=%.3e", hostDiff, deviceDiff)
	}
	if coldWall >= hostMedian {
		t.Fatalf("resident cold execution %s does not beat host median %s", coldWall, hostMedian)
	}
	if warmMedian*4 >= hostMedian {
		t.Fatalf("resident warm median %s does not beat host %s by 4x", warmMedian, hostMedian)
	}
	if hostToDeviceBytes >= 1<<20 {
		t.Fatalf("resident execution uploaded %.3f MiB after static binding", float64(hostToDeviceBytes)/(1<<20))
	}
	// The ledger counts what the card charged for the weights' chunks, whole pages (6f5a7db52), so the forward's own
	// memory is the peak above what the chunks hold, not above the weights' bytes.
	if after.StaticBytes < 350<<20 || after.HeldBytes < after.StaticBytes || after.Device.PeakBytes > after.HeldBytes+140<<20 {
		t.Fatalf("resident memory static=%d held=%d peak=%d exceeds evidence range", after.StaticBytes, after.HeldBytes, after.Device.PeakBytes)
	}
}
