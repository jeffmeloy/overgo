//go:build cudatest

package hybridtrain

import (
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/testcheck"
)

func TestHybridOptimizerResumeDevice(t *testing.T) {
	worker := testcheck.Must(device.New(device.DefaultOrdinal()))(t)
	defer worker.Close()
	for index, train := range deviceSegmentTrainers(worker) {
		t.Logf("backend %d", index)
		verifyOptimizerResume(t, train)
		verifyOptimizerStop(t, train)
	}
	stats := testcheck.Must(worker.MemoryStats(t.Context()))(t)
	if stats.CurrentBytes != 0 {
		t.Fatalf("retained %d device bytes", stats.CurrentBytes)
	}
}
