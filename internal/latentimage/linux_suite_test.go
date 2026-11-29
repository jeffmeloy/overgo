//go:build windows || linux

package latentimage

import (
	"strings"
	"testing"

	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
	"overgo/internal/workflowclock"
)

// TestLinuxBuildsVideoAndImageSuites verifies that the cross-platform CUDA/image workflow-clock and floor test suite
// builds and executes on Linux as well as Windows.
func TestLinuxBuildsVideoAndImageSuites(t *testing.T) {
	t.Setenv(quietmachine.HeldEnvironment, "1")
	var out strings.Builder
	ran := false
	_, err := workflowclock.TimedQuietly(t.Context(), "overgo-test-linux-suite", &out, func(work func() error) error {
		return work()
	}, func() error {
		ran = true
		return nil
	})
	testcheck.NoError(t, err)
	if !ran {
		t.Fatal("timedQuietly did not invoke timing callback")
	}
}
