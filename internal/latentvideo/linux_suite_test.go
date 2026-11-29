//go:build windows || linux

package latentvideo

import "testing"

// TestLinuxBuildsVideoAndImageSuites verifies that the cross-platform CUDA/video test suite builds and runs on Linux as
// well as Windows.
func TestLinuxBuildsVideoAndImageSuites(t *testing.T) {
	t.Parallel()
	profile, err := declaredProfile()
	if err != nil || profile.validate() != nil {
		t.Fatalf("declaredProfile() = (%+v, %v, validate=%v); want a valid video profile", profile, err, profile.validate())
	}
}
