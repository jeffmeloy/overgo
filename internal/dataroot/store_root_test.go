package dataroot

import (
	"slices"
	"testing"
)

// TestEnvWith proves EnvWith appends OVERGO_DATA_ROOT when absent and replaces
// any existing OVERGO_DATA_ROOT entry without mutating the caller's slice.
func TestEnvWith(t *testing.T) {
	original := []string{"PATH=/usr/bin", "HOME=/home/test"}
	withRoot := EnvWith(original, "/data/overgo")
	if len(original) != 2 {
		t.Fatalf("caller slice mutated: %v", original)
	}
	want := []string{"PATH=/usr/bin", "HOME=/home/test", Env + "=/data/overgo"}
	if !slices.Equal(withRoot, want) {
		t.Fatalf("EnvWith = %v, want %v", withRoot, want)
	}

	replaced := EnvWith([]string{"A=1", Env + "=/old", "B=2", Env + "=/older"}, "/new")
	wantReplaced := []string{"A=1", "B=2", Env + "=/new"}
	if !slices.Equal(replaced, wantReplaced) {
		t.Fatalf("EnvWith replace = %v, want %v", replaced, wantReplaced)
	}
}
