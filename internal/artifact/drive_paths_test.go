package artifact

import (
	"path/filepath"
	"runtime"
	"slices"
	"testing"
)

// TestADrivePathIsMappedInOnePlace verifies that Windows drive-path recognition,
// slash normalization, POSIX-drive rewriting, cross-OS location equivalence,
// and local candidate mapping all work through internal/artifact.
func TestADrivePathIsMappedInOnePlace(t *testing.T) {
	// Serial: uses t.Setenv for OVERGO_DATA_ROOT.
	for _, tc := range []struct {
		raw  string
		want bool
	}{
		{`C:\Users\jeffm\overgo_data\models\wan`, true},
		{`c:/Users/jeffm/overgo_data/models/wan`, true},
		{`Z:\weights.safetensors`, true},
		{`1:\not-a-drive`, false},
		{`C:relative`, false},
		{`/home/ai/overgo_data/models/wan`, false},
		{`relative/path`, false},
		{``, false},
	} {
		if got := IsWindowsDrivePath(tc.raw); got != tc.want {
			t.Errorf("IsWindowsDrivePath(%q) = %t, want %t", tc.raw, got, tc.want)
		}
	}

	if got := NormalizeSlashes(`C:\Users\jeffm\overgo_data\models`); got != "C:/Users/jeffm/overgo_data/models" {
		t.Errorf("NormalizeSlashes = %q, want forward slashes", got)
	}

	posix := "/c/Users/jeffm/file.txt"
	if runtime.GOOS == "windows" {
		if got := POSIXDriveToWindows(posix); got != "c:/Users/jeffm/file.txt" {
			t.Errorf("POSIXDriveToWindows(%q) on windows = %q, want c:/Users/jeffm/file.txt", posix, got)
		}
	} else {
		if got := POSIXDriveToWindows(posix); got != posix {
			t.Errorf("POSIXDriveToWindows(%q) off windows = %q, want unchanged", posix, got)
		}
	}

	if runtime.GOOS != "windows" {
		t.Setenv("OVERGO_DATA_ROOT", "/srv/overgo_data")
		candidates := LocalLocationCandidates(`C:\Users\jeffm\overgo_data\models\wan`)
		wantDataRoot := filepath.Join("/srv/overgo_data", "models", "wan")
		wantMount := filepath.Join("/mnt/windows", "Users", "jeffm", "overgo_data", "models", "wan")
		if !slices.Contains(candidates, wantDataRoot) || !slices.Contains(candidates, wantMount) {
			t.Errorf("LocalLocationCandidates = %v, want %q and %q", candidates, wantDataRoot, wantMount)
		}
		if nonDrive := LocalLocationCandidates(`1:\not-a-drive`); len(nonDrive) != 1 {
			t.Errorf("LocalLocationCandidates on non-letter drive = %v, want unmapped single element", nonDrive)
		}
		if !SameRecordedLocation(`C:\Users\jeffm\overgo_data\models\wan`, `/home/ai/overgo_data/models/wan`) {
			t.Errorf("SameRecordedLocation did not match Windows-recorded model path to Linux data-root path")
		}
		if !SameRecordedLocation(`C:\Users\jeffm\overgo_data\models\wan`, `/mnt/windows/Users/jeffm/overgo_data/models/wan`) {
			t.Errorf("SameRecordedLocation did not match Windows-recorded path to /mnt/windows mount")
		}
		if SameRecordedLocation(`C:\Users\jeffm\overgo_data\models\wan`, `/home/ai/overgo_data/models/other`) {
			t.Errorf("SameRecordedLocation falsely matched distinct model directories")
		}
	}
}
