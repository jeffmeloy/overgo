package driver

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/devicelibraries"
	"overgo/internal/envsetting"
)

// TestTheDriverIdentityIsTheLinuxLibrary holds the driver's identity to the CUDA driver library the directories the CUDA
// libraries load from hold, wherever one does, so a driver update invalidates every cached CUDA pass: it had looked for
// Windows's nvcuda.dll alone and read absent on Linux, and the test that held it passed with nothing to hold (SQA-706).
func TestTheDriverIdentityIsTheLinuxLibrary(t *testing.T) {
	t.Parallel()
	want := absentLibrary
	for _, directory := range devicelibraries.ToolkitSearchDirs(envsetting.Result("CUDA_PATH"), envsetting.Result("CUDA_HOME")) {
		if info, err := os.Stat(filepath.Join(directory, "libcuda.so.1")); err == nil && want == absentLibrary {
			want = strconv.FormatInt(info.Size(), identityBase) + ":" + strconv.FormatInt(info.ModTime().UnixNano(), identityBase)
		}
	}
	got := LibraryIdentity()
	t.Logf("the driver library reads %s", got)
	if got != want {
		t.Fatalf("the driver's identity is %q; want %q, the libcuda.so.1 the CUDA libraries' directories hold", got, want)
	}
}
