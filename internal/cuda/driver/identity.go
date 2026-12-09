package driver

import (
	"os"
	"path/filepath"
	"strconv"

	"overgo/internal/cuda/dynlib"
	"overgo/internal/envsetting"
)

// IdentityEnvironment names the environment variable a lane that claims the device sets to LibraryIdentity and
// cudatest.Require reads, so go test's cache keys every CUDA test on the driver it ran on: go test keys no file
// outside the module, and the driver library lies in the system directory.
const IdentityEnvironment = "OVERGO_CUDA_DRIVER"

// absentLibrary is the identity of a system that holds no CUDA driver library.
const absentLibrary = "absent"

// identityBase is the base LibraryIdentity writes its numbers in.
const identityBase = 10

// The CUDA driver itself reads CUDA_VISIBLE_DEVICES as it starts, which decides the device it gives first, so a device
// result depends on it though no code here uses it: read through envsetting.Result, it is counted in every identity
// that reaches the driver (internal/inferencesurface).
var _ = envsetting.Result("CUDA_VISIBLE_DEVICES")

// LibraryIdentity is the identity of the CUDA driver library, its size and modification time where the directories the
// CUDA libraries are loaded from (dynlib.ToolkitSearchDirs) hold it, the first by the names the driver is opened by: a
// driver update changes it. absentLibrary where none holds it. It had looked for Windows's nvcuda.dll alone, so on
// Linux it was always absent and a driver update kept every cached CUDA pass (SQA-706).
func LibraryIdentity() string {
	for _, directory := range dynlib.ToolkitSearchDirs(envsetting.Result("CUDA_PATH"), envsetting.Result("CUDA_HOME")) {
		for _, name := range dynlib.DriverCandidates() {
			if filepath.IsAbs(name) {
				continue
			}
			if info, err := os.Stat(filepath.Join(directory, name)); err == nil && !info.IsDir() {
				return strconv.FormatInt(info.Size(), identityBase) + ":" + strconv.FormatInt(info.ModTime().UnixNano(), identityBase)
			}
		}
	}
	return absentLibrary
}
