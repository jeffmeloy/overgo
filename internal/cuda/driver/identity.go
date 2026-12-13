package driver

import (
	"path/filepath"
	"strconv"

	"overgo/internal/devicelibraries"
	"overgo/internal/envsetting"
	"overgo/internal/pathidentity"
)

// IdentityEnvironment names the environment variable a lane that claims the device sets to LibraryIdentity and
// cudatest.Require reads, so go test's cache keys every CUDA test on the driver it ran on: go test keys no file
// outside the module, and the driver library lies in the system directory.
const IdentityEnvironment = "OVERGO_CUDA_DRIVER"

// absentLibrary is the identity of a system that holds no CUDA driver library.
const absentLibrary = "absent"

// identityBase is the base LibraryIdentity writes its numbers in.
const identityBase = 10

// LibraryIdentity is the identity of the CUDA driver library, its size and modification time where the directories the
// CUDA libraries are loaded from (devicelibraries.ToolkitSearchDirs) hold it, the first by the names the driver is opened by: a
// driver update changes it. absentLibrary where none holds it. It had looked for Windows's nvcuda.dll alone, so on
// Linux it was always absent and a driver update kept every cached CUDA pass (SQA-706).
func LibraryIdentity() string {
	for _, directory := range devicelibraries.ToolkitSearchDirs(envsetting.Result("CUDA_PATH"), envsetting.Result("CUDA_HOME")) {
		for _, name := range devicelibraries.DriverCandidates() {
			if filepath.IsAbs(name) {
				continue
			}
			// A driver file that cannot be stated is known by that, so an identity read past it moves with it.
			info, present, err := pathidentity.Present(filepath.Join(directory, name))
			if err != nil {
				return "unreadable " + filepath.Join(directory, name) + ": " + err.Error()
			}
			if present && !info.IsDir() {
				return strconv.FormatInt(info.Size(), identityBase) + ":" + strconv.FormatInt(info.ModTime().UnixNano(), identityBase)
			}
		}
	}
	return absentLibrary
}
