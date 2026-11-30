//go:build !windows && !linux

package dynlib

import "errors"

var errUnsupported = errors.New("dynlib: native shared libraries are unsupported on this platform")

// Library is a dynamically loaded shared library handle.
type Library struct{}

// Proc is a resolved symbol inside a Library.
type Proc struct {
	Name string
}

// Open reports that native shared libraries are unsupported on this platform.
func Open(string) (*Library, error) { return nil, errUnsupported }

// OpenGlobal reports that native shared libraries are unsupported on this platform.
func OpenGlobal(string) (*Library, error) { return nil, errUnsupported }

// Close releases the library handle.
func (*Library) Close() error { return nil }

// Find reports that native shared libraries are unsupported on this platform.
func (*Library) Find(string) (*Proc, error) { return nil, errUnsupported }

// Call is a no-op where native shared libraries are unsupported.
func (*Proc) Call(...uintptr) uintptr { return 0 }

// BytePtrFromString reports that native shared libraries are unsupported on this platform.
func BytePtrFromString(string) (*byte, error) { return nil, errUnsupported }

// ReadCString returns an empty string where native shared libraries are unsupported.
func ReadCString(uintptr, int) string { return "" }

// DriverCandidates returns the candidate shared library names for the CUDA driver.
func DriverCandidates() []string { return nil }

// NVMLCandidates returns the candidate shared library names for NVML.
func NVMLCandidates() []string { return nil }

// CuBLASNames returns the candidate shared library names for cuBLAS and cuBLASLt.
func CuBLASNames() (blas, blasLt []string) { return nil, nil }

// CuDNNNames returns the candidate primary shared library names for cuDNN.
func CuDNNNames() []string { return nil }

// CuDNNParts returns the sidecar cuDNN library files that must be preloaded on this host.
func CuDNNParts() []string { return nil }

// ToolkitSearchDirs returns platform search directories for CUDA toolkit shared libraries.
func ToolkitSearchDirs(cudaPath, cudaHome string) []string { return nil }

// IdentityLibraries returns the external device shared library names counted in execution identity.
func IdentityLibraries() []string { return nil }
