package devicelibraries

import "path/filepath"

// DriverCandidates returns the candidate shared library names for the CUDA driver.
func DriverCandidates() []string {
	return []string{
		"libcuda.so.1",
		"libcuda.so",
		"/usr/lib/libcuda.so.1",
		"/usr/lib/x86_64-linux-gnu/libcuda.so.1",
		"/usr/lib64/libcuda.so.1",
	}
}

// NVMLCandidates returns the candidate shared library names for NVML.
func NVMLCandidates() []string { return []string{"libnvidia-ml.so.1", "libnvidia-ml.so"} }

// CuBLASNames returns the candidate shared library names for cuBLAS and cuBLASLt.
func CuBLASNames() (blas, blasLt []string) {
	return []string{"libcublas.so.13", "libcublas.so.12", "libcublas.so"},
		[]string{"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"}
}

// CuDNNNames returns the candidate primary shared library names for cuDNN.
func CuDNNNames() []string { return []string{"libcudnn.so.9", "libcudnn.so"} }

// CuDNNParts returns the sidecar cuDNN library files that must be preloaded on this host.
func CuDNNParts() []string { return nil }

// ToolkitSearchDirs returns platform search directories for CUDA toolkit shared libraries.
func ToolkitSearchDirs(cudaPath, cudaHome string) []string {
	var dirs []string
	for _, base := range []string{cudaPath, cudaHome} {
		if base != "" {
			dirs = append(dirs, filepath.Join(base, "lib64"), filepath.Join(base, "lib"))
		}
	}
	return append(dirs,
		"/opt/cuda/lib64",
		"/usr/local/cuda/lib64",
		"/usr/lib/x86_64-linux-gnu",
		"/usr/lib64",
		"/usr/lib",
	)
}

// IdentityLibraries returns the external device shared library names counted in execution identity.
func IdentityLibraries() []string {
	return []string{
		"libcuda.so.1",
		"libcublas.so.13", "libcublas.so.12",
		"libcublasLt.so.13", "libcublasLt.so.12",
		"libcudnn.so.9",
	}
}
