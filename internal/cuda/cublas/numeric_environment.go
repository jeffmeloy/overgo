package cublas

import (
	"fmt"
	"strings"

	"overgo/internal/cuda/driver"
)

// NumericEnvironment is the numeric environment within which NVIDIA guarantees bit-identical cuBLASLt results: the
// loaded cuBLASLt build (cublasLtGetVersion), the GPU's compute architecture and its SM count. An exact output pin
// holds on one such environment, and a GPU test's pins and MOSS's upstream goldens are keyed by it (Key).
type NumericEnvironment struct {
	CuBLASLtVersion int    `json:"cublaslt_version"`
	GPUArch         string `json:"gpu_arch"`
	SMCount         int    `json:"sm_count"`
}

// Key is the environment's name in a pin record and a golden registry, for example cublaslt-130800-sm89-114sm.
func (e NumericEnvironment) Key() string {
	return fmt.Sprintf("cublaslt-%d-%s-%dsm", e.CuBLASLtVersion, strings.ReplaceAll(e.GPUArch, "_", ""), e.SMCount)
}

// DetectNumericEnvironment reads the numeric environment of device deviceIndex: the cuBLASLt build this process loads
// and the device's compute capability and SM count.
func DetectNumericEnvironment(deviceIndex int) (NumericEnvironment, error) {
	drv, err := driver.Open()
	if err != nil {
		return NumericEnvironment{}, fmt.Errorf("detect numeric environment: open CUDA driver: %w", err)
	}
	if err := drv.Init(); err != nil {
		return NumericEnvironment{}, fmt.Errorf("detect numeric environment: init CUDA driver: %w", err)
	}
	info, err := drv.DeviceInfo(deviceIndex)
	if err != nil {
		return NumericEnvironment{}, fmt.Errorf("detect numeric environment: device %d info: %w", deviceIndex, err)
	}
	blas, err := Open()
	if err != nil {
		return NumericEnvironment{}, fmt.Errorf("detect numeric environment: open cuBLAS: %w", err)
	}
	version := blas.LtVersion()
	if err := blas.Close(); err != nil {
		return NumericEnvironment{}, fmt.Errorf("detect numeric environment: close cuBLAS: %w", err)
	}
	if version <= 0 {
		return NumericEnvironment{}, fmt.Errorf("detect numeric environment: cublasLtGetVersion returned %d", version)
	}
	return NumericEnvironment{
		CuBLASLtVersion: version,
		GPUArch:         fmt.Sprintf("sm_%d%d", info.ComputeCapabilityMajor, info.ComputeCapabilityMinor),
		SMCount:         info.MultiprocessorCount,
	}, nil
}
