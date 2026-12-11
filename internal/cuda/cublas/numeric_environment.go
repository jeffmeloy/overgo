package cublas

import (
	"fmt"

	"overgo/internal/cuda/driver"
	"overgo/internal/devicelibraries"
)

// DetectNumericEnvironment reads the numeric environment (devicelibraries.NumericEnvironment) of device deviceIndex:
// the cuBLASLt build this process loads and the device's compute capability and SM count.
func DetectNumericEnvironment(deviceIndex int) (devicelibraries.NumericEnvironment, error) {
	drv, err := driver.Open()
	if err != nil {
		return devicelibraries.NumericEnvironment{}, fmt.Errorf("detect numeric environment: open CUDA driver: %w", err)
	}
	if err := drv.Init(); err != nil {
		return devicelibraries.NumericEnvironment{}, fmt.Errorf("detect numeric environment: init CUDA driver: %w", err)
	}
	info, err := drv.DeviceInfo(deviceIndex)
	if err != nil {
		return devicelibraries.NumericEnvironment{}, fmt.Errorf("detect numeric environment: device %d info: %w", deviceIndex, err)
	}
	blas, err := Open()
	if err != nil {
		return devicelibraries.NumericEnvironment{}, fmt.Errorf("detect numeric environment: open cuBLAS: %w", err)
	}
	version := blas.LtVersion()
	if err := blas.Close(); err != nil {
		return devicelibraries.NumericEnvironment{}, fmt.Errorf("detect numeric environment: close cuBLAS: %w", err)
	}
	if version <= 0 {
		return devicelibraries.NumericEnvironment{}, fmt.Errorf("detect numeric environment: cublasLtGetVersion returned %d", version)
	}
	return devicelibraries.Numeric(version, info.ComputeCapabilityMajor, info.ComputeCapabilityMinor, info.MultiprocessorCount), nil
}
