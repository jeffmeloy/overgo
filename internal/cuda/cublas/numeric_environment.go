package cublas

import (
	"fmt"

	"overgo/internal/cuda/driver"
	"overgo/internal/devicelibraries"
)

// DetectNumericEnvironment reads the numeric environment (devicelibraries.NumericEnvironment) of device deviceIndex:
// the cuBLASLt build this process loads and the device's compute capability and SM count.
func DetectNumericEnvironment(deviceIndex int) (devicelibraries.NumericEnvironment, error) {
	libraries, err := CardLibraries(deviceIndex)
	if err != nil {
		return devicelibraries.NumericEnvironment{}, err
	}
	return libraries.Numeric[0], nil
}

// CardLibraries reads the device libraries work on device ordinal runs on (devicelibraries.Card.Libraries), without
// making a context there: the driver's report of itself, the CUDA version its library serves, and the device's numeric
// environment under the cuBLASLt build this process loads. It touches the driver and loads cuBLAS, so only work that
// will run on the card reads it, and before its card loads: what it names is what the load records (driver
// ContextCreate, Open), so a result kept or looked up under the environment named from it before the load is the one
// the load gives (libraries-everywhere/exact-verifications).
func CardLibraries(ordinal int) (devicelibraries.Libraries, error) {
	drv, err := driver.Open()
	if err != nil {
		return devicelibraries.Libraries{}, fmt.Errorf("card libraries: open CUDA driver: %w", err)
	}
	if err := drv.Init(); err != nil {
		return devicelibraries.Libraries{}, fmt.Errorf("card libraries: init CUDA driver: %w", err)
	}
	device, err := drv.Device(ordinal)
	if err != nil {
		return devicelibraries.Libraries{}, fmt.Errorf("card libraries: device %d: %w", ordinal, err)
	}
	card, err := drv.Card(device)
	if err != nil {
		return devicelibraries.Libraries{}, fmt.Errorf("card libraries: device %d: %w", ordinal, err)
	}
	blas, err := Open()
	if err != nil {
		return devicelibraries.Libraries{}, fmt.Errorf("card libraries: open cuBLAS: %w", err)
	}
	version := blas.LtVersion()
	if err := blas.Close(); err != nil {
		return devicelibraries.Libraries{}, fmt.Errorf("card libraries: close cuBLAS: %w", err)
	}
	if version <= 0 {
		return devicelibraries.Libraries{}, fmt.Errorf("card libraries: cublasLtGetVersion returned %d", version)
	}
	return card.Libraries(version), nil
}
