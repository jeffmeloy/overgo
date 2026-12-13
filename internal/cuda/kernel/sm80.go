package kernel

import (
	"bytes"
	_ "embed"
	"fmt"
	"strings"

	"overgo/internal/cuda/driver"
	"overgo/internal/envsetting"
)

// Ampere (compute_80 / sm_80) PTX modules for GPUs with compute capability 8.0-8.8
// (such as Google Colab A100), compiled from the same kernels/cuda sources.
//
//go:embed sm80/vector_add.ptx
var vectorAddSM80PTX []byte

//go:embed sm80/ops_f32.ptx
var opsF32SM80PTX []byte

//go:embed sm80/ops_native.ptx
var opsNativeSM80PTX []byte

//go:embed sm80/torch_cuda_randn.ptx
var torchCUDARandnSM80PTX []byte

//go:embed sm80/strata_qsa.ptx
var strataQsaSM80PTX []byte

//go:embed sm80/strata_native.ptx
var strataNativeSM80PTX []byte

// SupportsSM89 reports whether the current CUDA context's device supports
// compute capability 8.9+ (Ada Lovelace / Hopper / Blackwell, e.g. RTX 4090 D,
// L4, H100). Returns false on Ampere (sm_80 A100, sm_86 RTX 30xx) or when
// OVERGO_PTX_ARCH=sm80 forces the compute_80 compatibility path. A device
// that cannot be asked is an error, never taken for either.
func SupportsSM89(lib *driver.Library) (bool, error) {
	if strings.EqualFold(strings.TrimSpace(envsetting.Result("OVERGO_PTX_ARCH")), "sm80") {
		return false, nil
	}
	if lib == nil {
		return true, nil
	}
	device, err := lib.CurrentDevice()
	if err != nil {
		return false, fmt.Errorf("kernel: the current device: %w", err)
	}
	major, minor, err := lib.ComputeCapability(device)
	if err != nil {
		return false, fmt.Errorf("kernel: the device's compute capability: %w", err)
	}
	return major > 8 || (major == 8 && minor >= 9), nil
}

// SelectPTX returns ptx89 on sm_89+ devices and the corresponding compute_80
// PTX on Ampere (sm_80..8.8, e.g. Colab A100). Returns a clear error on
// pre-Ampere GPUs (< 8.0) whose ISA cannot run these kernels.
func SelectPTX(lib *driver.Library, ptx89 []byte) ([]byte, error) {
	sm89, err := SupportsSM89(lib)
	if err != nil {
		return nil, err
	}
	if sm89 {
		return ptx89, nil
	}
	if lib != nil && !strings.EqualFold(strings.TrimSpace(envsetting.Result("OVERGO_PTX_ARCH")), "sm80") {
		device, err := lib.CurrentDevice()
		if err != nil {
			return nil, fmt.Errorf("kernel: the current device: %w", err)
		}
		major, minor, err := lib.ComputeCapability(device)
		if err != nil {
			return nil, fmt.Errorf("kernel: the device's compute capability: %w", err)
		}
		if major < 8 {
			return nil, fmt.Errorf("CUDA device compute capability %d.%d is below Overgo's Ampere (8.0) floor; select an A100, L4, or H100 GPU", major, minor)
		}
	}
	switch {
	case samePTX(ptx89, VectorAddPTX):
		return vectorAddSM80PTX, nil
	case samePTX(ptx89, OpsF32PTX):
		return opsF32SM80PTX, nil
	case samePTX(ptx89, OpsNativePTX):
		return opsNativeSM80PTX, nil
	case samePTX(ptx89, TorchCUDARandnPTX):
		return torchCUDARandnSM80PTX, nil
	case samePTX(ptx89, StrataQsaPTX):
		return strataQsaSM80PTX, nil
	case samePTX(ptx89, StrataNativePTX):
		return strataNativeSM80PTX, nil
	default:
		return ptx89, nil
	}
}

func samePTX(a, b []byte) bool {
	if len(a) != len(b) {
		return false
	}
	if len(a) == 0 {
		return true
	}
	return &a[0] == &b[0] || bytes.Equal(a, b)
}

// LoadModule selects the appropriate PTX target for the current device
// (compute_89 on sm_89+, compute_80 on Ampere sm_80..8.8) and loads it.
func LoadModule(lib *driver.Library, ptx89 []byte) (driver.Module, error) {
	selected, err := SelectPTX(lib, ptx89)
	if err != nil {
		return 0, err
	}
	return lib.ModuleLoadData(selected)
}
