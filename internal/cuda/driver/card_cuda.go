package driver

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"overgo/internal/cuda/dynlib"
	"overgo/internal/devicelibraries"
	"overgo/internal/devicestats"
)

const (
	// nvmlTemperatureGPU is NVML_TEMPERATURE_GPU, the card's die sensor.
	nvmlTemperatureGPU = 0
	// nvmlPCIeReceived is NVML_PCIE_UTIL_RX_BYTES, the bytes the card receives over its link.
	nvmlPCIeReceived = 1
	// wattsPerMilliwatt scales NVML's power readings, which are milliwatts.
	wattsPerMilliwatt = 1e-3
	// bytesPerNVMLKilobyte scales NVML's PCIe throughput, which it reports in KB/s of 1024 bytes.
	bytesPerNVMLKilobyte = 1024
)

// cardQuery is one NVML query of a card: the function takes the card's
// handle, the arguments named here, and the address it answers through;
// scale turns the answer's first word into the reading's unit.
type cardQuery struct {
	reading, function string
	arguments         []uintptr
	scale             float64
}

var cardQueries = []cardQuery{
	{"utilization_percent", "nvmlDeviceGetUtilizationRates", nil, 1},
	{"temperature_celsius", "nvmlDeviceGetTemperature", []uintptr{nvmlTemperatureGPU}, 1},
	{"power_watts", "nvmlDeviceGetPowerUsage", nil, wattsPerMilliwatt},
	{"power_limit_watts", "nvmlDeviceGetEnforcedPowerLimit", nil, wattsPerMilliwatt},
	{"pcie_generation", "nvmlDeviceGetCurrPcieLinkGeneration", nil, 1},
	{"pcie_width", "nvmlDeviceGetCurrPcieLinkWidth", nil, 1},
	// The card samples its link for 20 ms to answer.
	{"pcie_received_bytes_per_second", "nvmlDeviceGetPcieThroughput", []uintptr{nvmlPCIeReceived}, bytesPerNVMLKilobyte},
}

// nvml is the NVIDIA Management Library the display driver installs beside
// libcuda.so.1, started once for the process's life; nil when it is absent or
// does not start, and why when it lacks the function that starts it.
var nvml = sync.OnceValues(func() (*dynlib.Library, error) {
	var dll *dynlib.Library
	unopened := errNVMLAbsent
	for _, candidate := range devicelibraries.NVMLCandidates() {
		loaded, err := dynlib.Open(candidate)
		if err == nil {
			dll = loaded
			break
		}
		unopened = errors.Join(unopened, err)
	}
	if dll == nil {
		return nil, unopened
	}
	started, err := nvmlCall(dll, "nvmlInit_v2")
	if err != nil {
		return nil, errors.Join(err, dll.Close())
	}
	if !started {
		return nil, dll.Close()
	}
	return dll, nil
})

// errNVMLAbsent is nvml's answer where no candidate of the library opens: the display driver installed none, and a card's
// load, which is optional, is read from nothing.
var errNVMLAbsent = errors.New("driver: NVML is absent")

// nvmlCall reports whether an NVML function answered NVML_SUCCESS, and why it cannot be called: the library holds no
// such function.
func nvmlCall(dll *dynlib.Library, function string, arguments ...uintptr) (bool, error) {
	proc, err := dll.Find(function)
	if err != nil {
		return false, fmt.Errorf("driver: NVML's %s: %w", function, err)
	}
	result := proc.Call(arguments...)
	return result == 0, nil
}

// CardReadings reads the live load of the card uuid names (as DeviceUUID
// answers it) from NVML. A reading NVML refuses is left out, and none is
// read without NVML, because a card's load is optional; an NVML that lacks a
// function a reading calls is an error.
func CardReadings(uuid string) ([]devicestats.CardReading, error) {
	dll, err := nvml()
	if errors.Is(err, errNVMLAbsent) {
		return nil, nil
	}
	if err != nil || dll == nil {
		return nil, err
	}
	name, err := dynlib.BytePtrFromString(uuid)
	if err != nil {
		return nil, err
	}
	var card uintptr
	// nvmlUtilization_t, the widest answer, leads with the GPU's share.
	var answer struct{ gpu, memory uint32 }
	var pinned runtime.Pinner
	defer pinned.Unpin()
	pinned.Pin(name)
	pinned.Pin(&card)
	pinned.Pin(&answer)
	found, err := nvmlCall(dll, "nvmlDeviceGetHandleByUUID", uintptr(unsafe.Pointer(name)), uintptr(unsafe.Pointer(&card)))
	if err != nil || !found {
		return nil, err
	}
	var readings []devicestats.CardReading
	for _, query := range cardQueries {
		answered, err := nvmlCall(dll, query.function, append(append([]uintptr{card}, query.arguments...), uintptr(unsafe.Pointer(&answer)))...)
		if err != nil {
			return nil, err
		}
		if answered {
			readings = append(readings, devicestats.CardReading{Name: query.reading, Value: float64(answer.gpu) * query.scale})
		}
	}
	return readings, nil
}
