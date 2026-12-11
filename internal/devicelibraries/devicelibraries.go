// Package devicelibraries names the device libraries a process's device work runs on: the GPU driver, the CUDA version
// its library serves, and for each card a context is made on, the numeric environment of the cuBLASLt build the process
// loaded. internal/cuda/driver records a card where it makes a context there, and internal/cuda/cublas the cuBLASLt
// build where it loads one, each read from the library the process loaded; a run's environment names what they
// recorded (runrecord.CurrentEnvironment), so a reading taken after a driver or library change is another environment's
// and never the earlier readings' repeat (environment-names-libraries).
package devicelibraries

import (
	"cmp"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
)

// NumericEnvironment is the numeric environment within which NVIDIA guarantees bit-identical cuBLASLt results: the
// loaded cuBLASLt build (cublasLtGetVersion), the GPU's compute architecture and its SM count. An exact output pin
// holds on one such environment, and a GPU test's pins and MOSS's upstream goldens are keyed by it (Key).
type NumericEnvironment struct {
	CuBLASLtVersion int    `json:"cublaslt_version"`
	GPUArch         string `json:"gpu_arch"`
	SMCount         int    `json:"sm_count"`
}

// Numeric is the numeric environment of cuBLASLt build cuBLASLt on a card of compute capability major.minor with sms
// multiprocessors: the one spelling of a card's architecture, sm_89 for 8.9.
func Numeric(cuBLASLt, major, minor, sms int) NumericEnvironment {
	return NumericEnvironment{CuBLASLtVersion: cuBLASLt, GPUArch: fmt.Sprintf("sm_%d%d", major, minor), SMCount: sms}
}

// Key is the environment's name in a pin record and a golden registry, for example cublaslt-130800-sm89-114sm.
func (e NumericEnvironment) Key() string {
	return fmt.Sprintf("cublaslt-%d-%s-%dsm", e.CuBLASLtVersion, strings.ReplaceAll(e.GPUArch, "_", ""), e.SMCount)
}

// Libraries are the device libraries a process's device work ran on (Loaded).
type Libraries struct {
	// Driver is the GPU driver's report of itself (DriverReport). The driver library a process loads must match the
	// kernel module that reports it, or the driver does not initialize, so it names the driver the work ran on.
	Driver string `json:"driver"`
	// CUDA is the CUDA version the loaded driver library serves (cuDriverGetVersion), 13040 for 13.4.
	CUDA int `json:"cuda"`
	// Numeric is the numeric environment of each card the work ran on, ordered by Key.
	Numeric []NumericEnvironment `json:"numeric"`
}

// IsZero reports whether the libraries are none, as a process that made no context on a card names: a record leaves
// them out (omitzero), so its identity is the one it had before records named libraries.
func (l Libraries) IsZero() bool { return l.Driver == "" && l.CUDA == 0 && len(l.Numeric) == 0 }

// Valid reports whether the libraries are none, or name a CUDA version and each card's environment once, in Key order,
// in text a record can hold.
func (l Libraries) Valid() bool {
	if l.IsZero() {
		return true
	}
	if l.CUDA <= 0 || len(l.Numeric) == 0 || strings.ContainsAny(l.Driver, "\x00\r\n") {
		return false
	}
	for index, numeric := range l.Numeric {
		if numeric.CuBLASLtVersion < 0 || numeric.SMCount <= 0 || numeric.GPUArch == "" || strings.ContainsAny(numeric.GPUArch, "\x00\r\n") ||
			index > 0 && l.Numeric[index-1].Key() >= numeric.Key() {
			return false
		}
	}
	return true
}

// driverReport is where the GPU driver reports its version on Linux.
const driverReport = "/proc/driver/nvidia/version"

// DriverReport is the GPU driver's own report of its version, the first line of driverReport, for example "NVRM
// version: NVIDIA UNIX Open Kernel Module for x86_64  615.78.08  Release Build  (root@linux)"; empty where the machine
// has no NVIDIA driver loaded.
func DriverReport() string {
	if version, err := os.ReadFile(driverReport); err == nil {
		first, _, _ := strings.Cut(string(version), "\n")
		return strings.TrimSpace(first)
	}
	return ""
}

// Card is a card a process made a context on, read where it made it: the driver it made it through, the CUDA version
// that driver's library serves, and the card's compute capability and multiprocessor count.
type Card struct {
	Driver                   string
	CUDA                     int
	Major, Minor, Processors int
}

// process is what this process's device work has run on so far: the driver its newest context was made through and
// the CUDA version that driver's library serves, the shape of each card it made a context on, and the cuBLASLt build it
// loaded. Its device libraries are the process's, so the record is too.
type process struct {
	mu       sync.Mutex
	driver   string
	cuda     int
	shapes   []shape
	cuBLASLt int
	// loading counts the loads begun in the background (Loading) that have not ended.
	loading sync.WaitGroup
}

// shape is a card's compute capability and multiprocessor count.
type shape struct{ major, minor, processors int }

// ran is this process's record.
var ran process

// RanOn records that the process made a context on card. A process loads one driver library, so the newest context's
// driver is the process's.
func RanOn(card Card) { ran.ranOn(card) }

func (p *process) ranOn(card Card) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.driver, p.cuda = card.Driver, card.CUDA
	if made := (shape{card.Major, card.Minor, card.Processors}); !slices.Contains(p.shapes, made) {
		p.shapes = append(p.shapes, made)
	}
}

// LoadedCuBLASLt records the version of the cuBLASLt build the process loaded, as the library answers it
// (cublasLtGetVersion). A process loads one: each open of it by the same names finds the one already loaded.
func LoadedCuBLASLt(version int) { ran.loadedCuBLASLt(version) }

func (p *process) loadedCuBLASLt(version int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.cuBLASLt = version
}

// Loading marks a load of a device library the process began in the background, and done ends it. Loaded waits for
// every load begun, so what a run's environment names does not depend on whether such a load had finished when it was
// named.
func Loading() (done func()) {
	ran.loading.Add(1)
	return ran.loading.Done
}

// Loaded is what the process's device work has run on so far: none where it made no context on a card, whatever it
// loaded, since no result of its depends on a library then.
func Loaded() Libraries { return ran.loaded() }

func (p *process) loaded() Libraries {
	p.loading.Wait()
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.shapes) == 0 {
		return Libraries{}
	}
	libraries := Libraries{Driver: p.driver, CUDA: p.cuda}
	for _, card := range p.shapes {
		libraries.Numeric = append(libraries.Numeric, Numeric(p.cuBLASLt, card.major, card.minor, card.processors))
	}
	slices.SortFunc(libraries.Numeric, func(a, b NumericEnvironment) int { return cmp.Compare(a.Key(), b.Key()) })
	return libraries
}
