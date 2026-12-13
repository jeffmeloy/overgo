// Package devicelibraries names the device libraries a process's device work runs on: the GPU driver, the CUDA version
// its library serves, and for each card a context is made on, the numeric environment of the cuBLASLt build the process
// loaded. internal/cuda/driver records a card where it makes a context there, and internal/cuda/cublas the cuBLASLt
// build where it loads one, each read from the library the process loaded; a run's environment names what they
// recorded (runrecord.CurrentEnvironment), so a reading taken after a driver or library change is another environment's
// and never the earlier readings' repeat (environment-names-libraries). It also names the shared libraries a process
// looks for (DriverCandidates, CuBLASNames, ToolkitSearchDirs) and those its execution identity counts
// (IdentityLibraries): internal/cuda/dynlib loads them, and a package that only names them links no loader.
package devicelibraries

import (
	"cmp"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/pathidentity"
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
	// CuDNN is the version of the cuDNN build the work loaded (cudnnGetVersion), 91300 for 9.13.0; none where it
	// loaded none, as only a convolution loads it, so a result that ran no convolution keeps its identity when cuDNN
	// changes, and one that did is another environment's after a cuDNN upgrade (libraries-everywhere/credit-on-toolkit).
	CuDNN int `json:"cudnn,omitzero"`
}

// IsZero reports whether the libraries are none, as a process that made no context on a card names: a record leaves
// them out (omitzero), so its identity is the one it had before records named libraries.
func (l Libraries) IsZero() bool {
	return l.Driver == "" && l.CUDA == 0 && len(l.Numeric) == 0 && l.CuDNN == 0
}

// Partial reports whether the libraries name no card, or a card with no cuBLASLt build: what a process names before
// it loads the card, or once it has made a context there and loaded no cuBLASLt, as an autoencoder that convolves
// through its own kernels on a machine without cuDNN does. A reading of the card (cublas.CardLibraries) names what
// such work runs on once it loads.
func (l Libraries) Partial() bool {
	return len(l.Numeric) == 0 || slices.ContainsFunc(l.Numeric, func(numeric NumericEnvironment) bool { return numeric.CuBLASLtVersion == 0 })
}

// With is the libraries l names together with those read names, as a reading taken later than l names them: read's
// driver, CUDA version and cuDNN build where it names one and l's where it names none, and each card either names
// once, in Key order, under read's cuBLASLt build where it names one for the card. A reading of the card taken before
// its work loaded, which names the card's cuBLASLt build and no cuDNN, and the process's record after the work loaded
// cuDNN alone, which names that build and no cuBLASLt, name together what the work ran on, in whichever order they are
// taken. None leaves l as it is.
func (l Libraries) With(read Libraries) Libraries {
	if read.IsZero() {
		return l
	}
	with := Libraries{Driver: cmp.Or(read.Driver, l.Driver), CUDA: cmp.Or(read.CUDA, l.CUDA), CuDNN: cmp.Or(read.CuDNN, l.CuDNN)}
	card := func(numeric NumericEnvironment) NumericEnvironment {
		return NumericEnvironment{GPUArch: numeric.GPUArch, SMCount: numeric.SMCount}
	}
	for _, numeric := range slices.Concat(l.Numeric, read.Numeric) {
		at := slices.IndexFunc(with.Numeric, func(named NumericEnvironment) bool { return card(named) == card(numeric) })
		if at < 0 {
			with.Numeric = append(with.Numeric, numeric)
			continue
		}
		with.Numeric[at].CuBLASLtVersion = cmp.Or(numeric.CuBLASLtVersion, with.Numeric[at].CuBLASLtVersion)
	}
	slices.SortFunc(with.Numeric, func(a, b NumericEnvironment) int { return cmp.Compare(a.Key(), b.Key()) })
	return with
}

// Valid reports whether the libraries are none, or name a CUDA version and each card's environment once, in Key order,
// in text a record can hold.
func (l Libraries) Valid() bool {
	if l.IsZero() {
		return true
	}
	if l.CUDA <= 0 || len(l.Numeric) == 0 || l.CuDNN < 0 || strings.ContainsAny(l.Driver, "\x00\r\n") {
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
	// A machine with no NVIDIA driver reports none; one whose report cannot be read says why.
	version, err := os.ReadFile(driverReport)
	if errors.Is(err, fs.ErrNotExist) {
		return ""
	}
	if err != nil {
		return "unreadable: " + err.Error()
	}
	first, _, _ := strings.Cut(string(version), "\n")
	return strings.TrimSpace(first)
}

// Files describes each of libraries, the device libraries a process may load, as a change to it shows: its place, size
// and time, at every one of directories a loader may take it from, each searched once by the directory it is (on Arch
// /usr/lib64 is /usr/lib). A driver, cuBLAS or cuDNN upgrade changes what it says, and nothing is loaded to say it, so it
// is how a host process names the libraries without loading the card: the identity an answer is kept under
// (internal/inferencesurface) and the machine a test pass or a cell's measurement holds on (plan.MachineIdentity) read
// it (libraries-everywhere/credit-on-toolkit).
func Files(libraries []string, directories ...string) string {
	var facts strings.Builder
	var searched []string
	for _, directory := range directories {
		// A directory nothing holds is searched as it is spelled; one that cannot be resolved otherwise is a fact.
		if real, err := filepath.EvalSymlinks(directory); err != nil && !errors.Is(err, fs.ErrNotExist) {
			fmt.Fprintf(&facts, "directory %s unreadable: %v\n", directory, err)
		} else if err == nil {
			directory = real
		}
		if !slices.Contains(searched, directory) {
			searched = append(searched, directory)
		}
	}
	for _, library := range libraries {
		for _, directory := range searched {
			path := filepath.Join(directory, library)
			info, present, err := pathidentity.Present(path)
			if err != nil {
				fmt.Fprintf(&facts, "library %s %s unreadable: %v\n", library, path, err)
			} else if present && !info.IsDir() {
				fmt.Fprintf(&facts, "library %s %s %d %d\n", library, path, info.Size(), info.ModTime().UnixNano())
			}
		}
	}
	return facts.String()
}

// Card is a card a process made a context on, read where it made it: the driver it made it through, the CUDA version
// that driver's library serves, and the card's compute capability and multiprocessor count.
type Card struct {
	Driver                   string
	CUDA                     int
	Major, Minor, Processors int
}

// Libraries are the libraries work on the card alone runs on under the cuBLASLt build cuBLASLt: what Loaded names once
// a process has made a context on the card and loaded that build, so a run named before its card loads, from a reading
// of the card that makes no context (cublas.CardLibraries), names what its load records.
func (card Card) Libraries(cuBLASLt int) Libraries {
	return onCards(card.Driver, card.CUDA, cuBLASLt, 0, []shape{{card.Major, card.Minor, card.Processors}})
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
	cuDNN    int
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
func LoadedCuBLASLt(version int) { ran.loadedBuild(&ran.cuBLASLt, version) }

// LoadedCuDNN records the version of the cuDNN build the process loaded, as the library answers it (cudnnGetVersion).
// A process loads one: each open of it by the same names finds the one already loaded.
func LoadedCuDNN(version int) { ran.loadedBuild(&ran.cuDNN, version) }

// loadedBuild records version as the build of a library the process loaded, held in build, one of the record's.
func (p *process) loadedBuild(build *int, version int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	*build = version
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
	return onCards(p.driver, p.cuda, p.cuBLASLt, p.cuDNN, p.shapes)
}

// onCards is what work through driver, whose library serves CUDA version cuda, runs on over cards of shapes under the
// cuBLASLt build cuBLASLt and the cuDNN build cuDNN: none where it ran on no card, whatever it loaded, since no result of
// its depends on a library then.
func onCards(driver string, cuda, cuBLASLt, cuDNN int, shapes []shape) Libraries {
	if len(shapes) == 0 {
		return Libraries{}
	}
	libraries := Libraries{Driver: driver, CUDA: cuda, CuDNN: cuDNN}
	for _, card := range shapes {
		libraries.Numeric = append(libraries.Numeric, Numeric(cuBLASLt, card.major, card.minor, card.processors))
	}
	slices.SortFunc(libraries.Numeric, func(a, b NumericEnvironment) int { return cmp.Compare(a.Key(), b.Key()) })
	return libraries
}
