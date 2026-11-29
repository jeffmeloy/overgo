//go:build windows || linux

package cublas

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/dynlib"
	"overgo/internal/envsetting"
)

// Library: dynamically loaded cuBLAS library and the cuBLASLt entry
// points its FP8 products use (cublas64_12.dll imports cublasLt64_12.dll,
// so both are resident once cuBLAS loads).
type Library struct {
	dll   *dynlib.Library
	ltDLL *dynlib.Library

	create            *dynlib.Proc
	destroy           *dynlib.Proc
	setStream         *dynlib.Proc
	setMathMode       *dynlib.Proc
	sgemm             *dynlib.Proc
	sgemmStridedBatch *dynlib.Proc
	gemmEx            *dynlib.Proc
	lt                ltProcs
}

// workspaceConfig is the value of cuBLAS's workspace setting here. With no fixed workspace and more than one stream active,
// cuBLAS may choose another internal implementation from one call to the next, so one training step from one state ended
// in two sets of weights: 8 of 2376 steps over 18 runs, and none of 2376 under this value.
const workspaceConfig = ":4096:8"

// init fixes the workspace before anything loads a library that reads it. A value the operator set stands.
func init() {
	if envsetting.Result("CUBLAS_WORKSPACE_CONFIG") == "" {
		if err := os.Setenv("CUBLAS_WORKSPACE_CONFIG", workspaceConfig); err != nil {
			panic(err)
		}
	}
}

// preloaded holds the libraries a Preload loaded for the process's life, so the Open that later needs them maps no DLL.
var preloaded = sync.OnceFunc(func() { _, _ = Open() })

// Preload loads cuBLAS and cuBLASLt in the background, once a process, where a device executor is made: the first
// product that needs cuBLAS opens it, and loading the two DLLs there took 0.42 s of Qwen3.8 Flash Next's first prompt
// read, which the load's weight upload now covers. It needs no context and holds no device memory.
func Preload() { go preloaded() }

// Binding is one entry point of a toolkit library and where its address goes.
type Binding struct {
	Name string
	Proc **dynlib.Proc
}

func cublasNames() ([]string, []string) {
	if runtime.GOOS == "windows" {
		return []string{"cublas64_12.dll"}, []string{"cublasLt64_12.dll"}
	}
	return []string{"libcublas.so.13", "libcublas.so.12", "libcublas.so"},
		[]string{"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"}
}

func Open() (*Library, error) {
	lib := &Library{}
	primaryBindings := []Binding{
		{"cublasCreate_v2", &lib.create},
		{"cublasDestroy_v2", &lib.destroy},
		{"cublasSetStream_v2", &lib.setStream},
		{"cublasSetMathMode", &lib.setMathMode},
		{"cublasSgemm_v2", &lib.sgemm},
		{"cublasSgemmStridedBatched", &lib.sgemmStridedBatch},
		{"cublasGemmEx", &lib.gemmEx},
	}
	blasNames, ltNames := cublasNames()
	dll, err := LoadAny(blasNames, primaryBindings)
	if err != nil {
		return nil, err
	}
	lib.dll = dll
	if lib.ltDLL, err = LoadAny(ltNames, lib.lt.bindings()); err != nil {
		_ = dll.Close()
		return nil, err
	}
	return lib, nil
}

// LoadAny tries each candidate library name in order until one loads and resolves all bindings.
func LoadAny(names []string, bindings []Binding) (*dynlib.Library, error) {
	var lastErr error
	for _, name := range names {
		dll, err := Load(name, bindings)
		if err == nil {
			return dll, nil
		}
		lastErr = err
	}
	return nil, lastErr
}

// LibrarySearchDirs returns platform search directories for CUDA toolkit shared libraries.
func LibrarySearchDirs() []string {
	var dirs []string
	add := func(d string) {
		if d != "" {
			dirs = append(dirs, d)
		}
	}
	if runtime.GOOS == "windows" {
		if cudaPath := envsetting.Result("CUDA_PATH"); cudaPath != "" {
			add(filepath.Join(cudaPath, "bin"))
		}
		return dirs
	}
	for _, base := range []string{envsetting.Result("CUDA_PATH"), envsetting.Result("CUDA_HOME")} {
		if base != "" {
			add(filepath.Join(base, "lib64"))
			add(filepath.Join(base, "lib"))
		}
	}
	for _, standard := range []string{
		"/opt/cuda/lib64",
		"/usr/local/cuda/lib64",
		"/usr/lib/x86_64-linux-gnu",
		"/usr/lib64",
		"/usr/lib",
	} {
		add(standard)
	}
	return dirs
}

// Load loads a CUDA toolkit shared library from the search path or
// CUDA_PATH (and standard Linux CUDA library paths) and resolves every binding.
func Load(name string, bindings []Binding) (*dynlib.Library, error) {
	candidates := []string{name}
	if !filepath.IsAbs(name) {
		for _, dir := range LibrarySearchDirs() {
			candidates = append(candidates, filepath.Join(dir, name))
		}
	}
	var dll *dynlib.Library
	var loadErr error
	for _, candidate := range candidates {
		dll, loadErr = dynlib.OpenGlobal(candidate)
		if loadErr == nil {
			break
		}
	}
	if dll == nil {
		return nil, errors.New("load " + name + ": " + loadErr.Error())
	}
	for _, item := range bindings {
		proc, err := dll.Find(item.Name)
		if err != nil {
			_ = dll.Close()
			return nil, errors.New("resolve " + item.Name + ": " + err.Error())
		}
		*item.Proc = proc
	}
	return dll, nil
}

// GEMMEx: column-major mixed-storage GEMM.
func (l *Library) GEMMEx(
	handle Handle,
	operationA, operationB Operation,
	m, n, k int32,
	alpha float32,
	a driver.DevicePtr,
	typeA DataType,
	leadingA int32,
	b driver.DevicePtr,
	typeB DataType,
	leadingB int32,
	beta float32,
	c driver.DevicePtr,
	typeC DataType,
	leadingC int32,
	compute ComputeType,
	algorithm GemmAlgorithm,
) error {
	if m <= 0 || n <= 0 || k <= 0 {
		return errors.New("cublasGemmEx: matrix dimensions must be positive")
	}
	var pinned runtime.Pinner
	pinned.Pin(&alpha)
	pinned.Pin(&beta)
	defer pinned.Unpin()
	status := l.gemmEx.Call(
		uintptr(handle), uintptr(operationA), uintptr(operationB),
		uintptr(m), uintptr(n), uintptr(k), uintptr(unsafe.Pointer(&alpha)),
		uintptr(a), uintptr(typeA), uintptr(leadingA),
		uintptr(b), uintptr(typeB), uintptr(leadingB),
		uintptr(unsafe.Pointer(&beta)), uintptr(c), uintptr(typeC), uintptr(leadingC),
		uintptr(compute), uintptr(algorithm),
	)
	runtime.KeepAlive(alpha)
	runtime.KeepAlive(beta)
	return result("cublasGemmEx", status)
}

func (l *Library) Close() error {
	if l == nil || l.dll == nil {
		return nil
	}
	err := errors.Join(l.ltDLL.Close(), l.dll.Close())
	l.dll, l.ltDLL = nil, nil
	return err
}

func (l *Library) Create() (Handle, error) {
	var handle Handle
	var pinned runtime.Pinner
	pinned.Pin(&handle)
	defer pinned.Unpin()
	status := l.create.Call(uintptr(unsafe.Pointer(&handle)))
	if err := result("cublasCreate_v2", status); err != nil {
		return 0, err
	}
	return handle, nil
}

func (l *Library) Destroy(handle Handle) error {
	if handle == 0 {
		return nil
	}
	status := l.destroy.Call(uintptr(handle))
	return result("cublasDestroy_v2", status)
}

func (l *Library) SetStream(handle Handle, stream driver.Stream) error {
	status := l.setStream.Call(uintptr(handle), uintptr(stream))
	return result("cublasSetStream_v2", status)
}

func (l *Library) SetMathMode(handle Handle, mode MathMode) error {
	status := l.setMathMode.Call(uintptr(handle), uintptr(mode))
	return result("cublasSetMathMode", status)
}

// SGEMMStridedBatched: column-major strided-batched F32 GEMM
// C_i = alpha*op(A_i)*op(B_i) + beta*C_i; strides are in elements.
func (l *Library) SGEMMStridedBatched(
	handle Handle,
	operationA, operationB Operation,
	m, n, k int32,
	alpha float32,
	a driver.DevicePtr,
	leadingA int32,
	strideA int64,
	b driver.DevicePtr,
	leadingB int32,
	strideB int64,
	beta float32,
	c driver.DevicePtr,
	leadingC int32,
	strideC int64,
	batch int32,
) error {
	if m <= 0 || n <= 0 || k <= 0 || batch <= 0 {
		return errors.New("cublasSgemmStridedBatched: dimensions must be positive")
	}
	var pinned runtime.Pinner
	pinned.Pin(&alpha)
	pinned.Pin(&beta)
	defer pinned.Unpin()
	status := l.sgemmStridedBatch.Call(
		uintptr(handle), uintptr(operationA), uintptr(operationB),
		uintptr(m), uintptr(n), uintptr(k),
		uintptr(unsafe.Pointer(&alpha)),
		uintptr(a), uintptr(leadingA), uintptr(strideA),
		uintptr(b), uintptr(leadingB), uintptr(strideB),
		uintptr(unsafe.Pointer(&beta)),
		uintptr(c), uintptr(leadingC), uintptr(strideC),
		uintptr(batch),
	)
	runtime.KeepAlive(alpha)
	runtime.KeepAlive(beta)
	return result("cublasSgemmStridedBatched", status)
}

// SGEMM: performs column-major C = alpha*op()*op(B) + beta*C
func (l *Library) SGEMM(
	handle Handle,
	operationA Operation,
	operationB Operation,
	m, n, k int32,
	alpha float32,
	a driver.DevicePtr,
	leadingA int32,
	b driver.DevicePtr,
	leadingB int32,
	beta float32,
	c driver.DevicePtr,
	leadingC int32,
) error {
	if m <= 0 || n <= 0 || k <= 0 {
		return errors.New("cublasSgemm_v2: matrix dimensions must be positive")
	}
	var pinned runtime.Pinner
	pinned.Pin(&alpha)
	pinned.Pin(&beta)
	defer pinned.Unpin()
	status := l.sgemm.Call(
		uintptr(handle),
		uintptr(operationA),
		uintptr(operationB),
		uintptr(m),
		uintptr(n),
		uintptr(k),
		uintptr(unsafe.Pointer(&alpha)),
		uintptr(a),
		uintptr(leadingA),
		uintptr(b),
		uintptr(leadingB),
		uintptr(unsafe.Pointer(&beta)),
		uintptr(c),
		uintptr(leadingC),
	)
	runtime.KeepAlive(alpha)
	runtime.KeepAlive(beta)
	return result("cublasSgemm_v2", status)
}

func result(operation string, status uintptr) error {
	if int32(status) == 0 {
		return nil
	}
	return &StatusError{Operation: operation, Status: int32(status)}
}
