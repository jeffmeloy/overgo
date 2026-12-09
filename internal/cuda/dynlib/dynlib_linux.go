//go:build linux

// Package dynlib loads native shared libraries and invokes integer/pointer C
// entry points across Windows (syscall.DLL, cgo-free) and Linux (dlopen/dlsym).
package dynlib

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void *overgo_dlopen(const char *path, int global, char **err_out) {
	int flags = RTLD_NOW | (global ? RTLD_GLOBAL : RTLD_LOCAL);
	dlerror();
	void *h = dlopen(path, flags);
	if (!h && err_out) {
		const char *e = dlerror();
		*err_out = e ? strdup(e) : strdup("dlopen failed");
	}
	return h;
}

static void *overgo_dlsym(void *handle, const char *name, char **err_out) {
	dlerror();
	void *sym = dlsym(handle, name);
	const char *e = dlerror();
	if (e != NULL) {
		if (err_out) {
			*err_out = strdup(e);
		}
		return NULL;
	}
	return sym;
}

static int overgo_dlclose(void *handle, char **err_out) {
	dlerror();
	int rc = dlclose(handle);
	if (rc != 0 && err_out) {
		const char *e = dlerror();
		*err_out = e ? strdup(e) : strdup("dlclose failed");
	}
	return rc;
}

static size_t overgo_copy_cstring(uintptr_t ptr, char *dst, size_t limit) {
	if (ptr == 0 || limit == 0) {
		return 0;
	}
	const char *src = (const char *)ptr;
	size_t n = strnlen(src, limit);
	if (n > 0) {
		memcpy(dst, src, n);
	}
	return n;
}

typedef uintptr_t (*fn0)(void);
typedef uintptr_t (*fn1)(uintptr_t);
typedef uintptr_t (*fn2)(uintptr_t, uintptr_t);
typedef uintptr_t (*fn3)(uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn4)(uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn5)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn6)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn7)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn8)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn9)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn10)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn11)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn12)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn13)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn14)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn15)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn16)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn17)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn18)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn19)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
typedef uintptr_t (*fn20)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);

static uintptr_t overgo_call(void *fn, int n, const uintptr_t *a) {
	switch (n) {
	case 0: return ((fn0)fn)();
	case 1: return ((fn1)fn)(a[0]);
	case 2: return ((fn2)fn)(a[0], a[1]);
	case 3: return ((fn3)fn)(a[0], a[1], a[2]);
	case 4: return ((fn4)fn)(a[0], a[1], a[2], a[3]);
	case 5: return ((fn5)fn)(a[0], a[1], a[2], a[3], a[4]);
	case 6: return ((fn6)fn)(a[0], a[1], a[2], a[3], a[4], a[5]);
	case 7: return ((fn7)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
	case 8: return ((fn8)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
	case 9: return ((fn9)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
	case 10: return ((fn10)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9]);
	case 11: return ((fn11)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10]);
	case 12: return ((fn12)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11]);
	case 13: return ((fn13)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12]);
	case 14: return ((fn14)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13]);
	case 15: return ((fn15)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14]);
	case 16: return ((fn16)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]);
	case 17: return ((fn17)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16]);
	case 18: return ((fn18)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17]);
	case 19: return ((fn19)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18]);
	case 20: return ((fn20)fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19]);
	default: return 0;
	}
}

// overgo_call_float calls fn with up to six integer arguments and one float. The System V AMD64 convention gives the
// integer arguments their registers in order and the float the first vector register, wherever it stands among them,
// so the integer arguments are passed in their own order and the float apart.
typedef uintptr_t (*ff0)(float);
typedef uintptr_t (*ff1)(uintptr_t, float);
typedef uintptr_t (*ff2)(uintptr_t, uintptr_t, float);
typedef uintptr_t (*ff3)(uintptr_t, uintptr_t, uintptr_t, float);
typedef uintptr_t (*ff4)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, float);
typedef uintptr_t (*ff5)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, float);
typedef uintptr_t (*ff6)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, float);

static uintptr_t overgo_call_float(void *fn, int n, const uintptr_t *a, float f) {
	switch (n) {
	case 0: return ((ff0)fn)(f);
	case 1: return ((ff1)fn)(a[0], f);
	case 2: return ((ff2)fn)(a[0], a[1], f);
	case 3: return ((ff3)fn)(a[0], a[1], a[2], f);
	case 4: return ((ff4)fn)(a[0], a[1], a[2], a[3], f);
	case 5: return ((ff5)fn)(a[0], a[1], a[2], a[3], a[4], f);
	case 6: return ((ff6)fn)(a[0], a[1], a[2], a[3], a[4], a[5], f);
	default: return 0;
	}
}
*/
import "C"

import (
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"unsafe"
)

// Library is a dynamically loaded shared library handle.
type Library struct {
	handle unsafe.Pointer
}

// Proc is a resolved symbol inside a Library.
type Proc struct {
	Name string
	fn   unsafe.Pointer
}

// Open loads a shared library with RTLD_NOW | RTLD_LOCAL.
func Open(path string) (*Library, error) {
	return open(path, 0)
}

// OpenGlobal loads a shared library with RTLD_NOW | RTLD_GLOBAL so its symbols
// are visible to subsequently loaded libraries.
func OpenGlobal(path string) (*Library, error) {
	return open(path, 1)
}

func open(path string, global C.int) (*Library, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var cErr *C.char
	handle := C.overgo_dlopen(cPath, global, &cErr)
	if handle == nil {
		msg := "dlopen failed"
		if cErr != nil {
			msg = C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
		}
		return nil, errors.New(msg)
	}
	return &Library{handle: handle}, nil
}

// Close releases the library handle.
func (l *Library) Close() error {
	if l == nil || l.handle == nil {
		return nil
	}
	var cErr *C.char
	rc := C.overgo_dlclose(l.handle, &cErr)
	l.handle = nil
	if rc != 0 {
		msg := "dlclose failed"
		if cErr != nil {
			msg = C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
		}
		return errors.New(msg)
	}
	return nil
}

// Find resolves an exported symbol name.
func (l *Library) Find(name string) (*Proc, error) {
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	var cErr *C.char
	sym := C.overgo_dlsym(l.handle, cName, &cErr)
	if cErr != nil {
		msg := C.GoString(cErr)
		C.free(unsafe.Pointer(cErr))
		return nil, errors.New(msg)
	}
	if sym == nil {
		return nil, fmt.Errorf("symbol %q resolved to NULL", name)
	}
	return &Proc{Name: name, fn: sym}, nil
}

// Call invokes the native symbol with up to 20 integer/pointer arguments and
// returns its primary integer return value.
func (p *Proc) Call(args ...uintptr) uintptr {
	if len(args) > 20 {
		panic(fmt.Sprintf("dynlib: %s called with %d arguments (max 20)", p.Name, len(args)))
	}
	var cArgs [20]C.uintptr_t
	for i, arg := range args {
		cArgs[i] = C.uintptr_t(arg)
	}
	var ptr *C.uintptr_t
	if len(args) > 0 {
		ptr = &cArgs[0]
	}
	return uintptr(C.overgo_call(p.fn, C.int(len(args)), ptr))
}

// CallFloat invokes the native symbol whose one float argument is f and whose other arguments, up to six integers or
// pointers, are args in their order, and returns its primary integer return value: NvCVImage_Transfer's scale, which
// an integer call would hand the symbol in an integer register where it reads a vector one.
func (p *Proc) CallFloat(f float32, args ...uintptr) uintptr {
	if len(args) > 6 {
		panic(fmt.Sprintf("dynlib: %s called with %d integer arguments beside a float (max 6)", p.Name, len(args)))
	}
	var cArgs [6]C.uintptr_t
	for i, arg := range args {
		cArgs[i] = C.uintptr_t(arg)
	}
	return uintptr(C.overgo_call_float(p.fn, C.int(len(args)), &cArgs[0], C.float(f)))
}

// BytePtrFromString returns a NUL-terminated C string pointer for s.
func BytePtrFromString(s string) (*byte, error) {
	if strings.IndexByte(s, 0) >= 0 {
		return nil, errors.New("dynlib: string contains NUL byte")
	}
	buf := make([]byte, len(s)+1)
	copy(buf, s)
	return &buf[0], nil
}

// ReadCString copies up to limit bytes of a NUL-terminated C string at pointer.
func ReadCString(pointer uintptr, limit int) string {
	if pointer == 0 || limit <= 0 {
		return ""
	}
	buf := make([]byte, limit)
	n := C.overgo_copy_cstring(C.uintptr_t(pointer), (*C.char)(unsafe.Pointer(&buf[0])), C.size_t(limit))
	return string(buf[:n])
}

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
