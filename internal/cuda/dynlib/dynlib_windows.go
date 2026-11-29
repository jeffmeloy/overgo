//go:build windows

// Package dynlib loads native shared libraries and invokes integer/pointer C
// entry points across Windows (syscall.DLL, cgo-free) and Linux (dlopen/dlsym).
package dynlib

import (
	"runtime"
	"syscall"
	"unsafe"
)

var (
	kernel32      = syscall.NewLazyDLL("kernel32.dll")
	lstrlenA      = kernel32.NewProc("lstrlenA")
	rtlMoveMemory = kernel32.NewProc("RtlMoveMemory")
)

// Library is a dynamically loaded shared library handle.
type Library struct {
	dll *syscall.DLL
}

// Proc is a resolved symbol inside a Library.
type Proc struct {
	Name string
	proc *syscall.Proc
}

// Open loads a shared library by name or path.
func Open(path string) (*Library, error) {
	dll, err := syscall.LoadDLL(path)
	if err != nil {
		return nil, err
	}
	return &Library{dll: dll}, nil
}

// OpenGlobal loads a shared library whose symbols should be visible to
// subsequently loaded libraries (on Windows, LoadDLL already makes the module
// visible to the process).
func OpenGlobal(path string) (*Library, error) {
	return Open(path)
}

// Close releases the library handle.
func (l *Library) Close() error {
	if l == nil || l.dll == nil {
		return nil
	}
	err := l.dll.Release()
	l.dll = nil
	return err
}

// Find resolves an exported symbol name.
func (l *Library) Find(name string) (*Proc, error) {
	proc, err := l.dll.FindProc(name)
	if err != nil {
		return nil, err
	}
	return &Proc{Name: name, proc: proc}, nil
}

// Call invokes the native symbol with up to 20 integer/pointer arguments and
// returns its primary integer return value.
func (p *Proc) Call(args ...uintptr) uintptr {
	r1, _, _ := p.proc.Call(args...)
	return r1
}

// BytePtrFromString returns a NUL-terminated C string pointer for s.
func BytePtrFromString(s string) (*byte, error) {
	return syscall.BytePtrFromString(s)
}

// ReadCString copies up to limit bytes of a NUL-terminated C string at pointer
// without converting pointer into a Go pointer.
func ReadCString(pointer uintptr, limit int) string {
	if pointer == 0 || limit <= 0 {
		return ""
	}
	length, _, _ := lstrlenA.Call(pointer)
	length = min(length, uintptr(limit))
	if length == 0 {
		return ""
	}
	data := make([]byte, length)
	var pinned runtime.Pinner
	pinned.Pin(&data[0])
	defer pinned.Unpin()
	_, _, _ = rtlMoveMemory.Call(
		uintptr(unsafe.Pointer(&data[0])),
		pointer,
		length,
	)
	runtime.KeepAlive(data)
	return string(data)
}
