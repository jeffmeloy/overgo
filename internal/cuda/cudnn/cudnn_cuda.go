package cudnn

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"unsafe"

	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/dynlib"
	"overgo/internal/dataroot"
	"overgo/internal/devicelibraries"
	"overgo/internal/envsetting"
)

// load finds the library and resolves bindings in it. On a search path the
// library finds its own parts. In a directory no search path holds it is
// loaded whole (loadWhole): under CUDA_PATH, then in the directory of
// libraries beside overgo's data (dataroot Roots.Libraries). A machine that
// holds it in none of these returns ErrAbsent with each place's failure.
func load(bindings []cublas.Binding) (*dynlib.Library, error) {
	names := devicelibraries.CuDNNNames()
	parts := devicelibraries.CuDNNParts()
	if len(names) == 0 {
		return nil, ErrAbsent
	}
	if len(parts) == 0 {
		if dll, err := cublas.LoadAny(names, bindings); err == nil {
			return dll, nil
		}
		failed := ErrAbsent
		if roots, err := dataroot.Resolve(); err == nil {
			libDir := roots.Libraries()
			for _, name := range names {
				if dll, loadErr := cublas.Load(filepath.Join(libDir, name), bindings); loadErr == nil {
					return dll, nil
				} else {
					failed = errors.Join(failed, loadErr)
				}
			}
		}
		return nil, failed
	}
	if searched, err := dynlib.Open(names[0]); err == nil {
		dll, err := cublas.Load(names[0], bindings)
		return dll, errors.Join(err, searched.Close())
	}
	directories := devicelibraries.ToolkitSearchDirs(envsetting.Result("CUDA_PATH"), envsetting.Result("CUDA_HOME"))
	if roots, err := dataroot.Resolve(); err == nil {
		directories = append(directories, roots.Libraries())
	}
	failed := ErrAbsent
	for _, directory := range directories {
		dll, err := loadWhole(directory, names[0], parts, bindings)
		if err == nil {
			return dll, nil
		}
		failed = errors.Join(failed, err)
	}
	return nil, failed
}

// loadWhole loads the library from a directory that holds all its files, each
// by its full path, the parts first and the file a process asks for last.
// The library asks for a part by a bare name when it first needs it, and
// stops the process when no search path holds it; a part already loaded is
// the one it is given. So a directory with a file missing is refused before
// anything is loaded from it. The parts stay loaded for the life of the
// process, as the library keeps them.
func loadWhole(directory, primary string, parts []string, bindings []cublas.Binding) (*dynlib.Library, error) {
	for _, file := range append([]string{primary}, parts...) {
		if _, err := os.Stat(filepath.Join(directory, file)); err != nil {
			return nil, err
		}
	}
	for _, part := range parts {
		if _, err := dynlib.OpenGlobal(filepath.Join(directory, part)); err != nil {
			return nil, err
		}
	}
	return cublas.Load(filepath.Join(directory, primary), bindings)
}

// Library is the dynamically loaded cuDNN library and one context of it.
type Library struct {
	dll    *dynlib.Library
	handle uintptr

	create             *dynlib.Proc
	destroy            *dynlib.Proc
	setStream          *dynlib.Proc
	createTensor       *dynlib.Proc
	setTensor          *dynlib.Proc
	destroyTensor      *dynlib.Proc
	createFilter       *dynlib.Proc
	setFilter          *dynlib.Proc
	destroyFilter      *dynlib.Proc
	createConvolution  *dynlib.Proc
	setConvolution     *dynlib.Proc
	setMathType        *dynlib.Proc
	destroyConvolution *dynlib.Proc
	workspaceSize      *dynlib.Proc
	forward            *dynlib.Proc
	version            *dynlib.Proc
}

// Open loads cuDNN where it is found (load) and makes a context in the
// calling thread's device context, which computes on stream. On a machine
// that has no cuDNN, or has a part of it only, it returns ErrAbsent with the
// loader's errors.
func Open(stream driver.Stream) (lib *Library, err error) {
	lib = &Library{}
	bindings := []cublas.Binding{
		{Name: "cudnnCreate", Proc: &lib.create},
		{Name: "cudnnDestroy", Proc: &lib.destroy},
		{Name: "cudnnSetStream", Proc: &lib.setStream},
		{Name: "cudnnCreateTensorDescriptor", Proc: &lib.createTensor},
		{Name: "cudnnSetTensorNdDescriptorEx", Proc: &lib.setTensor},
		{Name: "cudnnDestroyTensorDescriptor", Proc: &lib.destroyTensor},
		{Name: "cudnnCreateFilterDescriptor", Proc: &lib.createFilter},
		{Name: "cudnnSetFilterNdDescriptor", Proc: &lib.setFilter},
		{Name: "cudnnDestroyFilterDescriptor", Proc: &lib.destroyFilter},
		{Name: "cudnnCreateConvolutionDescriptor", Proc: &lib.createConvolution},
		{Name: "cudnnSetConvolutionNdDescriptor", Proc: &lib.setConvolution},
		{Name: "cudnnSetConvolutionMathType", Proc: &lib.setMathType},
		{Name: "cudnnDestroyConvolutionDescriptor", Proc: &lib.destroyConvolution},
		{Name: "cudnnGetConvolutionForwardWorkspaceSize", Proc: &lib.workspaceSize},
		{Name: "cudnnConvolutionForward", Proc: &lib.forward},
		{Name: "cudnnGetVersion", Proc: &lib.version},
	}
	if lib.dll, err = load(bindings); err != nil {
		return nil, err
	}
	// The build the process loaded is the one its convolutions run on: the library's own answer names it.
	devicelibraries.LoadedCuDNN(int(lib.version.Call()))
	var pinned runtime.Pinner
	pinned.Pin(lib)
	defer pinned.Unpin()
	status := lib.create.Call(uintptr(unsafe.Pointer(&lib.handle)))
	if err = result("cudnnCreate", status); err == nil {
		status = lib.setStream.Call(lib.handle, uintptr(stream))
		err = result("cudnnSetStream", status)
	}
	if err != nil {
		return nil, errors.Join(err, lib.Close())
	}
	return lib, nil
}

// Close destroys the context and releases the library.
func (l *Library) Close() error {
	if l == nil || l.dll == nil {
		return nil
	}
	var failed error
	if l.handle != 0 {
		status := l.destroy.Call(l.handle)
		failed, l.handle = result("cudnnDestroy", status), 0
	}
	failed = errors.Join(failed, l.dll.Close())
	l.dll = nil
	return failed
}

// Convolution is a planned forward convolution: the descriptors of its input,
// filter and output, and the bytes of workspace its algorithm needs.
type Convolution struct {
	input, filter, output, convolution uintptr
	Workspace                          uint64
	algorithm                          uintptr
}

// Plan describes the convolution of shape to the library, its tensors and its
// filter of the type data with channels before extents and its sums kept in
// the type compute, and asks what workspace it needs. The library refuses a
// shape or a pair of types it does not convolve.
func (l *Library) Plan(shape Shape, data, compute DataType) (plan Convolution, err error) {
	mathType := uintptr(tensorMathAllowConversion)
	if data == DataF32 && compute == DataF32 {
		mathType = fmaMath
	}
	return l.plan(shape, data, compute, false, mathType, implicitPrecomputedGEMM)
}

// PlanSpatialWinograd describes deterministic F32 spatial Winograd convolution.
// FMA math forbids TF32 conversion and matches native full-precision decoders.
func (l *Library) PlanSpatialWinograd(shape Shape) (Convolution, error) {
	if shape.Frames != 1 || shape.Kernel[overFrames] != 1 || shape.Stride[overFrames] != 1 || shape.Pad[overFrames] != 0 {
		return Convolution{}, errors.New("cudnn: spatial convolution must have one frame and no temporal padding")
	}
	return l.plan(shape, DataF32, DataF32, true, fmaMath, winograd)
}

func (l *Library) plan(shape Shape, data, compute DataType, spatial bool, mathType, algorithm uintptr) (plan Convolution, err error) {
	if !shape.valid() {
		return Convolution{}, errors.New("cudnn: a convolution needs positive channels, extents, kernel and strides")
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, l.Release(plan))
			plan = Convolution{}
		}
	}()
	frames, height, width := shape.output()
	rank, axes := dimensions, extents
	if spatial {
		rank--
		axes--
	}
	plan.algorithm = algorithm
	tensor := func(operation string, channels, frames, height, width int) (uintptr, error) {
		var descriptor uintptr
		dims := [dimensions]int32{1, int32(channels), int32(frames), int32(height), int32(width)}
		if spatial {
			dims = [dimensions]int32{1, int32(channels), int32(height), int32(width)}
		}
		var pinned runtime.Pinner
		pinned.Pin(&descriptor)
		pinned.Pin(&dims)
		defer pinned.Unpin()
		status := l.createTensor.Call(uintptr(unsafe.Pointer(&descriptor)))
		if err := result("cudnnCreateTensorDescriptor", status); err != nil {
			return 0, err
		}
		status = l.setTensor.Call(descriptor, channelsFirst, uintptr(data), uintptr(rank), uintptr(unsafe.Pointer(&dims)))
		return descriptor, result(operation, status)
	}
	if plan.input, err = tensor("cudnnSetTensorNdDescriptorEx input", shape.In, shape.Frames, shape.Height, shape.Width); err != nil {
		return plan, err
	}
	if plan.output, err = tensor("cudnnSetTensorNdDescriptorEx output", shape.Out, frames, height, width); err != nil {
		return plan, err
	}
	filter := [dimensions]int32{int32(shape.Out), int32(shape.In), int32(shape.Kernel[overFrames]), int32(shape.Kernel[overRows]), int32(shape.Kernel[overColumns])}
	if spatial {
		filter = [dimensions]int32{int32(shape.Out), int32(shape.In), int32(shape.Kernel[overRows]), int32(shape.Kernel[overColumns])}
	}
	var pad, stride, dilation [extents]int32
	for at := range axes {
		source := at
		if spatial {
			source++
		}
		pad[at], stride[at], dilation[at] = int32(shape.Pad[source]), int32(shape.Stride[source]), 1
	}
	var pinned runtime.Pinner
	pinned.Pin(&plan)
	pinned.Pin(&filter)
	pinned.Pin(&pad)
	pinned.Pin(&stride)
	pinned.Pin(&dilation)
	defer pinned.Unpin()
	status := l.createFilter.Call(uintptr(unsafe.Pointer(&plan.filter)))
	if err = result("cudnnCreateFilterDescriptor", status); err != nil {
		return plan, err
	}
	status = l.setFilter.Call(plan.filter, uintptr(data), channelsFirst, uintptr(rank), uintptr(unsafe.Pointer(&filter)))
	if err = result("cudnnSetFilterNdDescriptor", status); err != nil {
		return plan, err
	}
	status = l.createConvolution.Call(uintptr(unsafe.Pointer(&plan.convolution)))
	if err = result("cudnnCreateConvolutionDescriptor", status); err != nil {
		return plan, err
	}
	status = l.setConvolution.Call(plan.convolution, uintptr(axes),
		uintptr(unsafe.Pointer(&pad)), uintptr(unsafe.Pointer(&stride)), uintptr(unsafe.Pointer(&dilation)), crossCorrelation, uintptr(compute))
	if err = result("cudnnSetConvolutionNdDescriptor", status); err != nil {
		return plan, err
	}
	status = l.setMathType.Call(plan.convolution, mathType)
	if err = result("cudnnSetConvolutionMathType", status); err != nil {
		return plan, err
	}
	status = l.workspaceSize.Call(l.handle, plan.input, plan.filter, plan.convolution, plan.output, algorithm, uintptr(unsafe.Pointer(&plan.Workspace)))
	return plan, result("cudnnGetConvolutionForwardWorkspaceSize", status)
}

// Release destroys a plan's descriptors.
func (l *Library) Release(plan Convolution) error {
	var failed error
	for _, descriptor := range []struct {
		handle  uintptr
		destroy *dynlib.Proc
		name    string
	}{
		{plan.input, l.destroyTensor, "cudnnDestroyTensorDescriptor"}, {plan.output, l.destroyTensor, "cudnnDestroyTensorDescriptor"},
		{plan.filter, l.destroyFilter, "cudnnDestroyFilterDescriptor"}, {plan.convolution, l.destroyConvolution, "cudnnDestroyConvolutionDescriptor"},
	} {
		if descriptor.handle != 0 {
			status := descriptor.destroy.Call(descriptor.handle)
			failed = errors.Join(failed, result(descriptor.name, status))
		}
	}
	return failed
}

// Forward writes the planned convolution of input by filter to output.
// workspace holds at least the plan's Workspace bytes when that is not zero.
func (l *Library) Forward(plan Convolution, input, filter, workspace, output driver.DevicePtr) error {
	one, zero := float32(1), float32(0)
	var pinned runtime.Pinner
	pinned.Pin(&one)
	pinned.Pin(&zero)
	defer pinned.Unpin()
	status := l.forward.Call(l.handle, uintptr(unsafe.Pointer(&one)), plan.input, uintptr(input), plan.filter, uintptr(filter),
		plan.convolution, plan.algorithm, uintptr(workspace), uintptr(plan.Workspace), uintptr(unsafe.Pointer(&zero)), plan.output, uintptr(output))
	return result("cudnnConvolutionForward", status)
}
