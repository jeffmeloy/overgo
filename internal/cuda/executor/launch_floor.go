package executor

import (
	"errors"
	"fmt"
	"math"

	"overgo/internal/checked"
	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/processmeasure"
	"overgo/internal/tensor/dtype"
)

// productWork takes the dimensions and storage of the submitted product.
// A graph node can split into several calls of different shapes and types.
func productWork(rows, columns, inner, stride uint32, input, output dtype.Type) processmeasure.LaunchWork {
	return processmeasure.LaunchWork{Rows: rows, Columns: columns, Inner: inner, Stride: stride,
		DType: input.String(), Output: output.String()}
}

var floorOperand = map[cublas.DataType]dtype.Type{
	cublas.DataF16: dtype.F16, cublas.DataBF16: dtype.BF16, cublas.DataF32: dtype.F32,
}

// kernelWork reads the launch ABI only for kernels whose traffic or product
// is known. A flat kernel sees its element count, even in a fused operation.
// Bytes counts each logical input and output once, independent of cache hits.
func kernelWork(id kernelFunctionID, args []any) processmeasure.LaunchWork {
	word := func(i int) uint32 {
		if i < 0 || i >= len(args) {
			return 0
		}
		v, _ := args[i].(*uint32)
		if v == nil {
			return 0
		}
		return *v
	}
	count := word(len(args) - 1)
	input, output := dtype.F32, dtype.F32
	inputs := uint64(1)
	var columns uint32
	switch id {
	case kernelCopyF32, kernelScaledActivationF32, kernelScaleF32, kernelScaleBf16RoundF32, kernelClampF32, kernelBf16RoundF32,
		kernelSignedSqrtF32, kernelSiluF32, kernelSiluNativeF32, kernelGeluF32, kernelGeluErfF32,
		kernelReluF32, kernelReluSquaredF32, kernelSigmoidF32, kernelSigmoidBf16RoundF32,
		kernelSoftplusF32, kernelSoftplusNativeF32, kernelTanhF32, kernelTanhBf16RoundF32,
		kernelAtanF32, kernelExpF32, kernelExpNativeF32:
	case kernelActivatedGateF32, kernelAddF32, kernelAddBf16RoundF32, kernelMultiplyF32, kernelMultiplyBf16RoundF32, kernelDivideF32:
		inputs = 2
	case kernelCopyBf16:
		input, output = dtype.BF16, dtype.BF16
	case kernelF32ToF16:
		output = dtype.F16
	case kernelF32ToBf16:
		output = dtype.BF16
	case kernelF16ToF32:
		input = dtype.F16
	case kernelBf16ToF32:
		input = dtype.BF16
	case kernelTranspose2dF32, kernelLayerNormF32, kernelRmsNormF32, kernelRmsNormMeanF32, kernelRmsNormDoubleSumF32,
		kernelRmsNormMeanBf16RoundF32, kernelRmsNormNativeF32, kernelL2NormF32, kernelSoftmaxF32:
		count, columns = word(2), word(3)
		if columns == 0 {
			return processmeasure.LaunchWork{}
		}
	case kernelMulMatQ80InputF32, kernelMidQ8ProductF32:
		w := productWork(word(4), word(5), word(3), word(4), dtype.Q8_0, dtype.F32)
		w.RightDType = dtype.Q8_1.String()
		return w
	case kernelInt8ConvrotProductBf16F32, kernelInt8ConvrotProductGatedAddBf16F32, kernelInt8ConvrotProductNormRotateBf16F32:
		return productWork(word(len(args)-2), count, word(len(args)-3), word(len(args)-2), dtype.I8, dtype.F32)
	case kernelMulMatBf16F32, kernelMulMatBf16PairF32, kernelMulMatF16F32:
		input = dtype.BF16
		if id == kernelMulMatF16F32 {
			input = dtype.F16
		}
		w := productWork(word(4), word(5), word(3), word(4), input, dtype.F32)
		w.RightDType = dtype.F32.String()
		return w
	case kernelMulMatF32:
		return productWork(word(4), word(5), word(3), word(4), dtype.F32, dtype.F32)
	default:
		return processmeasure.LaunchWork{}
	}
	in, _ := input.ScalarBytes()
	out, _ := output.ScalarBytes()
	bytes, ok := checked.Mul64(uint64(count)*uint64(max(1, columns)), inputs*in+out)
	if !ok || bytes == 0 {
		return processmeasure.LaunchWork{}
	}
	return processmeasure.LaunchWork{Rows: count, Columns: columns, Bytes: bytes, DType: input.String(), Output: output.String()}
}

// floorProduct is the plain tensor-core product behind the projection,
// without any bias, rounding kernel or activation epilogue.
type floorProduct struct {
	input, output cublas.DataType
	compute       cublas.ComputeType
	alpha         float32
	fp8           bool
}

// productFloor rejects mixed, quantized and exact F32 calls that would
// require changing an operand's precision to run on tensor cores.
func productFloor(w processmeasure.LaunchWork) (floorProduct, error) {
	if w.RightDType != "" {
		return floorProduct{}, fmt.Errorf("no matching tensor-core product for %s by %s", w.DType, w.RightDType)
	}
	if max(w.Rows, w.Columns, w.Inner, w.Stride) > math.MaxInt32 {
		return floorProduct{}, errors.New("floor exceeds cuBLAS geometry")
	}
	switch {
	case w.DType == dtype.F8E4M3.String() && w.Output == dtype.F32.String() && w.Stride == w.Rows:
		return floorProduct{fp8: true}, nil
	case w.DType == dtype.F16.String() && w.Output == dtype.F32.String():
		return floorProduct{input: cublas.DataF16, output: cublas.DataF32, compute: cublas.ComputeF32, alpha: 1}, nil
	case w.DType == dtype.BF16.String() && w.Output == dtype.F32.String():
		return floorProduct{input: cublas.DataBF16, output: cublas.DataF32, compute: cublas.ComputeF32, alpha: 1}, nil
	case w.DType == dtype.F16.String() && w.Output == dtype.F16.String():
		// ComputeF16 reads alpha as binary16, as in launchStagedHalfMatMul.
		return floorProduct{input: cublas.DataF16, output: cublas.DataF16, compute: cublas.ComputeF16, alpha: math.Float32frombits(0x3c00)}, nil
	case w.DType == dtype.BF16.String() && w.Output == dtype.BF16.String():
		return floorProduct{input: cublas.DataBF16, output: cublas.DataBF16, compute: cublas.ComputeF32, alpha: 1}, nil
	}
	return floorProduct{}, fmt.Errorf("no matching tensor-core product for %s into %s", w.DType, w.Output)
}

// readLaunchFloor runs after the original stream has drained. The probe owns
// its events and borrows separate scratch so no live tensor, staging pointer,
// cached graph or interval between model submissions is replayed or overwritten.
func readLaunchFloor(state *device.State, pool *deviceBufferPool, blas *blasState, w processmeasure.LaunchWork, ms []float64) (err error) {
	var leases executionLeases
	var plan *cublas.MatmulPlan
	defer func() {
		if len(leases.auxiliary) != 0 {
			err = finishExecution(state, state.Driver, pool, state.Stream, 0, &leases, err)
		}
		if plan != nil {
			err = errors.Join(err, blas.library.DestroyMatmulPlan(plan))
		}
	}()
	scratch := func(bytes uint64, initialize bool) (driver.DevicePtr, error) {
		lease, err := pool.acquireCapacity(state, bytes, fixedBufferSize)
		if err != nil {
			return 0, err
		}
		leases.auxiliary = append(leases.auxiliary, lease)
		if initialize {
			leases.pending = true
			err = state.Driver.MemsetD32Async(lease.pointer, 0, (bytes+3)/4, state.Stream)
		}
		return lease.pointer, err
	}
	var submit func() error
	if w.Bytes != 0 {
		// The copy reads and writes the same number of bytes.
		n := w.Bytes / 2
		src, err := scratch(n, true)
		if err != nil {
			return err
		}
		dst, err := scratch(n, false)
		if err != nil {
			return err
		}
		submit = func() error { return state.Driver.MemcpyDtoDAsync(dst, src, n, state.Stream) }
	} else {
		product, err := productFloor(w)
		if err != nil {
			return err
		}
		if blas == nil || blas.handle == 0 || (product.fp8 && blas.lt == 0) {
			return errors.New("no cuBLAS handle for product floor")
		}
		m, n, k, stride := uint64(w.Rows), uint64(w.Columns), uint64(w.Inner), uint64(w.Stride)
		in, out := f16ScalarBytes(), f32ScalarBytes()
		if product.fp8 {
			in = 1
		} else if product.output != cublas.DataF32 {
			out = f16ScalarBytes()
		}
		a, err := scratch(m*k*in, true)
		if err != nil {
			return err
		}
		b, err := scratch(n*k*in, true)
		if err != nil {
			return err
		}
		c, err := scratch(stride*n*out, false)
		if err != nil {
			return err
		}
		if product.fp8 {
			work, err := scratch(ltGemmWorkspaceBytes, false)
			if err != nil {
				return err
			}
			// The profile must not evict the executor's cached plans for another column count.
			plan, err = blas.library.PlanFP8(blas.lt, m, n, k, ltGemmWorkspaceBytes)
			if err != nil {
				return err
			}
			submit = func() error {
				return blas.library.Matmul(blas.lt, plan, a, b, c, 0, work, ltGemmWorkspaceBytes, state.Stream)
			}
		} else {
			submit = func() error {
				return blas.library.GEMMEx(blas.handle, cublas.OperationTranspose, cublas.OperationNone,
					int32(m), int32(n), int32(k), product.alpha, a, product.input, int32(k), b, product.input, int32(k),
					0, c, product.output, int32(stride), product.compute, cublas.GemmDefault)
			}
		}
	}
	var i int
	probe := device.NewLaunchProfile(func(l processmeasure.Launch) {
		if l.Phase == processmeasure.LaunchPhaseLibrary {
			ms[i] = l.Milliseconds
			i++
		}
	}, nil)
	for range ms {
		if err := probe.TimeLibrary(state, "floor", submit); err != nil {
			return errors.Join(err, probe.Resolve(state))
		}
	}
	err = probe.Resolve(state)
	leases.pending = err != nil
	return err
}
