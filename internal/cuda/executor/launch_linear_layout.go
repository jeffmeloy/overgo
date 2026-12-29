package executor

import (
	"errors"
	"fmt"
	"math"
	"runtime"

	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/kernel"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

const fp8KernelLaneWidth = uint32(4)

// projectF32 multiplies transposed weights by a batch of input columns.
// A row chunk writes into the full output, whose stride can exceed rows.
func (b *blasState) projectF32(state *device.State, operands cublas.DataType, weight, input, output driver.DevicePtr, rows, columns, inner, stride uint32) error {
	tag := traceTagGEMMEx
	if operands == cublas.DataF32 {
		tag = traceTagSGEMM
	}
	if state.Profile != nil {
		if input, known := floorOperand[operands]; known {
			state.Profile.SetWork(productWork(rows, columns, inner, stride, input, dtype.F32))
		}
	}
	return runExternalCall(state, tag, func() error {
		if operands == cublas.DataF32 {
			return b.library.SGEMM(b.handle, cublas.OperationTranspose, cublas.OperationNone,
				int32(rows), int32(columns), int32(inner), gemmProductScale,
				weight, int32(inner), input, int32(inner), gemmAccumulatorScale, output, int32(stride))
		}
		return b.library.GEMMEx(b.handle, cublas.OperationTranspose, cublas.OperationNone,
			int32(rows), int32(columns), int32(inner), gemmProductScale,
			weight, operands, int32(inner), input, operands, int32(inner), gemmAccumulatorScale,
			output, cublas.DataF32, int32(stride), cublas.ComputeF32, cublas.GemmDefault)
	}, uint64(weight), uint64(input), uint64(output), uint64(rows), uint64(columns), uint64(inner))
}

func launchLinearLayout(
	state *device.State,
	functions functionSet,
	blas *blasState,
	q8Input *q8InputState,
	node *tensor.Tensor,
	runtimeAttributes tensor.Attributes,
	pointers launchPointerFrame,
) error {
	output := pointers.output()
	switch node.Op {
	case tensor.OpRepeatHeads:
		heads := runtimeAttributes.(tensor.RepeatHeadsAttributes).Heads
		if heads == 0 || len(node.Inputs) != 1 {
			return errors.New("invalid RepeatHeads attributes")
		}
		count := shapeCount32(node.Shape)
		width, tokens := uint32(node.Shape.Dims[0]), uint32(node.Shape.Dims[2])
		input := pointers.input(0)
		return launch1DABI(
			state, functions[kernelRepeatHeadsF32], count,
			&input, &output, &width, &heads, &tokens, &count,
		)
	case tensor.OpTranspose2D:
		count := shapeCount32(node.Shape)
		width, rows := uint32(node.Inputs[0].Shape.Dims[0]), uint32(node.Inputs[0].Shape.Dims[1])
		input := pointers.input(0)
		return launch1DABI(state, functions[kernelTranspose2dF32], count, &input, &output, &width, &rows, &count)
	case tensor.OpGroupSlice:
		attributes := runtimeAttributes.(tensor.GroupSliceAttributes)
		count := shapeCount32(node.Shape)
		inputWidth := uint32(node.Inputs[0].Shape.Dims[0])
		offset, err := uint32Checked(attributes.Offset, "GroupSlice offset")
		if err != nil {
			return err
		}
		width, err := uint32Checked(attributes.Width, "GroupSlice width")
		if err != nil {
			return err
		}
		groups, err := uint32Checked(attributes.Groups, "GroupSlice groups")
		if err != nil {
			return err
		}
		stride, err := uint32Checked(attributes.Stride, "GroupSlice stride")
		if err != nil {
			return err
		}
		input := pointers.input(0)
		narrow := kernelBool(node.Inputs[0].Type == dtype.F16 && node.Type == dtype.F32)
		if narrow != 0 && width == inputWidth && groups == 1 {
			return launch1DABI(state, functions[kernelF16ToF32], count, &input, &output, &count)
		}
		return launch1DABI(
			state, functions[kernelGroupSliceF32], count,
			&input, &output, &inputWidth, &offset, &width, &groups, &stride, &count, &narrow,
		)
	case tensor.OpFlatSlice:
		count := shapeCount32(node.Shape)
		offset, err := uint32Checked(runtimeAttributes.(tensor.FlatSliceAttributes).Offset, "FlatSlice offset")
		if err != nil {
			return err
		}
		input := pointers.input(0)
		return launch1DABI(state, functions[kernelFlatSliceF32], count, &input, &output, &offset, &count)
	case tensor.OpRMSNorm:
		if runtimeAttributes.(tensor.RMSNormAttributes).Native {
			return launchNativeNormalization(state, functions, node, pointers)
		}
		width, rows := rowWords(node.Shape)
		input := pointers.input(0)
		epsilon := runtimeAttributes.(tensor.RMSNormAttributes).Epsilon
		function := functions[kernelRmsNormF32]
		if runtimeAttributes.(tensor.RMSNormAttributes).NativeMean {
			function = functions[kernelRmsNormMeanF32]
		} else if runtimeAttributes.(tensor.RMSNormAttributes).DoubleSum {
			function = functions[kernelRmsNormDoubleSumF32]
		}
		return launchNormalizationABI(state, function, rows, &input, &output, &width, &rows, &epsilon)
	case tensor.OpMADNorm:
		width, rows := rowWords(node.Shape)
		input := pointers.input(0)
		epsilon := runtimeAttributes.(tensor.MADNormAttributes).Epsilon
		return launch1DABI(state, functions[kernelMadNormF32], rows, &input, &output, &width, &rows, &epsilon)
	case tensor.OpLayerNorm:
		width, rows := rowWords(node.Shape)
		input := pointers.input(0)
		epsilon := runtimeAttributes.(tensor.LayerNormAttributes).Epsilon
		return launchNormalizationABI(state, functions[kernelLayerNormF32], rows, &input, &output, &width, &rows, &epsilon)
	case tensor.OpSoftmax:
		width, rows := rowWords(node.Shape)
		input := pointers.input(0)
		return launch1DABI(state, functions[kernelSoftmaxF32], rows, &input, &output, &width, &rows)
	case tensor.OpMulMat:
		leftNode := node.Inputs[0]
		rightNode := node.Inputs[1]
		inner, leftRows := uint32(leftNode.Shape.Dims[0]), uint32(leftNode.Shape.Dims[1])
		rightRows := uint32(rightNode.Shape.Dims[1])
		left := pointers.input(0)
		right := pointers.input(1)
		if leftNode.Type == dtype.F32 && node.Type == dtype.F16 {
			return launchStagedHalfMatMul(state, functions, blas, right, output, inner, leftRows, rightRows, true, func(start, rows, count uint32) error {
				source := left + driver.DevicePtr(uint64(start)*uint64(inner)*f32ScalarBytes())
				return launch1DABI(state, functions[kernelF32ToF16], count, &source, &blas.staging, &count)
			})
		}
		if leftNode.Type == dtype.I8ConvRot {
			if !int8ConvRotMulMat(node) {
				return errors.New("int8 ConvRot mul_mat shape is unsupported")
			}
			return launchInt8ConvRotMulMat(blas, rightNode, left, output, int8ConvRotColumns(state, functions, right, inner, rightRows),
				int8ConvRotScaled(state, functions, left, output, inner, leftRows, rightRows), inner, rightRows)
		}
		if leftNode.Type == dtype.F16 || leftNode.Type == dtype.BF16 {
			// A span the decode kernel serves keeps it: cuBLAS's smallest GEMM took 14.3 us for a 2,560 x 128 BF16 weight
			// and two columns, about once a layer of a verify window, where the decode kernel reads the weight per column.
			halfBytes, _ := leftNode.Type.ScalarBytes()
			if tensorCoreMulMatAttributes(leftNode.Type, runtimeAttributes) && rightRows > 1 && !nativeDecodeSpanFits(halfBytes, rightRows) {
				// Tensor-core prefill: the resident half-precision weight is
				// multiplied as stored; the F32 activation is rounded to the
				// same dtype in the staging workspace (one pack per node,
				// shared by every weight it feeds) and cuBLAS accumulates
				// the products in F32. The weight is read once per forward.
				if rightNode.Type != dtype.F32 {
					return fmt.Errorf("%s tensor-core mul_mat has incompatible inputs", leftNode.Type)
				}
				if blas == nil || blas.staging == 0 {
					return fmt.Errorf("%s tensor-core mul_mat workspace is unavailable", leftNode.Type)
				}
				elements := uint64(inner) * uint64(rightRows)
				if elements > math.MaxUint32 || elements*bf16ScalarBytes() > blas.stagingBytes {
					return fmt.Errorf("%s tensor-core mul_mat input exceeds workspace", leftNode.Type)
				}
				packKernel, operandType := kernelF32ToBf16, cublas.DataBF16
				if leftNode.Type == dtype.F16 {
					packKernel, operandType = kernelF32ToF16, cublas.DataF16
				}
				activationPtr := blas.staging
				if blas.stagedNode == rightNode && blas.stagedType == leftNode.Type && blas.stagedPtr != 0 {
					activationPtr = blas.stagedPtr
				} else {
					count := uint32(elements)
					if err := launch1DABI(
						state, functions[packKernel], count,
						&right, &blas.staging, &count,
					); err != nil {
						return err
					}
					blas.stagedNode, blas.stagedType, blas.stagedPtr = rightNode, leftNode.Type, blas.staging
				}
				return blas.projectF32(state, operandType, left, activationPtr, output, leftRows, rightRows, inner, leftRows)
			}
			// native half-precision residency, one mechanism parameterized by the
			// weight dtype: single-token decode reads the 2-byte weight directly
			// (lossless per-element upconvert in-kernel, F32 accumulate);
			// multi-token prefill upconverts the weight to F32 in a reused scratch
			// and runs the identical SGEMM as the F32 fallback. The upconvert
			// (F16 __half2float / BF16 bits<<16) reproduces the resident F32-copy
			// dequant bit-for-bit, so the SGEMM operands and result are bit-exact.
			decodeKernel := kernelMulMatF16F32
			upconvertKernel := kernelF16ToF32
			weightScalarBytes, _ := leftNode.Type.ScalarBytes()
			if leftNode.Type == dtype.BF16 {
				decodeKernel = kernelMulMatBf16F32
				if attrs, ok := runtimeAttributes.(tensor.MulMatAttributes); ok && attrs.PairedBF16 {
					decodeKernel = kernelMulMatBf16PairF32
				}
				upconvertKernel = kernelBf16ToF32
			}
			if nativeDecodeServes(node) {
				launchCount, err := bf16MulMatLaunchCount(leftRows, rightRows)
				if err != nil {
					return err
				}
				return launch1DABI(
					state, functions[decodeKernel], launchCount,
					&left, &right, &output, &inner, &leftRows, &rightRows,
				)
			}
			if rightNode.Type != dtype.F32 {
				return fmt.Errorf("%s mul_mat right input has type %s", leftNode.Type, rightNode.Type)
			}
			if blas == nil || blas.staging == 0 {
				return fmt.Errorf("%s mul_mat weight workspace is unavailable", leftNode.Type)
			}
			blas.stagedNode = nil
			return launchStagedNativeMatMul(
				state, blas, inner, leftRows, rightRows, right, output,
				func(start, rows, count uint32) error {
					elementOffset := uint64(start) * uint64(inner)
					source := left + driver.DevicePtr(elementOffset*weightScalarBytes)
					return launch1DABI(
						state, functions[upconvertKernel], count,
						&source, &blas.staging, &count,
					)
				},
			)
		}
		if leftNode.Type == dtype.F8E4M3 {
			// native fp8 residency, same native-dtype contract as F16/BF16 but the
			// weight is packed e4m3 (1 byte/element) followed IN THE SAME resident
			// buffer by a per-output-row F32 scale [rows*inner e4m3 | rows*4 scale].
			// Decode (single token) reads e4m3 quads directly and folds scale[row]
			// once; prefill upconverts (e4m3 -> F32, scale folded per element) into
			// the reused weight staging and runs the identical SGEMM.
			if rightNode.Type != dtype.F32 {
				return fmt.Errorf("fp8 mul_mat right input has type %s", rightNode.Type)
			}
			if inner%fp8KernelLaneWidth != 0 {
				return fmt.Errorf("fp8 mul_mat inner dimension is not a multiple of %d", fp8KernelLaneWidth)
			}
			traits, _ := leftNode.Type.Traits()
			scaleOffset := uint64(inner) * uint64(leftRows) * traits.TypeSize
			scale := left + driver.DevicePtr(scaleOffset)
			if nativeDecodeServes(node) {
				launchCount, err := bf16MulMatLaunchCount(leftRows, rightRows)
				if err != nil {
					return err
				}
				return launch1DABI(
					state, functions[kernelMulMatFp8F32], launchCount,
					&left, &scale, &right, &output, &inner, &leftRows, &rightRows,
				)
			}
			if blas == nil || blas.staging == 0 {
				return errors.New("fp8 mul_mat weight workspace is unavailable")
			}
			if fp8TensorCoreMulMat(node) {
				sm89, err := kernel.SupportsSM89(state.Driver)
				if err != nil {
					return err
				}
				if sm89 {
					return launchFP8TensorCoreMulMat(
						state, functions, blas, rightNode, left, scale, right, output, inner, leftRows, rightRows,
					)
				}
			}
			// Native staging folds the row scale into f16 for tensor-core GEMM.
			// Exact staging keeps the scaled rows in f32.
			half := quantStagedMulMat(node)
			conversion := kernelFp8ToF32
			if half {
				conversion = kernelFp8ToF16
			}
			stage := func(start, rows, _ uint32) error {
				elementOffset := uint64(start) * uint64(inner)
				source := left + driver.DevicePtr(elementOffset)
				sourceScale := scale + driver.DevicePtr(uint64(start)*leftNode.Type.AuxiliaryRowBytes())
				return launchGridABI(
					state, functions[conversion],
					kernel.Grid1D(int(rows)), kernel.DefaultBlock1D(),
					&source, &sourceScale, &blas.staging, &inner, &rows,
				)
			}
			if half {
				return launchStagedHalfMatMul(state, functions, blas, right, output, inner, leftRows, rightRows, false, stage)
			}
			blas.stagedNode = nil
			return launchStagedNativeMatMul(state, blas, inner, leftRows, rightRows, right, output, stage)
		}
		if nativeQuantizedType(leftNode.Type) {
			if rightNode.Type != dtype.F32 {
				return fmt.Errorf("%s mul_mat right input has type %s", leftNode.Type, rightNode.Type)
			}
			traits, _ := leftNode.Type.Traits()
			if uint64(inner)%traits.BlockSize != 0 {
				return fmt.Errorf("%s mul_mat inner dimension is not block aligned", leftNode.Type)
			}
			if uint64(leftRows)*uint64(rightRows) > math.MaxUint32 {
				return fmt.Errorf("%s mul_mat output element count exceeds uint32", leftNode.Type)
			}
			if dequantKernel, staged := quantStagedKernels[leftNode.Type]; staged &&
				quantStagedMulMat(node) {
				// Staged prefill for quantized weights: the weight rows are
				// dequantized chunk-wise into F16 staging and multiplied
				// with F32 accumulation, so the weight is read once per forward.
				// The span kernels below re-read it once per eight prompt
				// columns, which held the Q8_0 9B to 812 prompt tok/s and the
				// Q6_K 27B to 104.
				if rightNode.Type != dtype.F32 {
					return fmt.Errorf("%s staged mul_mat has incompatible inputs", leftNode.Type)
				}
				if right == 0 {
					if blas == nil || blas.stagedNode != rightNode || blas.stagedType != dtype.F16 {
						return errors.New("missing staged half projection input")
					}
					right = blas.stagedPtr
				}
				return launchStagedQuantMatMul(
					state, functions, blas, dequantKernel, left, right, output, inner, leftRows, rightRows, node.Type == dtype.F16,
				)
			}
			if inputKernel, fast := q8InputKernel(node); fast {
				if ggml, routed := nativeActivationProduct(node); routed && q8Input != nil && q8Input.q81 != 0 {
					return launchKQuantProduct(state, functions, q8Input, ggml, rightNode, left, right, output, inner, leftRows, rightRows)
				}
				if q8Input == nil || q8Input.staging == 0 {
					return fmt.Errorf("%s mul_mat input workspace is unavailable", leftNode.Type)
				}
				if inputKernel == kernelMmqProductF32 {
					return launchMMQ(state, functions, q8Input, left, right, output, inner, leftRows, rightRows)
				}
				if node.Attrs.(tensor.MulMatAttributes).Compute == tensor.MulMatComputeMMQ {
					if err := quantizeMMQ(state, functions, q8Input, right, uint64(inner/32)*uint64(rightRows)); err != nil {
						return err
					}
					if leftNode.Type == dtype.Q6K {
						return launchMMQPromptQ6(state, functions, left, q8Input.staging, output, inner, leftRows, rightRows)
					}
				} else if q8Input.stagedNode != rightNode && q8Input.stagedNode != q8Source(rightNode) {
					blocks := uint64(inner) * uint64(rightRows) / q8InputTraits().BlockSize
					if blocks > math.MaxUint32 {
						return fmt.Errorf("%s mul_mat input block count exceeds uint32", leftNode.Type)
					}
					blockCount := uint32(blocks)
					if err := launchQ8InputQuantization(
						state, functions[kernelQuantizeQ80InputF32], right, q8Input.staging, blockCount,
					); err != nil {
						return err
					}
					q8Input.stagedNode = rightNode
				}
				if inputKernel == kernelMidQ8ProductF32 {
					const tile = 16 // one 16x16 result per block, two m16n8 MMA tiles
					grid := driver.Dim3{X: (leftRows-1)/tile + 1, Y: (rightRows-1)/tile + 1, Z: 1}
					return launchGridABI(state, functions[inputKernel], grid, kernel.DefaultBlock1D(),
						&left, &q8Input.staging, &output, &inner, &leftRows, &rightRows)
				}
				return launchQ8InputSpans(
					state, functions[inputKernel], leftNode.Type, left, q8Input.staging, output, inner, leftRows, rightRows,
				)
			}
			function := functions[quantKernels[leftNode.Type].mulMat]
			return launchQuantMulMatSpans(
				state, function, leftNode.Type, left, right, output, inner, leftRows, rightRows,
			)
		}
		if rightRows <= q8InputSpanColumns {
			// A decode span multiplies F32 weights natively, a block a row: cuBLAS's
			// gemv gave the hyper-connections' four 10240-wide rows one block of the card.
			return launchGridABI(
				state, functions[kernelMulMatF32], kernel.Grid1D(int(leftRows)), kernel.DefaultBlock1D(),
				&left, &right, &output, &inner, &leftRows, &rightRows,
			)
		}
		if blas == nil {
			return errors.New("cuBLAS is unavailable for F32 mul_mat")
		}
		err := blas.projectF32(state, cublas.DataF32, left, right, output, leftRows, rightRows, inner, leftRows)
		runtime.KeepAlive(left)
		runtime.KeepAlive(right)
		runtime.KeepAlive(output)
		return err
	case tensor.OpGroupedMulMat:
		leftNode := node.Inputs[0]
		rightNode := node.Inputs[1]
		weightDimensions := shapeDimensions32(leftNode.Shape)
		inner, leftRows, groups := weightDimensions[0], weightDimensions[1], weightDimensions[2]
		tokens := uint32(rightNode.Shape.Dims[2])
		leftMatrixBytes, err := leftNode.Type.StorageBytes(uint64(inner)*uint64(leftRows), uint64(inner))
		if err != nil {
			return fmt.Errorf("%s grouped_mul_mat storage: %w", leftNode.Type, err)
		}
		rightVectorBytes := uint64(inner) * f32ScalarBytes()
		outputVectorBytes := uint64(leftRows) * f32ScalarBytes()
		leftBase := pointers.input(0)
		rightBase := pointers.input(1)
		for token := range tokens {
			for group := range groups {
				left := leftBase + driver.DevicePtr(uint64(group)*leftMatrixBytes)
				right := rightBase + driver.DevicePtr((uint64(token)*uint64(groups)+uint64(group))*rightVectorBytes)
				groupOutput := output + driver.DevicePtr((uint64(token)*uint64(groups)+uint64(group))*outputVectorBytes)
				if leftNode.Type == dtype.F32 {
					if blas == nil {
						return errors.New("cuBLAS is unavailable for F32 grouped_mul_mat")
					}
					if err = blas.projectF32(state, cublas.DataF32, left, right, groupOutput, leftRows, 1, inner, leftRows); err != nil {
						return err
					}
					continue
				}
				if !nativeQuantizedType(leftNode.Type) || rightNode.Type != dtype.F32 {
					return fmt.Errorf("%s grouped_mul_mat inputs are unsupported", leftNode.Type)
				}
				function := functions[quantKernels[leftNode.Type].mulMat]
				rightRows := uint32(1)
				launchCount, launchErr := quantMulMatLaunchCount(leftNode.Type, leftRows, rightRows)
				if launchErr != nil {
					return launchErr
				}
				if err = launch1DABI(
					state, function, launchCount,
					&left, &right, &groupOutput, &inner, &leftRows, &rightRows,
				); err != nil {
					return err
				}
			}
		}
		runtime.KeepAlive(leftBase)
		runtime.KeepAlive(rightBase)
		runtime.KeepAlive(output)
		return nil
	case tensor.OpGetRows:
		count := shapeCount32(node.Shape)
		width := uint32(node.Shape.Dims[0])
		table := pointers.input(0)
		rows := pointers.attribute
		if rows == 0 {
			return errors.New("get_rows row storage is unavailable")
		}
		if len(runtimeAttributes.(tensor.GetRowsAttributes).Rows) == 0 {
			return errors.New("get_rows row list is empty")
		}
		function := functions[kernelGetRowsF32]
		if node.Inputs[0].Type == dtype.BF16 {
			function = functions[kernelGetRowsBf16F32]
		} else if descriptor, ok := quantKernel(node.Inputs[0].Type); ok {
			traits, _ := node.Inputs[0].Type.Traits()
			if _, aligned := traits.BlockCount(uint64(width)); !aligned {
				return fmt.Errorf("%s get_rows width is not block aligned", descriptor.label)
			}
			function = functions[descriptor.getRows]
		}
		return launch1DABI(state, function, count, &table, &rows, &output, &width, &count)
	default:
		return fmt.Errorf("unsupported CUDA operation %s", node.Op)
	}
}

func launchStagedNativeMatMul(
	state *device.State,
	blas *blasState,
	inner, leftRows, rightRows uint32,
	right, output driver.DevicePtr,
	stage func(start, rows, count uint32) error,
) error {
	if blas == nil || blas.staging == 0 || stage == nil {
		return errors.New("native mul_mat staging is unavailable")
	}
	if inner > math.MaxInt32 || leftRows > math.MaxInt32 || rightRows > math.MaxInt32 {
		return errors.New("native mul_mat geometry exceeds cuBLAS")
	}
	rowBytes := uint64(inner) * f32ScalarBytes()
	capacity := blas.stagingBytes / rowBytes
	if capacity == 0 {
		return errors.New("native mul_mat staging is smaller than one row")
	}
	for start := uint32(0); start < leftRows; {
		rows := min(leftRows-start, uint32(min(capacity, uint64(math.MaxUint32))))
		count64 := uint64(rows) * uint64(inner)
		if count64 > math.MaxUint32 {
			return errors.New("native mul_mat staging launch overflows")
		}
		if err := stage(start, rows, uint32(count64)); err != nil {
			return err
		}
		chunkOutput := output + driver.DevicePtr(uint64(start)*f32ScalarBytes())
		if err := blas.projectF32(state, cublas.DataF32, blas.staging, right, chunkOutput, rows, rightRows, inner, leftRows); err != nil {
			return err
		}
		start += rows
	}
	return nil
}

// tensorCoreMulMat reports whether a compiled mul_mat node multiplies on
// tensor cores with its activation staged in the weight's dtype: the
// explicit BF16 policy, or the native policy over an F16 or BF16 weight.
func tensorCoreMulMat(node *tensor.Tensor) bool {
	if node == nil || len(node.Inputs) == 0 {
		return false
	}
	return tensorCoreMulMatAttributes(node.Inputs[0].Type, node.Attrs)
}

// quantStagedKernels: the quantized weight types with a dequantize-rows
// kernel to f16, the types the served models carry (Q8_0, the K-quants and
// the IQ4_NL and IQ4_XS of the UD mixes, and the Q1_0 of the ternary 27B);
// other quantized types keep the span kernels.
var quantStagedKernels = map[dtype.Type]kernelFunctionID{
	dtype.Q8_0:  kernelDequantRowsQ80F16,
	dtype.Q1_0:  kernelDequantRowsQ10F16,
	dtype.Q4K:   kernelDequantRowsQ4KF16,
	dtype.Q5K:   kernelDequantRowsQ5KF16,
	dtype.Q6K:   kernelDequantRowsQ6KF16,
	dtype.IQ4NL: kernelDequantRowsIq4NlF16,
	dtype.IQ4XS: kernelDequantRowsIq4XsF16,
}

// quantStagedColumnFloor: prompt columns from which the staged
// tensor-core path beats the span kernels. The span path reads the
// 1-byte weight once per eight columns; the staged path reads it once
// and writes and reads it again as f16, five bytes per element, so the
// crossover is near forty columns.
const quantStagedColumnFloor = uint32(32)

// groupedQ8Floor trades staging and route grouping for lower first-output
// time while retaining reference decisions. Nine paired 4090 D reads per
// width from 25 to 32 gave 51.94 vs 50.32 ms at 30 and 52.63 vs 51.22 ms
// at 31 with 30 MiB more scratch. At 29 one protected reply changed.
// Full tiles already stage. Decode and mixed expert banks keep their policy.
const groupedQ8Floor = 30

// GroupedQ8Prefill reports the partial tiles for which native Q8 banks
// and dense projections together benefit from the grouped prompt path.
func GroupedQ8Prefill(tokens int) bool {
	return tokens >= groupedQ8Floor && tokens < int(quantStagedColumnFloor)
}

// quantStagedChunkBytes: the f16 weight chunk the staged path
// dequantizes per GEMM. Wider than the F32 exact path's 32 MiB so the
// 27B's 22 GB of weights take about a hundred GEMMs per forward rather
// than seven hundred, each large enough to run the tensor cores near
// their rate: it trades the GEMMs a forward takes against the staging it
// holds.
const quantStagedChunkBytes = uint64(256 << 20)

// quantStagedStagingBytes: one f16 weight chunk plus the f16-packed
// activation.
func quantStagedStagingBytes(inner, leftRows, rightRows uint64) uint64 {
	rowBytes := inner * bf16ScalarBytes()
	weight := min(rowBytes*leftRows, max(rowBytes, quantStagedChunkBytes))
	return weight + inner*rightRows*bf16ScalarBytes()
}

// quantStagedMulMat reports whether a mul_mat node's policy admits the
// f16-staged tensor-core path: the native tensor-core policy the
// inference builder sets, on a quantized weight type with a dequantize
// kernel or on native fp8, whose rows upconvert to f16 the same way.
func quantStagedMulMat(node *tensor.Tensor) bool {
	if node == nil || node.Op != tensor.OpMulMat || len(node.Inputs) < 2 {
		return false
	}
	mulMat, ok := node.Attrs.(tensor.MulMatAttributes)
	if !ok || mulMat.Compute != tensor.MulMatComputeNativeTensorCore {
		return false
	}
	if node.Inputs[1].Shape.Dims[1] < uint64(quantStagedColumnFloor) {
		return mulMat.StageQ8 && node.Inputs[0].Type == dtype.Q8_0
	}
	if node.Inputs[0].Type == dtype.F8E4M3 {
		return true
	}
	_, staged := quantStagedKernels[node.Inputs[0].Type]
	return staged
}

// ltGemmWorkspaceBytes bounds cuBLASLt tensor-core product workspace.
// Four MiB matches the existing pre-Hopper allocation contract.
const ltGemmWorkspaceBytes = uint64(4 << 20)

// fp8TensorCoreAlignment: cuBLASLt's FP8 kernels need 16-byte aligned
// operands and leading dimensions -- e4m3 rows of inner bytes and F32
// output columns of leftRows*4 bytes.
const fp8TensorCoreAlignment = uint64(16)

// fp8QuadWidth mirrors the kernels' FP8_QUAD_WIDTH: the epilogue scales
// four output rows per thread.
const fp8QuadWidth = uint64(4)

// matmulProduct is the arithmetic a native tensor-core product runs: FP8 into F32, or BF16 with its bias epilogue into
// BF16.
type matmulProduct uint8

const (
	matmulFP8 matmulProduct = iota
	matmulBF16Bias
	matmulBF16GeluBias
)

// matmulPlanners builds each product's cuBLASLt plan.
var matmulPlanners = [...]func(*cublas.Library, cublas.LtHandle, uint64, uint64, uint64, uint64) (*cublas.MatmulPlan, error){
	matmulFP8:          (*cublas.Library).PlanFP8,
	matmulBF16Bias:     (*cublas.Library).PlanBF16Bias,
	matmulBF16GeluBias: (*cublas.Library).PlanBF16GeluBias,
}

// matmulWeightShape keys native tensor-core products by geometry and arithmetic.
type matmulWeightShape struct {
	inner, rows uint32
	product     matmulProduct
}

// fp8TensorCoreMulMat reports whether a mul_mat node multiplies native
// fp8 weights by its activation quantized to e4m3 on the tensor cores:
// the native policy past the column floor, in a shape that keeps
// cuBLASLt's FP8 alignment. Other fp8 shapes keep the f16 staging.
func fp8TensorCoreMulMat(node *tensor.Tensor) bool {
	if !quantStagedMulMat(node) || node.Inputs[0].Type != dtype.F8E4M3 {
		return false
	}
	inner, leftRows := node.Inputs[0].Shape.Dims[0], node.Inputs[0].Shape.Dims[1]
	return inner%fp8TensorCoreAlignment == 0 && leftRows*f32ScalarBytes()%fp8TensorCoreAlignment == 0
}

// byteActivationStagingBytes: the FP8 product's cuBLASLt workspace, then an
// activation of a byte a value (the FP8 product's e4m3, the int8 ConvRot
// product's int8) and its per-column F32 scales.
func byteActivationStagingBytes(inner, rightRows uint64) uint64 {
	return ltGemmWorkspaceBytes + inner*rightRows + rightRows*f32ScalarBytes()
}

// launchFP8TensorCoreMulMat multiplies resident fp8 weights by the
// activation quantized to e4m3 with one scale per token column: the
// quantization runs once per activation node (the memo the half-precision
// pack keeps), one cuBLASLt FP8 product accumulates in F32 over the
// weight as stored, and an epilogue folds the weight-row and
// activation-column scales into the output.
func launchFP8TensorCoreMulMat(
	state *device.State,
	functions functionSet,
	blas *blasState,
	rightNode *tensor.Tensor,
	left, weightScale, right, output driver.DevicePtr,
	inner, leftRows, rightRows uint32,
) error {
	if blas.lt == 0 || blas.stagingBytes < byteActivationStagingBytes(uint64(inner), uint64(rightRows)) {
		return errors.New("fp8 tensor-core mul_mat workspace is unavailable")
	}
	outputElements := uint64(leftRows) * uint64(rightRows)
	if outputElements > math.MaxUint32 {
		return errors.New("fp8 tensor-core mul_mat output exceeds uint32")
	}
	for _, pointer := range []driver.DevicePtr{left, right, output} {
		if uint64(pointer)%fp8TensorCoreAlignment != 0 {
			return errors.New("fp8 tensor-core mul_mat operand is not 16-byte aligned")
		}
	}
	activation := blas.staging + driver.DevicePtr(ltGemmWorkspaceBytes)
	columnScale := activation + driver.DevicePtr(uint64(inner)*uint64(rightRows))
	if blas.stagedNode != rightNode || blas.stagedType != dtype.F8E4M3 {
		if err := launchGridABI(
			state, functions[kernelQuantizeFp8ColumnsF32],
			kernel.Grid1D(int(rightRows)), kernel.DefaultBlock1D(),
			&right, &activation, &columnScale, &inner, &rightRows,
		); err != nil {
			return err
		}
		blas.stagedNode, blas.stagedType = rightNode, dtype.F8E4M3
	}
	if state.Profile != nil {
		state.Profile.SetWork(productWork(leftRows, rightRows, inner, leftRows, dtype.F8E4M3, dtype.F32))
	}
	if err := runExternalCall(state, traceTagFP8Matmul, func() error {
		plan, err := blas.matmulPlan(inner, leftRows, rightRows, matmulFP8)
		if err != nil {
			return err
		}
		return blas.library.Matmul(
			blas.lt, plan, left, activation, output, 0, blas.staging, ltGemmWorkspaceBytes, state.Stream,
		)
	}, uint64(left), uint64(activation), uint64(output), uint64(leftRows), uint64(rightRows), uint64(inner)); err != nil {
		return err
	}
	quads := uint32(outputElements / fp8QuadWidth)
	return launch1DABI(
		state, functions[kernelScaleFp8ProductF32], quads,
		&output, &weightScale, &columnScale, &leftRows, &quads,
	)
}

// matmulPlan returns a native tensor-core product for a weight shape at this
// column count, dropping the plans of a previous column count.
func (b *blasState) matmulPlan(inner, leftRows, rightRows uint32, product matmulProduct) (*cublas.MatmulPlan, error) {
	if b.matmulPlanColumns != rightRows {
		if err := b.dropMatmulPlans(); err != nil {
			return nil, err
		}
		b.matmulPlanColumns = rightRows
	}
	shape := matmulWeightShape{inner: inner, rows: leftRows, product: product}
	if plan, ok := b.matmulPlans[shape]; ok {
		return plan, nil
	}
	plan, err := matmulPlanners[product](b.library, b.lt, uint64(leftRows), uint64(rightRows), uint64(inner), ltGemmWorkspaceBytes)
	if err != nil {
		return nil, err
	}
	if b.matmulPlans == nil {
		b.matmulPlans = make(map[matmulWeightShape]*cublas.MatmulPlan)
	}
	b.matmulPlans[shape] = plan
	return plan, nil
}

// dropMatmulPlans releases every cached cuBLASLt product.
func (b *blasState) dropMatmulPlans() error {
	var errs []error
	for shape, plan := range b.matmulPlans {
		errs = append(errs, b.library.DestroyMatmulPlan(plan))
		delete(b.matmulPlans, shape)
	}
	return errors.Join(errs...)
}

// launchStagedQuantMatMul packs the activation to f16 at the end of the
// staging, then dequantizes the weight in row chunks into f16 at its
// start and runs GEMMEx per chunk with F32 accumulation into the output
// rows, the tensor-core path the half-precision weights take. The
// half-precision paths' staged-node memo is cleared because their
// activation lives at the same start.
func launchStagedQuantMatMul(
	state *device.State,
	functions functionSet,
	blas *blasState,
	dequantKernel kernelFunctionID,
	left, right, output driver.DevicePtr,
	inner, leftRows, rightRows uint32, half bool,
) error {
	return launchStagedHalfMatMul(
		state, functions, blas, right, output, inner, leftRows, rightRows, half,
		func(start, _, count uint32) error {
			return launch1DABI(
				state, functions[dequantKernel], count,
				&left, &blas.staging, &inner, &start, &count,
			)
		},
	)
}

// launchStagedHalfMatMul is the f16-staged tensor-core matmul behind
// launchStagedQuantMatMul with the weight expansion supplied: stage
// writes `rows` weight rows from `start` (count = rows*inner elements)
// as f16 at the staging's start.
func launchStagedHalfMatMul(
	state *device.State,
	functions functionSet,
	blas *blasState,
	right, output driver.DevicePtr,
	inner, leftRows, rightRows uint32, half bool,
	stage func(start, rows, count uint32) error,
) error {
	if blas == nil || blas.staging == 0 {
		return errors.New("quantized mul_mat staging is unavailable")
	}
	if inner > math.MaxInt32 || leftRows > math.MaxInt32 || rightRows > math.MaxInt32 {
		return errors.New("quantized mul_mat geometry exceeds cuBLAS")
	}
	activationElements := uint64(inner) * uint64(rightRows)
	activationBytes := activationElements * bf16ScalarBytes()
	rowBytes := uint64(inner) * bf16ScalarBytes()
	if activationElements > math.MaxUint32 || blas.stagingBytes < activationBytes+rowBytes {
		return errors.New("quantized mul_mat input exceeds workspace")
	}
	activation := blas.staging + driver.DevicePtr(blas.stagingBytes-activationBytes)
	activationCount := uint32(activationElements)
	if right != activation {
		if err := launch1DABI(
			state, functions[kernelF32ToF16], activationCount, &right, &activation, &activationCount,
		); err != nil {
			return err
		}
	}
	blas.stagedNode = nil
	capacity := (blas.stagingBytes - activationBytes) / rowBytes
	// At 8787 columns the 21504x5376 half product takes 34.4 ms on
	// the 4090 D, versus 13.5 ms in three independent row groups.
	// The adjacent column tiles (8768 and 8833) already take 13–14 ms.
	// Keep the entire reduction and the original output stride in each call.
	if !half && leftRows == 21504 && inner == 5376 && rightRows > 8768 && rightRows <= 8832 {
		capacity = min(capacity, uint64(leftRows/3))
	}
	for start := uint32(0); start < leftRows; {
		rows := min(leftRows-start, uint32(min(capacity, uint64(math.MaxUint32))))
		count64 := uint64(rows) * uint64(inner)
		if count64 > math.MaxUint32 {
			return errors.New("quantized mul_mat staging launch overflows")
		}
		if err := stage(start, rows, uint32(count64)); err != nil {
			return err
		}
		if half {
			// CUBLAS_COMPUTE_16F reads the first two bytes of alpha and beta
			// as IEEE binary16. One is 0x3c00, zero is all zero bits.
			dst := output + driver.DevicePtr(uint64(start)*bf16ScalarBytes())
			if state.Profile != nil {
				state.Profile.SetWork(productWork(rows, rightRows, inner, leftRows, dtype.F16, dtype.F16))
			}
			if err := runExternalCall(state, traceTagGEMMEx, func() error {
				return blas.library.GEMMEx(blas.handle, cublas.OperationTranspose, cublas.OperationNone,
					int32(rows), int32(rightRows), int32(inner), math.Float32frombits(0x3c00), blas.staging, cublas.DataF16, int32(inner),
					activation, cublas.DataF16, int32(inner), 0, dst, cublas.DataF16, int32(leftRows), cublas.ComputeF16, cublas.GemmDefault)
			}, uint64(blas.staging), uint64(activation), uint64(dst), uint64(rows), uint64(rightRows), uint64(inner)); err != nil {
				return err
			}
			start += rows
			continue
		}
		chunkOutput := output + driver.DevicePtr(uint64(start)*f32ScalarBytes())
		if err := blas.projectF32(state, cublas.DataF16, blas.staging, activation, chunkOutput, rows, rightRows, inner, leftRows); err != nil {
			return err
		}
		start += rows
	}
	return nil
}

func tensorCoreMulMatAttributes(weightType dtype.Type, attributes tensor.Attributes) bool {
	mulMat, ok := attributes.(tensor.MulMatAttributes)
	if !ok {
		return false
	}
	switch mulMat.Compute {
	case tensor.MulMatComputeBF16TensorCore:
		return weightType == dtype.BF16
	case tensor.MulMatComputeNativeTensorCore:
		return weightType == dtype.F16 || weightType == dtype.BF16
	}
	return false
}

// nativeDecodeSpanFits decides whether a native-dtype (F16, BF16, fp8)
// mul_mat with rightRows input columns runs through the decode kernel,
// which reads the resident weight once per column, or through the staged
// path, which reads the weight once, writes its F32 copy, and reads that
// copy back for SGEMM. The decode kernel wins while the bytes it moves
// (columns x weight bytes) stay below the staged path's traffic (weight
// bytes plus two F32 passes): four columns for 2-byte weights, eight for
// fp8. A grouped-choice continuation of a few tokens therefore never
// upconverts the whole model.
func nativeDecodeSpanFits(weightScalarBytes uint64, rightRows uint32) bool {
	if weightScalarBytes == 0 {
		return false
	}
	stagedTraffic := weightScalarBytes + 2*f32ScalarBytes()
	return uint64(rightRows)*weightScalarBytes < stagedTraffic
}

// halfDecodePairWidth: elements a 2-byte weight's decode kernel reads together; its inner dimension is their multiple.
const halfDecodePairWidth = 2

// nativeDecodeServes reports whether a native-dtype mul_mat launches the decode kernel, which reads the resident weight
// as stored: a span nativeDecodeSpanFits admits, of an F32 input, over an fp8 weight or a 2-byte weight whose inner
// dimension pairs. Its node stages no weight, and its graph reserves no staging for it.
func nativeDecodeServes(node *tensor.Tensor) bool {
	weight, input := node.Inputs[0], node.Inputs[1]
	traits, _ := weight.Type.Traits()
	paired := weight.Type == dtype.F8E4M3 || weight.Shape.Dims[0]%halfDecodePairWidth == 0
	return input.Type == dtype.F32 && paired && nativeDecodeSpanFits(traits.TypeSize, uint32(input.Shape.Dims[1]))
}

func bf16MulMatLaunchCount(leftRows, rightRows uint32) (uint32, error) {
	warpThreads := uint64(kernel.WarpThreads())
	warps := uint64(leftRows) * uint64(rightRows)
	if warps > math.MaxUint32/warpThreads {
		return 0, errors.New("BF16 mul_mat launch size exceeds uint32")
	}
	return uint32(warps * warpThreads), nil
}

func q8InputMulMatLaunchCount(leftRows, rightRows uint32) (uint32, error) {
	warpThreads := q8InputTraits().BlockSize
	warps := uint64(leftRows) * uint64(rightRows)
	if warps > math.MaxUint32/warpThreads {
		return 0, errors.New("Q8_0 input mul_mat launch size exceeds uint32")
	}
	return uint32(warps * warpThreads), nil
}

// launchQ8InputSpans runs a quantized-weight mul_mat over the staged
// q8 right operand in spans of q8InputSpanColumns: one warp per weight
// row serves a whole span from a single weight read, so a prompt of N
// columns reads the weights ceil(N/span) times instead of N times --
// the difference between prefill at decode rate and prefill at the
// kernel's span throughput (the 27B BBH pass measured 33 ms per prompt
// token on the per-column kernel, one full weight stream per token).
// The staged input is row-major q8 blocks; the output is column-major
// [rightRows][leftRows] f32, so both advance by whole spans. Q8_0 rows
// take q8_0RowWarps warps each.
func launchQ8InputSpans(
	state *device.State,
	function boundKernel,
	storage dtype.Type,
	left, staged, output driver.DevicePtr,
	inner, leftRows, rightRows uint32,
) error {
	launchCount, err := q8InputMulMatLaunchCount(leftRows, 1)
	if err != nil {
		return err
	}
	// More than one warp a row only below q8_0SplitRowLimit rows, so the count stays a kernel word.
	rowWarps := q8_0RowWarps(inner, leftRows)
	inputStride := uint64(inner) / q8InputTraits().BlockSize * q8InputTraits().TypeSize
	outputStride := uint64(leftRows) * f32ScalarBytes()
	for start := uint32(0); start < rightRows; start += q8InputSpanColumns {
		columns := min(q8InputSpanColumns, rightRows-start)
		spanInput := staged + driver.DevicePtr(uint64(start)*inputStride)
		spanOutput := output + driver.DevicePtr(uint64(start)*outputStride)
		if storage == dtype.Q8_0 {
			err = launch1DABI(state, function, launchCount*rowWarps, &left, &spanInput, &spanOutput, &inner, &leftRows, &columns, &rowWarps)
		} else {
			err = launch1DABI(state, function, launchCount, &left, &spanInput, &spanOutput, &inner, &leftRows, &columns)
		}
		if err != nil {
			return err
		}
	}
	return nil
}

const (
	// q8_0SplitWarps: the warps that share a long Q8_0 row among few rows; it
	// divides the eight warps of the kernel's block (Q8_INPUT_BLOCK_WARPS).
	q8_0SplitWarps = uint32(4)
	// q8_0SplitRowLimit and q8_0SplitBlockFloor: fewer rows than this, of at
	// least that many blocks, share each row. A warp a row gave Flash-Next's
	// 320 hyper-connection rows of 320 blocks 40 blocks of the card's 114
	// multiprocessors (7.75 us, 450 GB/s); its 512- and 640-row products of
	// 80 blocks take about 3.5 us either way, bound by the launch. They trade a row's share of the card's
	// multiprocessors against the launch a product is bound by.
	q8_0SplitRowLimit   = uint32(2048)
	q8_0SplitBlockFloor = uint32(256)
)

// q8_0RowWarps returns the warps that share one weight row of
// mul_mat_q8_0_input_f32: q8_0SplitWarps for a long row among few rows,
// else one warp a row.
func q8_0RowWarps(inner, leftRows uint32) uint32 {
	if leftRows < q8_0SplitRowLimit && inner/uint32(q8InputTraits().BlockSize) >= q8_0SplitBlockFloor {
		return q8_0SplitWarps
	}
	return 1
}

func launchQ8InputQuantization(
	state *device.State,
	function boundKernel,
	input, output driver.DevicePtr,
	blocks uint32,
) error {
	threads := uint32(q8InputTraits().BlockSize)
	return launchGridABI(
		state, function,
		kernel.Grid1D(int(blocks)), kernel.Grid1D(int(threads)),
		&input, &output, &blocks,
	)
}

func launchWeightedRMSNorm(
	state *device.State,
	functions functionSet,
	q8Input *q8InputState,
	output *tensor.Tensor,
	fusion weightedRMSFusion,
	emitQ8 bool,
	pointers launchPointerFrame,
) error {
	attributes, ok := fusion.normalization.Attrs.(tensor.RMSNormAttributes)
	if !ok {
		return errors.New("invalid fused RMSNorm attributes")
	}
	width, rows, err := rowDimensions32(output.Shape)
	if err != nil {
		return err
	}
	input := pointers.input(0)
	weight := pointers.input(1)
	result := pointers.output()
	epsilon := attributes.Epsilon
	// A weight of several rows gives row r its row r mod weightRows.
	weightRows := uint32(max(fusion.weightRows, 1))
	if attributes.MMQ && width%4 == 0 && weightRows == 1 && fusion.bias == nil && !emitQ8 {
		var add driver.DevicePtr
		if fusion.addLeft != nil {
			input, add = pointers.input(2), pointers.input(3)
		}
		threads := 1024
		if width == 128 {
			threads = 256
		}
		return launchGridABI(state, functions[kernelMmqNormF32], kernel.Grid1D(int(rows)), kernel.Grid1D(threads),
			&input, &add, &weight, &result, &width, &epsilon)
	}
	if fusion.addLeft != nil {
		left, right := pointers.input(2), pointers.input(3)
		if emitQ8 {
			if q8Input == nil || q8Input.staging == 0 {
				return errors.New("weighted RMS add Q8 workspace is unavailable")
			}
			if err := launchNormalizationABI(
				state, functions[kernelWeightedRmsNormAddQ80F32], rows,
				&left, &right, &weight, &result, &q8Input.staging, &width, &rows, &epsilon,
			); err != nil {
				return err
			}
			q8Input.stagedNode = output
			return nil
		}
		return launchNormalizationABI(
			state, functions[kernelWeightedRmsNormAddF32], rows,
			&left, &right, &weight, &result, &width, &rows, &epsilon,
		)
	}
	if fusion.bias != nil {
		bias := pointers.input(2)
		return launchNormalizationABI(
			state, functions[kernelWeightedRmsNormBiasF32], rows,
			&input, &bias, &weight, &result, &width, &rows, &epsilon,
		)
	}
	if emitQ8 {
		if q8Input == nil || q8Input.staging == 0 {
			return errors.New("weighted RMS Q8 workspace is unavailable")
		}
		if err := launchNormalizationABI(
			state, functions[kernelWeightedRmsNormQ80F32], rows,
			&input, &weight, &result, &q8Input.staging, &width, &rows, &weightRows, &epsilon,
		); err != nil {
			return err
		}
		q8Input.stagedNode = output
		return nil
	}
	return launchNormalizationABI(
		state, functions[kernelWeightedRmsNormF32], rows,
		&input, &weight, &result, &width, &rows, &weightRows, &epsilon,
	)
}

// launchGELUTanh: one fused pass over the exact tanh-GELU chain; a non-nil
// bias folds the preceding rank-1 broadcast bias add.
func launchGELUTanh(
	state *device.State,
	functions functionSet,
	output *tensor.Tensor,
	fusion geluTanhFusion,
	pointers launchPointerFrame,
) error {
	count, err := elementCount32(output.Shape)
	if err != nil {
		return err
	}
	input := pointers.input(0)
	result := pointers.output()
	var bias driver.DevicePtr
	biasWidth := uint32(0)
	if fusion.bias != nil {
		bias = pointers.input(1)
		width, widthErr := uint32Checked(fusion.bias.Shape.Dims[0], "gelu_tanh bias width")
		if widthErr != nil {
			return widthErr
		}
		biasWidth = width
	}
	cubic, inner, half := fusion.cubicCoefficient, fusion.innerScale, fusion.halfScale
	return launch1DABI(
		state, functions[kernelGeluTanhExactF32], count,
		&input, &bias, &result, &cubic, &inner, &half, &biasWidth, &count,
	)
}

// launchLayerNormModulate: layer norm with the modulation epilogue fused
// into its write-back pass.
func launchLayerNormModulate(
	state *device.State,
	functions functionSet,
	blas *blasState,
	output *tensor.Tensor,
	fusion layerNormModulateFusion,
	pointers launchPointerFrame,
) error {
	attributes, ok := fusion.normalization.Attrs.(tensor.LayerNormAttributes)
	if !ok {
		return errors.New("invalid fused LayerNorm attributes")
	}
	width, rows, err := rowDimensions32(output.Shape)
	if err != nil {
		return err
	}
	input := pointers.input(0)
	scale := pointers.input(1)
	shift := pointers.input(2)
	epsilon := attributes.Epsilon
	if attributes.MMQ && !fusion.adaptive && !fusion.emitBF16 {
		result := pointers.output()
		return launchNormalizationABI(state, functions[kernelMmqLayerNormF32], rows, &input, &scale, &shift, &result, &width, &epsilon)
	}
	adaptive := uint32(0)
	if fusion.adaptive {
		adaptive = 1
	}
	if fusion.emitBF16 {
		need := uint64(width) * uint64(rows) * bf16ScalarBytes()
		if blas == nil || blas.staging == 0 || blas.stagingBytes < need {
			return errors.New("layer norm modulate BF16 staging is unavailable")
		}
		staged := blas.staging
		if err := launchNormalizationABI(
			state, functions[kernelLayerNormModulateBf16F32], rows,
			&input, &scale, &shift, &staged, &width, &rows, &epsilon, &adaptive,
		); err != nil {
			return err
		}
		blas.stagedNode, blas.stagedType, blas.stagedPtr = output, dtype.BF16, staged
		return nil
	}
	result := pointers.output()
	return launchNormalizationABI(
		state, functions[kernelLayerNormModulateF32], rows,
		&input, &scale, &shift, &result, &width, &rows, &epsilon, &adaptive,
	)
}

func launchAxisRoPE(
	state *device.State,
	functions functionSet,
	output *tensor.Tensor,
	fusion axisRoPEFusion,
	pointers launchPointerFrame,
	posPtrs [4]driver.DevicePtr,
) error {
	count, err := elementCount32(output.Shape)
	if err != nil {
		return err
	}
	pairCount := count / 2
	heads := uint32(output.Shape.Dims[1])
	tokens := uint32(output.Shape.Dims[2])
	input := pointers.input(0)
	result := pointers.output()
	c0, c1, c2 := fusion.channels[0], fusion.channels[1], fusion.channels[2]
	p0, p1, p2 := posPtrs[0], posPtrs[1], posPtrs[2]
	base := fusion.frequencyBase
	if part := fusion.packed; part != nil {
		layout := part.Attrs.(tensor.GroupSliceAttributes)
		offset, narrow := packedOffset(part, layout)
		input += offset
		stride, step := uint32(part.Inputs[0].Shape.Dims[0]), uint32(layout.Stride)
		weight, eps := pointers.input(1), fusion.normEpsilon
		return launchNormalizationABI(state, functions[kernelPackedRotaryF32], tokens,
			&input, &weight, &p0, &p1, &p2, &posPtrs[3], &result, &c0, &c1, &heads, &stride, &step, &base, &eps, &narrow)
	}
	if fusion.hasNorm {
		weight := pointers.input(1)
		var bias driver.DevicePtr
		if fusion.hasBias {
			bias = pointers.input(2)
		}
		eps := fusion.normEpsilon
		return launchNormalizationABI(
			state, functions[kernelWeightedRmsNormBiasRope3axisF32], tokens,
			&input, &bias, &weight, &p0, &p1, &p2, &result, &c0, &c1, &c2, &heads, &tokens, &base, &eps,
		)
	}
	return launch1DABI(
		state, functions[kernelRope3axisF32], pairCount,
		&input, &p0, &p1, &p2, &result, &c0, &c1, &c2, &heads, &tokens, &base, &pairCount,
	)
}

func launchGatedBiasAdd(
	state *device.State,
	functions functionSet,
	output *tensor.Tensor,
	fusion gatedBiasAddFusion,
	pointers launchPointerFrame,
	attributes []driver.DevicePtr,
) error {
	count, err := elementCount32(output.Shape)
	if err != nil {
		return err
	}
	width, err := uint32Checked(output.Shape.Dims[0], "gated_bias_add width")
	if err != nil {
		return err
	}
	residual := pointers.input(0)
	projection := pointers.input(1)
	var bias, gate driver.DevicePtr
	next := 2
	if fusion.hasBias {
		bias = pointers.input(next)
		next++
	}
	if fusion.hasGate {
		gate = pointers.input(next)
	}
	var gateRows, shiftRows driver.DevicePtr
	if fusion.gateRows != 0 {
		gateRows = attributes[fusion.gateRows]
	}
	if fusion.shiftRows != 0 {
		shiftRows = attributes[fusion.shiftRows]
	}
	result := pointers.output()
	return launch1DABI(
		state, functions[kernelGatedBiasAddF32], count,
		&residual, &projection, &bias, &gate, &result, &width, &count, &gateRows, &shiftRows,
	)
}

func bf16GeluLinearStagingBytes(operands []*tensor.Tensor) (uint64, error) {
	inner, rows, tokens := operands[0].Shape.Dims[0], operands[0].Shape.Dims[1], operands[1].Shape.Dims[1]
	if inner > math.MaxInt32 || rows > math.MaxInt32 || tokens > math.MaxInt32 ||
		inner*tokens > math.MaxUint32 || rows*tokens > math.MaxUint32 {
		return 0, errors.New("BF16 GELU linear dimensions exceed cuBLAS or packing limits")
	}
	actSpan := (bf16LinearSpan(inner*tokens) + deviceAllocationAlignment - 1) / deviceAllocationAlignment * deviceAllocationAlignment
	return actSpan + ltGemmWorkspaceBytes + bf16LinearSpan(rows) + bf16LinearSpan(rows*tokens), nil
}

func launchBF16GeluLinear(
	state *device.State,
	functions functionSet,
	blas *blasState,
	node *tensor.Tensor,
	fusion bf16GeluLinearFusion,
	pointers launchPointerFrame,
) error {
	operands := fusion.projection.Inputs
	bytes, err := bf16GeluLinearStagingBytes(operands)
	if err != nil {
		return err
	}
	if blas == nil || blas.lt == 0 || blas.staging == 0 || blas.stagingBytes < bytes {
		return errors.New("BF16 GELU linear staging is unavailable")
	}
	inner, rows, tokens := uint32(operands[0].Shape.Dims[0]), uint32(operands[0].Shape.Dims[1]), uint32(operands[1].Shape.Dims[1])
	weight, inputNode := pointers.input(0), operands[1]
	bias := pointers.input(2)
	if uint64(weight)%bf16LinearAlignment != 0 {
		return errors.New("BF16 GELU linear weight requires 16-byte alignment")
	}
	activation := blas.staging
	if blas.stagedNode == inputNode && blas.stagedType == dtype.BF16 && blas.stagedPtr == blas.staging {
		// Activation was already emitted into blas.staging by LayerNormModulate.
	} else {
		input := pointers.input(1)
		count := inner * tokens
		if err := launch1DABI(state, functions[kernelF32ToBf16], count, &input, &activation, &count); err != nil {
			return err
		}
	}
	actSpan := (bf16LinearSpan(uint64(inner)*uint64(tokens)) + deviceAllocationAlignment - 1) / deviceAllocationAlignment * deviceAllocationAlignment
	workspace := activation + driver.DevicePtr(actSpan)
	packedBias := workspace + driver.DevicePtr(ltGemmWorkspaceBytes)
	packedOutput := packedBias + driver.DevicePtr(bf16LinearSpan(uint64(rows)))
	if err := launch1DABI(state, functions[kernelF32ToBf16], rows, &bias, &packedBias, &rows); err != nil {
		return err
	}
	if state.Profile != nil {
		state.Profile.SetWork(productWork(rows, tokens, inner, rows, dtype.BF16, dtype.BF16))
	}
	if err := runExternalCall(state, traceTagBF16Matmul, func() error {
		plan, err := blas.matmulPlan(inner, rows, tokens, matmulBF16GeluBias)
		if err != nil {
			return err
		}
		return blas.library.Matmul(blas.lt, plan, weight, activation, packedOutput, packedBias, workspace, ltGemmWorkspaceBytes, state.Stream)
	}, uint64(weight), uint64(activation), uint64(packedOutput), uint64(rows), uint64(tokens), uint64(inner), uint64(bias)); err != nil {
		return err
	}
	blas.stagedNode, blas.stagedType, blas.stagedPtr = node, dtype.BF16, packedOutput
	return nil
}

func launchActivatedGate(
	state *device.State,
	functions functionSet,
	q8Input *q8InputState,
	output *tensor.Tensor,
	fusion activatedGateFusion,
	emitQ8 bool,
	pointers launchPointerFrame,
) error {
	count, err := elementCount32(output.Shape)
	if err != nil {
		return err
	}
	gate, up, result := pointers.input(0), pointers.input(1), pointers.output()
	kind := uint32(fusion.kind)
	if !emitQ8 {
		return launch1DABI(
			state, functions[kernelActivatedGateF32], count,
			&gate, &up, &result, &kind, &count,
		)
	}
	if q8Input == nil || q8Input.staging == 0 || uint64(count)%q8InputTraits().BlockSize != 0 {
		return errors.New("activated-gate Q8 workspace is unavailable")
	}
	blocks := count / uint32(q8InputTraits().BlockSize)
	threads := uint32(q8InputTraits().BlockSize)
	if err := launchGridABI(
		state, functions[kernelActivatedGateQ80F32],
		kernel.Grid1D(int(blocks)), kernel.Grid1D(int(threads)),
		&gate, &up, &result, &q8Input.staging, &kind, &count,
	); err != nil {
		return err
	}
	q8Input.stagedNode = output
	return nil
}

// launchStreamSum writes each token's scaled sum of its streams, with the
// activated gate folded in where the fusion has one, and its Q8_0 blocks
// where a product reads them.
func launchStreamSum(
	state *device.State,
	functions functionSet,
	q8Input *q8InputState,
	output *tensor.Tensor,
	fusion streamSumFusion,
	emitQ8 bool,
	pointers launchPointerFrame,
) error {
	count, err := elementCount32(output.Shape)
	if err != nil {
		return err
	}
	width, streams := uint32(fusion.width), uint32(fusion.streams)
	if uint64(width) != fusion.width || uint64(streams) != fusion.streams || uint64(count)*fusion.streams > math.MaxUint32 {
		return errors.New("stream sum exceeds uint32 indexing")
	}
	var gate driver.DevicePtr
	values, result := pointers.input(0), pointers.output()
	if fusion.gate != nil {
		gate, values = pointers.input(0), pointers.input(1)
	}
	kind, scale := uint32(fusion.kind), fusion.scale
	if !emitQ8 {
		return launch1DABI(state, functions[kernelStreamSumF32], count, &gate, &values, &result, &kind, &width, &streams, &scale, &count)
	}
	if q8Input == nil || q8Input.staging == 0 || uint64(count)%q8InputTraits().BlockSize != 0 {
		return errors.New("stream-sum Q8 workspace is unavailable")
	}
	blocks, threads := count/uint32(q8InputTraits().BlockSize), uint32(q8InputTraits().BlockSize)
	if err := launchGridABI(
		state, functions[kernelStreamSumQ80F32],
		kernel.Grid1D(int(blocks)), kernel.Grid1D(int(threads)),
		&gate, &values, &result, &q8Input.staging, &kind, &width, &streams, &scale, &count,
	); err != nil {
		return err
	}
	q8Input.stagedNode = output
	return nil
}

// The operands of a stream-combine fusion, in order.
const (
	streamCombineResidual = iota
	streamCombineCurrent
	streamCombineGate
)

// launchStreamCombine writes residual + current*gate over every stream of
// every token, the gate's scaled sigmoid folded in where the fusion has one.
func launchStreamCombine(
	state *device.State,
	functions functionSet,
	output *tensor.Tensor,
	fusion streamCombineFusion,
	pointers launchPointerFrame,
) error {
	count, err := elementCount32(output.Shape)
	if err != nil {
		return err
	}
	width, streams := uint32(output.Shape.Dims[0]), uint32(output.Shape.Dims[1])
	residual, current, gate, result := pointers.input(streamCombineResidual), pointers.input(streamCombineCurrent),
		pointers.input(streamCombineGate), pointers.output()
	scaled := kernelBool(fusion.scaled)
	inner, outer := fusion.inner, fusion.outer
	return launch1DABI(state, functions[kernelStreamCombineF32], count,
		&residual, &current, &gate, &result, &width, &streams, &scaled, &inner, &outer, &count)
}

// launchScaledActivation writes the activation of the scaled input, and its
// Q8_0 blocks where a product reads them.
func launchScaledActivation(
	state *device.State,
	functions functionSet,
	q8Input *q8InputState,
	output *tensor.Tensor,
	fusion scaledActivationFusion,
	emitQ8 bool,
	pointers launchPointerFrame,
) error {
	count, err := elementCount32(output.Shape)
	if err != nil {
		return err
	}
	input, result := pointers.input(0), pointers.output()
	kind, scale := uint32(fusion.kind), fusion.scale
	if !emitQ8 {
		return launch1DABI(state, functions[kernelScaledActivationF32], count, &input, &result, &kind, &scale, &count)
	}
	if q8Input == nil || q8Input.staging == 0 || uint64(count)%q8InputTraits().BlockSize != 0 {
		return errors.New("scaled-activation Q8 workspace is unavailable")
	}
	blocks, threads := count/uint32(q8InputTraits().BlockSize), uint32(q8InputTraits().BlockSize)
	if err := launchGridABI(
		state, functions[kernelScaledActivationQ80F32],
		kernel.Grid1D(int(blocks)), kernel.Grid1D(int(threads)),
		&input, &result, &q8Input.staging, &kind, &scale, &count,
	); err != nil {
		return err
	}
	q8Input.stagedNode = output
	return nil
}

func launchWeightedRMSGate(
	state *device.State,
	functions functionSet,
	q8Input *q8InputState,
	output *tensor.Tensor,
	fusion weightedRMSGateFusion,
	emitQ8 bool,
	pointers launchPointerFrame,
) error {
	attributes, ok := fusion.normalization.Attrs.(tensor.RMSNormAttributes)
	if !ok {
		return errors.New("invalid fused gated RMSNorm attributes")
	}
	width, rows, err := rowDimensions32(output.Shape)
	if err != nil {
		return err
	}
	left := pointers.input(0)
	right := left
	useAdd := uint32(0)
	if fusion.addLeft != nil {
		left, right = pointers.input(3), pointers.input(4)
		useAdd = 1
	}
	gate := pointers.input(1)
	weight := pointers.input(2)
	result := pointers.output()
	kind := uint32(fusion.kind)
	epsilon := attributes.Epsilon
	if !emitQ8 {
		return launchNormalizationABI(
			state, functions[kernelWeightedRmsGateF32], rows,
			&left, &right, &gate, &weight, &result,
			&kind, &useAdd, &width, &rows, &epsilon,
		)
	}
	if q8Input == nil || q8Input.staging == 0 || width%uint32(q8InputTraits().BlockSize) != 0 {
		return errors.New("weighted RMS gate Q8 workspace is unavailable")
	}
	if err := launchNormalizationABI(
		state, functions[kernelWeightedRmsGateQ80F32], rows,
		&left, &right, &gate, &weight, &result, &q8Input.staging,
		&kind, &useAdd, &width, &rows, &epsilon,
	); err != nil {
		return err
	}
	q8Input.stagedNode = output
	return nil
}

func launchBF16ProjAdd(
	state *device.State,
	functions functionSet,
	output *tensor.Tensor,
	fusion bf16ProjAddFusion,
	pointers launchPointerFrame,
) error {
	leftNode := fusion.projection.Inputs[0]
	inner, err := uint32Checked(leftNode.Shape.Dims[0], "BF16 projection inner dimension")
	if err != nil {
		return err
	}
	rows, err := uint32Checked(leftNode.Shape.Dims[1], "BF16 projection row count")
	if err != nil {
		return err
	}
	launchCount, err := bf16MulMatLaunchCount(rows, 1)
	if err != nil {
		return err
	}
	left := pointers.input(0)
	right := pointers.input(1)
	addend := pointers.input(2)
	result := pointers.output()
	return launch1DABI(
		state, functions[kernelMulMatBf16AddF32], launchCount,
		&left, &right, &addend, &result, &inner, &rows,
	)
}

func launchBF16Gate(
	state *device.State,
	functions functionSet,
	output *tensor.Tensor,
	fusion bf16GateFusion,
	pointers launchPointerFrame,
) error {
	gateNode := fusion.gate.Inputs[0]
	inner, err := uint32Checked(gateNode.Shape.Dims[0], "BF16 gate inner dimension")
	if err != nil {
		return err
	}
	rows, err := uint32Checked(gateNode.Shape.Dims[1], "BF16 gate row count")
	if err != nil {
		return err
	}
	launchCount, err := bf16MulMatLaunchCount(rows, 1)
	if err != nil {
		return err
	}
	gate := pointers.input(0)
	up := pointers.input(1)
	right := pointers.input(2)
	result := pointers.output()
	kind := uint32(fusion.kind)
	return launch1DABI(
		state, functions[kernelMulMatBf16GateF32], launchCount,
		&gate, &up, &right, &result, &inner, &rows, &kind,
	)
}

func launchBF16Append(
	state *device.State,
	functions functionSet,
	node *tensor.Tensor,
	fusion bf16AppendFusion,
	pointers launchPointerFrame,
	attributePointer driver.DevicePtr,
) error {
	attributes, ok := node.Attrs.(tensor.CacheAppendAttributes)
	if !ok || attributes.Axis+1 != uint32(node.Shape.Rank) {
		return errors.New("invalid fused cache append attributes")
	}
	output := pointers.output()
	left := pointers.input(0)
	if output != left {
		leftCount, err := elementCount32(node.Inputs[0].Shape)
		if err != nil {
			return err
		}
		if err := launch1DABI(
			state, functions[kernelCopyF32], leftCount, &left, &output, &leftCount,
		); err != nil {
			return err
		}
	}
	leftNode := fusion.projection.Inputs[0]
	inner, err := uint32Checked(leftNode.Shape.Dims[0], "BF16 append inner dimension")
	if err != nil {
		return err
	}
	rows, err := uint32Checked(leftNode.Shape.Dims[1], "BF16 append row count")
	if err != nil {
		return err
	}
	innerElements := uint64(1)
	for dimension := uint32(0); dimension < attributes.Axis; dimension++ {
		if innerElements > math.MaxUint64/node.Shape.Dims[dimension] {
			return errors.New("fused cache append offset overflows")
		}
		innerElements *= node.Shape.Dims[dimension]
	}
	appendInner, err := uint32Checked(innerElements, "fused cache append inner size")
	if err != nil {
		return err
	}
	offsetPointer := attributePointer
	if offsetPointer == 0 {
		return errors.New("fused cache append offset storage is unavailable")
	}
	launchCount, err := bf16MulMatLaunchCount(rows, 1)
	if err != nil {
		return err
	}
	weight := pointers.input(1)
	right := pointers.input(2)
	return launch1DABI(
		state, functions[kernelMulMatBf16AppendF32], launchCount,
		&weight, &right, &output, &offsetPointer, &inner, &rows, &appendInner,
	)
}

func launchBF16ArgmaxPartials(
	state *device.State,
	functions functionSet,
	projection *tensor.Tensor,
	pointers launchPointerFrame,
) error {
	leftNode := projection.Inputs[0]
	inner, err := uint32Checked(leftNode.Shape.Dims[0], "BF16 argmax inner dimension")
	if err != nil {
		return err
	}
	rows, err := uint32Checked(leftNode.Shape.Dims[1], "BF16 argmax row count")
	if err != nil {
		return err
	}
	partialCount, ok := q8ArgmaxPartialCount(uint64(rows))
	if !ok {
		return errors.New("BF16 argmax partial count exceeds uint32")
	}
	left := pointers.input(0)
	right := pointers.input(1)
	partials := pointers.output()
	const threads = uint32(q8ArgmaxWarpsPerBlock * 32)
	return launchGridABI(
		state, functions[kernelMulMatBf16ArgmaxPartialsF32],
		kernel.Grid1D(int(partialCount)), kernel.Grid1D(int(threads)),
		&left, &right, &partials, &inner, &rows,
	)
}

func launchRopeAppend(
	state *device.State,
	functions functionSet,
	node *tensor.Tensor,
	fusion ropeAppendFusion,
	pointers launchPointerFrame,
	positions driver.DevicePtr,
) error {
	appendAttributes, ok := node.Attrs.(tensor.CacheAppendAttributes)
	if !ok || appendAttributes.Axis+1 != uint32(node.Shape.Rank) {
		return errors.New("invalid fused cache append attributes")
	}
	ropeAttributes, ok := fusion.rope.Attrs.(tensor.RoPEAttributes)
	if !ok {
		return errors.New("invalid fused RoPE attributes")
	}
	output := pointers.output()
	left := pointers.input(0)
	if output != left {
		leftCount, err := elementCount32(node.Inputs[0].Shape)
		if err != nil {
			return err
		}
		if err := launch1DABI(
			state, functions[kernelCopyF32], leftCount, &left, &output, &leftCount,
		); err != nil {
			return err
		}
	}
	count, err := elementCount32(fusion.rope.Shape)
	if err != nil {
		return err
	}
	width, err := uint32Checked(fusion.rope.Shape.Dims[0], "fused RoPE width")
	if err != nil {
		return err
	}
	heads, err := uint32Checked(fusion.rope.Shape.Dims[1], "fused RoPE heads")
	if err != nil {
		return err
	}
	tokens, err := uint32Checked(fusion.rope.Shape.Dims[2], "fused RoPE tokens")
	if err != nil {
		return err
	}
	innerElements := uint64(1)
	for dimension := uint32(0); dimension < appendAttributes.Axis; dimension++ {
		if innerElements > math.MaxUint64/node.Shape.Dims[dimension] {
			return errors.New("fused cache append offset overflows")
		}
		innerElements *= node.Shape.Dims[dimension]
	}
	inner, err := uint32Checked(innerElements, "fused cache append inner size")
	if err != nil {
		return err
	}
	input := pointers.input(1)
	var frequencyFactors driver.DevicePtr
	if len(fusion.rope.Inputs) == 2 {
		frequencyFactors = pointers.input(2)
	}
	if positions == 0 {
		return errors.New("fused RoPE position storage is unavailable")
	}
	if pointers.attribute == 0 {
		return errors.New("fused cache append offset storage is unavailable")
	}
	rotary := ropeAttributes.RotaryDimensions
	frequencyBase := ropeAttributes.FrequencyBase
	frequencyScale := ropeAttributes.FrequencyScale
	originalContext := ropeAttributes.OriginalContext
	extFactor := ropeAttributes.ExtFactor
	attentionFactor := ropeAttributes.AttentionFactor
	betaFast := ropeAttributes.BetaFast
	betaSlow := ropeAttributes.BetaSlow
	function := functions[kernelRopeAppendNormalF32]
	if fusion.rope.Op == tensor.OpRoPENeoX {
		function = functions[kernelRopeAppendNeoxF32]
	}
	return launch1DABI(
		state, function, count,
		&input, &positions, &frequencyFactors, &output, &pointers.attribute, &inner,
		&width, &heads, &tokens, &rotary,
		&frequencyBase, &frequencyScale, &originalContext, &extFactor, &attentionFactor,
		&betaFast, &betaSlow, &count,
	)
}

const (
	q8ArgmaxWarpsPerBlock = uint64(8)
	q8ArgmaxPartialValues = uint64(2)
)

func q8ArgmaxPartialCount(rows uint64) (uint32, bool) {
	count := (rows + q8ArgmaxWarpsPerBlock - 1) / q8ArgmaxWarpsPerBlock
	return uint32(count), count <= math.MaxUint32
}

func launchQ8ArgmaxPartials(
	state *device.State,
	functions functionSet,
	q8Input *q8InputState,
	projection *tensor.Tensor,
	pointers launchPointerFrame,
) error {
	leftNode, rightNode := projection.Inputs[0], projection.Inputs[1]
	inner, err := uint32Checked(leftNode.Shape.Dims[0], "Q8 argmax inner dimension")
	if err != nil {
		return err
	}
	rows, err := uint32Checked(leftNode.Shape.Dims[1], "Q8 argmax row count")
	if err != nil {
		return err
	}
	if q8Input == nil || q8Input.staging == 0 {
		return errors.New("Q8 argmax input workspace is unavailable")
	}
	right := pointers.input(1)
	if q8Input.stagedNode != rightNode {
		blocks := uint64(inner) / q8InputTraits().BlockSize
		if blocks > math.MaxUint32 {
			return errors.New("Q8 argmax input block count exceeds uint32")
		}
		if err := launchQ8InputQuantization(
			state, functions[kernelQuantizeQ80InputF32], right, q8Input.staging, uint32(blocks),
		); err != nil {
			return err
		}
		q8Input.stagedNode = rightNode
	}
	left, partials := pointers.input(0), pointers.output()
	partialCount, ok := q8ArgmaxPartialCount(uint64(rows))
	if !ok {
		return errors.New("Q8 argmax partial count exceeds uint32")
	}
	threads := uint32(q8ArgmaxWarpsPerBlock * q8InputTraits().BlockSize)
	return launchGridABI(
		state, functions[kernelMulMatQ80InputArgmaxPartialsF32],
		kernel.Grid1D(int(partialCount)), kernel.Grid1D(int(threads)),
		&left, &q8Input.staging, &partials, &inner, &rows,
	)
}

func launchQ8ArgmaxReduction(
	state *device.State,
	functions functionSet,
	projection, selection *tensor.Tensor,
	pointers launchPointerFrame,
) error {
	rows, err := uint32Checked(projection.Shape.Dims[0], "Q8 argmax row count")
	if err != nil {
		return err
	}
	partialCount, ok := q8ArgmaxPartialCount(uint64(rows))
	if !ok {
		return errors.New("Q8 argmax partial count exceeds uint32")
	}
	partials, output := pointers.input(0), pointers.output()
	return launchGridABI(
		state, functions[kernelArgmaxQ80InputPartialsF32],
		kernel.Grid1D(1), kernel.DefaultBlock1D(),
		&partials, &output, &partialCount,
	)
}

// q8InputSpanColumns: input columns one warp serves per weight read in
// the q8-input mul_mat kernels and mul_mat_f32 — mirrors the kernels'
// Q8_INPUT_SPAN_MAX and bounds the speculation verify batch; wider
// prefills chunk into spans of this width (launchQ8InputSpans) or take
// cuBLAS (F32).
const q8InputSpanColumns = 8

// q8InputMulMatKernels names the q8-input path per storage type: the
// right operand quantizes once to q8 blocks and the weight dot products
// run integer dp4a, decode and prefill alike. Types without an entry
// keep the float path.
var q8InputMulMatKernels = map[dtype.Type]kernelFunctionID{
	dtype.Q8_0: kernelMulMatQ80InputF32,
	dtype.Q4K:  kernelMulMatQ4KInputF32,
	dtype.Q5K:  kernelMulMatQ5KInputF32,
	dtype.Q6K:  kernelMulMatQ6KInputF32,
}

// kQuantProducts are the K-quants whose products of one to eight columns, a decode token's and a verify window's,
// take Strata's native MMVQ by its GGML type: it reads a weight once for every column, where the q8-input span
// kernels repeat their activation loads and dots column by column (on Qwen3.8-27B's Q6_K shapes out of cache, 77 to
// 82 us at one column and 84 to 90 at four against 107 to 133 and 145 to 169). One kernel for a column and for eight
// keeps each column of a window bitwise its token's.
var kQuantProducts = map[dtype.Type]int{dtype.Q4K: strataGGMLQ4K, dtype.Q5K: strataGGMLQ5K, dtype.Q6K: strataGGMLQ6K}

// The MMQ reference uses native Q8_1 activation quantization for single-token Q8_0 decode.
func nativeActivationProduct(node *tensor.Tensor) (int, bool) {
	inner, columns := node.Inputs[1].Shape.Dims[0], node.Inputs[1].Shape.Dims[1]
	if node.Inputs[0].Type == dtype.Q8_0 && columns == 1 && node.Attrs.(tensor.MulMatAttributes).Compute == tensor.MulMatComputeMMQ {
		return strataGGMLQ8_0, strataNativeExtentFits(inner, columns)
	}
	return kQuantNativeProduct(node.Inputs[0].Type, inner, columns)
}

// kQuantNativeProduct reports the native MMVQ's storage code for a product it takes: a K-quant product of at most
// q8InputSpanColumns columns whose flattened extent its kernels can count. A larger one keeps the span kernels.
func kQuantNativeProduct(storage dtype.Type, inner, columns uint64) (int, bool) {
	ggml, routed := kQuantProducts[storage]
	return ggml, routed && columns <= q8InputSpanColumns && strataNativeExtentFits(inner, columns)
}

// launchKQuantProduct is a K-quant product of one to eight columns through Strata's native MMVQ: the columns quantized
// to q8_1 blocks once a source in the run's q8_1 staging (q8InputState.q81), then every column in one read of the
// weight.
func launchKQuantProduct(
	state *device.State,
	functions functionSet,
	q8Input *q8InputState,
	ggml int,
	rightNode *tensor.Tensor,
	left, right, output driver.DevicePtr,
	inner, leftRows, rightRows uint32,
) error {
	if inner > math.MaxInt32 || leftRows > math.MaxInt32 {
		return errors.New("the K-quant product shape exceeds int32")
	}
	if source := q8Source(rightNode); q8Input.stagedQ81 != source {
		if err := launchStrataNativeQuantizeQ81(state, functions, right, q8Input.q81, int32(inner), int32(rightRows)); err != nil {
			return err
		}
		q8Input.stagedQ81 = source
	}
	return launchStrataNativeMMVQ(state, functions, ggml, left, q8Input.q81, output, int32(inner), int32(leftRows), int32(rightRows))
}

// q8InputKernel selects products allowed to round an F32 input to Q8.
// Planning, fusion and launch must agree even when an exact product shares
// its source or workspace with a native product.
func q8InputKernel(node *tensor.Tensor) (kernelFunctionID, bool) {
	if node == nil || node.Op != tensor.OpMulMat || len(node.Inputs) != tensor.PairedExtent {
		return 0, false
	}
	attrs, ok := node.Attrs.(tensor.MulMatAttributes)
	if ok && attrs.Compute == tensor.MulMatComputeMMQ {
		switch node.Inputs[0].Type {
		case dtype.Q8_0:
			return kernelMmqProductF32, true
		case dtype.Q6K:
			return kernelMulMatQ6KInputF32, true
		}
	}
	if !ok || attrs.StageQ8 || attrs.Compute != tensor.MulMatComputeNativeTensorCore {
		return 0, false
	}
	// Only shapes measured on the packed panel. All five pairs won
	// throughout the span range (the vocabulary projection was measured
	// only at 11 and 12). At 12 columns the 12288-row projection took
	// 46.77 us against 82.11 on the 4090 D. Its first five-pair loss
	// to staging was at 119, but staged F16 prompts already start at 32
	// and must keep their precision. Long split-warp rows stay on dp4a.
	if node.Inputs[0].Type == dtype.Q8_0 {
		k, rows, columns := node.Inputs[0].Shape.Dims[0], node.Inputs[0].Shape.Dims[1], node.Inputs[1].Shape.Dims[1]
		if columns > q8InputSpanColumns && columns < uint64(quantStagedColumnFloor) {
			switch {
			case k == 4096 && (rows == 1024 || rows == 4096 || rows == 8192 || rows == 12288),
				k == 12288 && rows == 4096,
				k == 4096 && rows == 248320 && (columns == 11 || columns == 12):
				return kernelMidQ8ProductF32, true
			}
		}
	}
	kernel, ok := q8InputMulMatKernels[node.Inputs[0].Type]
	return kernel, ok
}

// launchMMQ uses 128-square tiles of four 64-square blocks. The reference spreads the K dimension over the device
// unless the final wave already uses at least 90 percent of the available multiprocessors. A product with no more
// blocks than multiprocessors takes a warp in each block for each piece that spread can cut its tile into, one more
// than the boundaries that fall in a tile, up to the bundle's block width, and a tile cut finer takes its pieces in
// rounds: on a 4090 D a sixteen-row prompt's product waited 176 microseconds on one warp's walk of the whole inner
// dimension and takes 93 with the pieces at once, while a product of more blocks than multiprocessors, as 512 rows by
// 2560 make, took a fifth longer with them. The prompt is quantized a bundle's block of warps at a time.
func launchMMQ(state *device.State, functions functionSet, workspace *q8InputState, left, right, output driver.DevicePtr, inner, m, n uint32) error {
	const tile = 128
	tiles := uint64((m-1)/tile+1) * uint64((n-1)/tile+1)
	blocks := uint64(inner/32) * uint64(n)
	if blocks > math.MaxUint32 || tiles*uint64(inner/32) > math.MaxUint32 || (n-1)/64 >= math.MaxUint16 {
		return errors.New("MMQ product exceeds CUDA tile limits")
	}
	if workspace.processors == 0 {
		sm, _, err := state.Driver.DeviceProfile(state.Device)
		if err != nil {
			return err
		}
		workspace.processors = uint64(sm)
	}
	sm := workspace.processors
	waves := (tiles + sm - 1) / sm
	partitions := uint32(tiles)
	if 100*tiles < 90*waves*sm {
		partitions = uint32(min(sm, tiles*uint64((inner-1)/256+1)))
	}
	warp := uint32(kernel.WarpThreads())
	wide := uint32(kernel.DefaultThreads()) / warp
	if err := quantizeMMQ(state, functions, workspace, right, blocks); err != nil {
		return err
	}
	grid := driver.Dim3{X: (m-1)/64 + 1, Y: (n-1)/64 + 1, Z: 1}
	pieces := uint32(1)
	if uint64(grid.X)*uint64(grid.Y) <= sm {
		pieces = min((partitions-1)/uint32(tiles)+2, wide)
	}
	return launchGridABI(state, functions[kernelMmqProductF32], grid, kernel.Grid1D(int(pieces*warp)),
		&left, &workspace.staging, &output, &inner, &m, &n, &partitions)
}

// Four warps per block read sixteen rows by sixteen columns. The
// untiled suffix reuses the same quantized prompt and reduction order.
func launchMMQPromptQ6(state *device.State, functions functionSet, left, staged, output driver.DevicePtr, inner, rows, columns uint32) error {
	const tile = 16
	if rows%4 == 0 && columns >= tile && columns/tile <= math.MaxUint16 {
		grid := driver.Dim3{X: (rows-1)/tile + 1, Y: columns / tile, Z: 1}
		if err := launchGridABI(state, functions[kernelMmqQ6PromptF32], grid, kernel.Grid1D(4*kernel.WarpThreads()),
			&left, &staged, &output, &inner, &rows, &columns); err != nil {
			return err
		}
		full := columns / tile * tile
		if full == columns {
			return nil
		}
		staged += driver.DevicePtr(uint64(full) * uint64(inner) / q8InputTraits().BlockSize * q8InputTraits().TypeSize)
		output += driver.DevicePtr(uint64(full) * uint64(rows) * f32ScalarBytes())
		columns -= full
	}
	return launchQ8InputSpans(state, functions[kernelMulMatQ6KInputF32], dtype.Q6K, left, staged, output, inner, rows, columns)
}

func quantizeMMQ(state *device.State, functions functionSet, workspace *q8InputState, right driver.DevicePtr, blocks uint64) error {
	if blocks == 0 || blocks > math.MaxUint32 {
		return errors.New("MMQ activation block count outside CUDA limits")
	}
	staged := uint32(blocks)
	// A span product sharing the input uses a different quantizer.
	workspace.stagedNode = nil
	wide := uint32(kernel.DefaultThreads() / kernel.WarpThreads())
	return launchGridABI(state, functions[kernelMmqQuantizeF32], kernel.Grid1D(int((staged-1)/wide+1)), kernel.DefaultBlock1D(),
		&right, &workspace.staging, &staged)
}

// launchQuantMulMatSpans splits columns without changing individual dot products.
func launchQuantMulMatSpans(
	state *device.State,
	function boundKernel,
	storage dtype.Type,
	left, right, output driver.DevicePtr,
	inner, leftRows, rightRows uint32,
) error {
	capacity, err := quantMulMatSpanRows(storage, leftRows)
	if err != nil {
		return err
	}
	for start := uint32(0); start < rightRows; {
		rows := min(capacity, rightRows-start)
		count, err := quantMulMatLaunchCount(storage, leftRows, rows)
		if err != nil {
			return err
		}
		input := right + driver.DevicePtr(uint64(start)*uint64(inner)*f32ScalarBytes())
		result := output + driver.DevicePtr(uint64(start)*uint64(leftRows)*f32ScalarBytes())
		if err := launch1DABI(state, function, count, &left, &input, &result, &inner, &leftRows, &rows); err != nil {
			return err
		}
		start += rows
	}
	return nil
}

// quantMulMatSpanRows bounds each launch by the kernel's uint32 thread index.
func quantMulMatSpanRows(storage dtype.Type, leftRows uint32) (uint32, error) {
	count, err := quantMulMatLaunchCount(storage, leftRows, 1)
	if err != nil {
		return 0, err
	}
	if count == 0 {
		return 0, errors.New("quantized mul_mat has no output rows")
	}
	rows := uint32(math.MaxUint32) / count
	if storage == dtype.Q8_0 {
		rows *= 4 // Four input vectors per warp in the Q8_0 kernel.
	}
	return rows, nil
}

// errLaunchExceedsWord is a quantized product whose launch, a warp for each row and channel, counts past a launch word's
// uint32: a kernel that tiles it takes it instead.
var errLaunchExceedsWord = errors.New("quantized mul_mat launch size exceeds uint32")

// quantMulMatLaunchCount assigns one warp per output, or four inputs for Q8_0.
func quantMulMatLaunchCount(storage dtype.Type, leftRows, rightRows uint32) (uint32, error) {
	const (
		dotProductThreads = uint32(32)
		q8VectorsPerWarp  = uint32(4)
	)
	warps := uint64(leftRows) * uint64(rightRows)
	if storage == dtype.Q8_0 {
		rightTiles := (rightRows-1)/q8VectorsPerWarp + 1
		warps = uint64(leftRows) * uint64(rightTiles)
	}
	if warps > uint64(math.MaxUint32/dotProductThreads) {
		return 0, errLaunchExceedsWord
	}
	return uint32(warps) * dotProductThreads, nil
}

func launchNormalizationABI(
	state *device.State,
	function boundKernel,
	rows uint32,
	arguments ...any,
) error {
	if rows == 0 {
		return nil
	}
	const threads = uint32(256)
	return launchGridABI(
		state, function,
		kernel.Grid1D(int(rows)), kernel.Grid1D(int(threads)),
		arguments...,
	)
}
