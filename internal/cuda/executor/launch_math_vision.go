package executor

import (
	"errors"
	"fmt"
	"math"

	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/kernel"
	"overgo/internal/tensor"
)

// Torch group_norm_kernel.cu selects one warp below 512 values.
// Keep this reduction geometry with the pinned Welford arithmetic.
const (
	groupReductionThreads = uint32(512)
	groupWarpThreads      = uint32(32)
	// groupNormGroupedThreads: the block that normalizes one group's values.
	groupNormGroupedThreads = uint32(256)
	// samAttentionGroupedThreads: the block that scores one query's keys;
	// samAttentionGroupedMaxTokens bounds the keys whose scores its shared
	// memory holds, f32Words bytes each.
	samAttentionGroupedThreads   = uint32(256)
	samAttentionGroupedMaxTokens = uint32(8192)
	f32Words                     = uint32(4)
)

func launchMathVision(
	state *device.State,
	functions functionSet,
	blas *blasState,
	_ *q8InputState,
	node *tensor.Tensor,
	_ tensor.Attributes,
	pointers launchPointerFrame,
) error {
	output := pointers.output()
	switch node.Op {
	case tensor.OpLoRAMerge:
		if len(node.Inputs) != 3 {
			return fmt.Errorf("LoRA merge has %d inputs, want 3", len(node.Inputs))
		}
		count := shapeCount32(node.Shape)
		inner, rows := uint32(node.Shape.Dims[0]), uint32(node.Shape.Dims[1])
		rank := uint32(node.Inputs[1].Shape.Dims[1])
		groups := uint32(1)
		if node.Shape.Rank == 3 {
			groups = uint32(node.Shape.Dims[2])
		}
		base, a, b := pointers.input(0), pointers.input(1), pointers.input(2)
		scale := node.Attrs.(tensor.LoRAMergeAttributes).Scale
		return launch1DABI(
			state, functions[kernelLoraMergeF32], count,
			&base, &a, &b, &output, &inner, &rows, &rank, &groups, &scale, &count,
		)
	case tensor.OpAdd, tensor.OpMultiply, tensor.OpDivide:
		count := shapeCount32(node.Shape)
		left := pointers.input(0)
		right := pointers.input(1)
		if node.Inputs[0].Shape.Equal(node.Shape) && node.Inputs[1].Shape.Equal(node.Shape) {
			function := functions[kernelAddF32]
			if node.Op == tensor.OpMultiply {
				function = functions[kernelMultiplyF32]
			} else if node.Op == tensor.OpDivide {
				function = functions[kernelDivideF32]
			}
			return launch1DABI(state, function, count, &left, &right, &output, &count)
		}
		leftDimensions := shapeDimensions32(node.Inputs[0].Shape)
		rightDimensions := shapeDimensions32(node.Inputs[1].Shape)
		outputDimensions := shapeDimensions32(node.Shape)
		function := functions[kernelBroadcastAddF32]
		if node.Op == tensor.OpMultiply {
			function = functions[kernelBroadcastMultiplyF32]
		} else if node.Op == tensor.OpDivide {
			function = functions[kernelBroadcastDivideF32]
		}
		return launch1DABI(
			state, function, count, &left, &right, &output, &count,
			&leftDimensions[0], &leftDimensions[1], &leftDimensions[2], &leftDimensions[3],
			&rightDimensions[0], &rightDimensions[1], &rightDimensions[2], &rightDimensions[3],
			&outputDimensions[0], &outputDimensions[1], &outputDimensions[2],
		)
	case tensor.OpScale:
		count := shapeCount32(node.Shape)
		input := pointers.input(0)
		scale := node.Attrs.(tensor.ScaleAttributes).Value
		return launch1DABI(state, functions[kernelScaleF32], count, &input, &output, &scale, &count)
	case tensor.OpClamp:
		count := shapeCount32(node.Shape)
		attributes := node.Attrs.(tensor.ClampAttributes)
		input := pointers.input(0)
		minimum, maximum := attributes.Minimum, attributes.Maximum
		return launch1DABI(
			state, functions[kernelClampF32], count, &input, &output, &minimum, &maximum, &count,
		)
	case tensor.OpBF16Round:
		count := shapeCount32(node.Shape)
		input := pointers.input(0)
		return launch1DABI(state, functions[kernelBf16RoundF32], count, &input, &output, &count)
	case tensor.OpMOSSSituHalves:
		count, width := shapeCount32(node.Shape), uint32(node.Shape.Dims[0])
		input := pointers.input(0)
		return launch1DABI(state, functions[kernelMossSituHalvesF32], count, &input, &output, &width, &count)
	case tensor.OpSignedSqrt:
		count := shapeCount32(node.Shape)
		input := pointers.input(0)
		minimum := node.Attrs.(tensor.SignedSqrtAttributes).Minimum
		return launch1DABI(state, functions[kernelSignedSqrtF32], count, &input, &output, &minimum, &count)
	case tensor.OpSiLU, tensor.OpGELU, tensor.OpGELUErf, tensor.OpReLU, tensor.OpReLUSquared, tensor.OpSigmoid, tensor.OpSoftplus, tensor.OpTanh, tensor.OpAtan, tensor.OpExp:
		count := shapeCount32(node.Shape)
		input := pointers.input(0)
		function := functions[kernelSiluF32]
		if node.Op == tensor.OpGELU {
			function = functions[kernelGeluF32]
		} else if node.Op == tensor.OpGELUErf {
			function = functions[kernelGeluErfF32]
		} else if node.Op == tensor.OpReLU {
			function = functions[kernelReluF32]
		} else if node.Op == tensor.OpReLUSquared {
			function = functions[kernelReluSquaredF32]
		} else if node.Op == tensor.OpSigmoid {
			function = functions[kernelSigmoidF32]
		} else if node.Op == tensor.OpSoftplus {
			function = functions[kernelSoftplusF32]
		} else if node.Op == tensor.OpTanh {
			function = functions[kernelTanhF32]
		} else if node.Op == tensor.OpAtan {
			function = functions[kernelAtanF32]
		} else if node.Op == tensor.OpExp {
			function = functions[kernelExpF32]
		}
		if _, native := node.Attrs.(tensor.NativeMathAttributes); native {
			switch node.Op {
			case tensor.OpExp:
				function = functions[kernelExpNativeF32]
			case tensor.OpSoftplus:
				function = functions[kernelSoftplusNativeF32]
			case tensor.OpSiLU:
				function = functions[kernelSiluNativeF32]
			case tensor.OpGELUErf:
				function = functions[kernelMmqGeluErfF32]
			}
		}
		return launch1DABI(state, function, count, &input, &output, &count)
	case tensor.OpXIELU:
		count := shapeCount32(node.Shape)
		attributes := node.Attrs.(tensor.XIELUAttributes)
		input := pointers.input(0)
		alphaN := attributes.AlphaN
		alphaP := attributes.AlphaP
		beta := attributes.Beta
		epsilon := attributes.Epsilon
		return launch1DABI(
			state, functions[kernelXieluF32], count,
			&input, &output, &alphaN, &alphaP, &beta, &epsilon, &count,
		)
	case tensor.OpConv1DSame:
		count := shapeCount32(node.Shape)
		input, weight, bias := pointers.input(0), pointers.input(1), pointers.input(2)
		channelsIn := uint32(node.Inputs[0].Shape.Dims[0])
		tokens := uint32(node.Inputs[0].Shape.Dims[1])
		kernelWidth := uint32(node.Inputs[1].Shape.Dims[0])
		channelsOut := uint32(node.Shape.Dims[0])
		depthwise := kernelBool(node.Attrs.(tensor.Conv1DAttributes).Depthwise)
		return launch1DABI(
			state, functions[kernelConv1dSameF32], count,
			&input, &weight, &bias, &output, &channelsIn, &tokens, &kernelWidth,
			&channelsOut, &depthwise, &count,
		)
	case tensor.OpConv2D:
		attributes := node.Attrs.(tensor.Conv2DAttributes)
		count := shapeCount32(node.Shape)
		input, weight := pointers.input(0), pointers.input(1)
		bias := input
		if attributes.HasBias {
			bias = pointers.input(2)
		}
		channelsIn := uint32(node.Inputs[0].Shape.Dims[0])
		inputW, inputH := uint32(node.Inputs[0].Shape.Dims[1]), uint32(node.Inputs[0].Shape.Dims[2])
		kernelW, kernelH := uint32(node.Inputs[1].Shape.Dims[0]), uint32(node.Inputs[1].Shape.Dims[1])
		weightChannels, channelsOut := uint32(node.Inputs[1].Shape.Dims[2]), uint32(node.Shape.Dims[0])
		outputW, outputH := uint32(node.Shape.Dims[1]), uint32(node.Shape.Dims[2])
		strideX, strideY := attributes.StrideX, attributes.StrideY
		padLeft, padTop := attributes.PadLeft, attributes.PadTop
		var depthwise, hasBias uint32
		if attributes.Depthwise {
			depthwise = 1
		}
		if attributes.HasBias {
			hasBias = 1
		}
		if depthwise == 0 && blas != nil && blas.staging != 0 {
			return launchBlasConv2D(
				state, functions, blas, input, weight, bias, output,
				channelsIn, inputW, inputH, kernelW, kernelH, channelsOut, outputW, outputH,
				strideX, strideY, padLeft, padTop, hasBias,
			)
		}
		return launch1DABI(
			state, functions[kernelConv2dF32], count,
			&input, &weight, &bias, &output, &channelsIn, &inputW, &inputH,
			&kernelW, &kernelH, &weightChannels, &channelsOut, &outputW, &outputH,
			&strideX, &strideY, &padLeft, &padTop, &depthwise, &hasBias, &count,
		)
	case tensor.OpWindowPartition2D, tensor.OpWindowUnpartition2D:
		attributes := node.Attrs.(tensor.Window2DAttributes)
		count := shapeCount32(node.Shape)
		input := pointers.input(0)
		channels := uint32(node.Shape.Dims[0])
		width, height, window := attributes.Width, attributes.Height, attributes.Window
		function := functions[kernelWindowPartition2dF32]
		if node.Op == tensor.OpWindowUnpartition2D {
			function = functions[kernelWindowUnpartition2dF32]
		}
		return launch1DABI(
			state, function, count, &input, &output, &channels, &width, &height, &window, &count,
		)
	case tensor.OpPixelShuffle2D:
		count := shapeCount32(node.Shape)
		input := pointers.input(0)
		channels := uint32(node.Shape.Dims[0])
		inputW, inputH := uint32(node.Inputs[0].Shape.Dims[1]), uint32(node.Inputs[0].Shape.Dims[2])
		scale := node.Attrs.(tensor.PixelShuffle2DAttributes).Scale
		return launch1DABI(
			state, functions[kernelPixelShuffle2dF32], count,
			&input, &output, &channels, &inputW, &inputH, &scale, &count,
		)
	case tensor.OpSAMAttention:
		attributes := node.Attrs.(tensor.SAMAttentionAttributes)
		count := shapeCount32(node.Shape)
		query, key, value := pointers.input(0), pointers.input(1), pointers.input(2)
		relativeW, relativeH := pointers.input(3), pointers.input(4)
		keyWidth := uint32(node.Inputs[0].Shape.Dims[0])
		valueWidth := uint32(node.Inputs[2].Shape.Dims[0])
		queryHeads := uint32(node.Inputs[0].Shape.Dims[1])
		keyHeads := uint32(node.Inputs[1].Shape.Dims[1])
		tokens := uint32(node.Inputs[0].Shape.Dims[2])
		batches := uint32(node.Inputs[0].Shape.Dims[3])
		spatialSize := attributes.SpatialSize
		relativeWLength := uint32(node.Inputs[3].Shape.Dims[1])
		relativeHLength := uint32(node.Inputs[4].Shape.Dims[1])
		scale, relativeScale := attributes.Scale, attributes.RelativeScale
		// A block a query token, head and batch scores each key once.
		if tokens > 0 && tokens <= samAttentionGroupedMaxTokens && keyHeads > 0 && queryHeads%keyHeads == 0 {
			return launchGridSharedABI(
				state, functions[kernelSamAttentionGroupedF32],
				driver.Dim3{X: tokens, Y: queryHeads, Z: batches}, driver.Dim3{X: samAttentionGroupedThreads, Y: 1, Z: 1},
				tokens*f32Words,
				&query, &key, &value, &relativeW, &relativeH, &output,
				&keyWidth, &valueWidth, &queryHeads, &keyHeads, &tokens, &batches,
				&spatialSize, &relativeWLength, &relativeHLength, &scale, &relativeScale,
			)
		}
		return launch1DABI(
			state, functions[kernelSamAttentionF32], count,
			&query, &key, &value, &relativeW, &relativeH, &output,
			&keyWidth, &valueWidth, &queryHeads, &keyHeads, &tokens, &batches,
			&spatialSize, &relativeWLength, &relativeHLength, &scale, &relativeScale, &count,
		)
	case tensor.OpGroupNorm:
		attributes := node.Attrs.(tensor.GroupNormAttributes)
		count := shapeCount32(node.Shape)
		input, weight, bias := pointers.input(0), pointers.input(1), pointers.input(2)
		channels := uint32(node.Shape.Dims[0])
		tokens := uint32(node.Shape.Dims[1])
		groups := attributes.Groups
		epsilon := attributes.Epsilon
		if attributes.Native {
			return launchNativeGroupNorm(state, functions, blas, node, pointers, nil)
		}
		// A block a group sums the group's statistics once.
		if groups > 0 && channels%groups == 0 && uint64(count) == uint64(channels)*uint64(tokens) {
			return launchGridABI(
				state, functions[kernelGroupNormGroupedF32],
				driver.Dim3{X: groups, Y: 1, Z: 1}, driver.Dim3{X: groupNormGroupedThreads, Y: 1, Z: 1},
				&input, &weight, &bias, &output, &channels, &tokens, &groups, &epsilon,
			)
		}
		return launch1DABI(
			state, functions[kernelGroupNormF32], count,
			&input, &weight, &bias, &output, &channels, &tokens, &groups, &epsilon, &count,
		)
	case tensor.OpL2Norm:
		if node.Attrs.(tensor.L2NormAttributes).NativeBF16 {
			return launchNativeNormalization(state, functions, node, pointers)
		}
		width, rows := rowWords(node.Shape)
		input := pointers.input(0)
		epsilon := node.Attrs.(tensor.L2NormAttributes).Epsilon
		return launchNormalizationABI(state, functions[kernelL2NormF32], rows, &input, &output, &width, &rows, &epsilon)
	default:
		return fmt.Errorf("unsupported CUDA operation %s", node.Op)
	}
}

func launchBlasConv2D(
	state *device.State,
	functions functionSet,
	blas *blasState,
	input, weight, bias, output driver.DevicePtr,
	channelsIn, inputW, inputH, kernelW, kernelH, channelsOut, outputW, outputH,
	strideX, strideY, padLeft, padTop, hasBias uint32,
) error {
	inner64 := uint64(channelsIn) * uint64(kernelW) * uint64(kernelH)
	positions64 := uint64(outputW) * uint64(outputH)
	if inner64 == 0 || positions64 == 0 || inner64 > cublasDimensionLimit || positions64 > cublasDimensionLimit {
		return errors.New("Conv2D cuBLAS geometry overflows")
	}
	capacity := blas.stagingBytes / (inner64 * 4)
	if capacity == 0 {
		return errors.New("Conv2D cuBLAS workspace is too small")
	}
	inner, positions := uint32(inner64), uint32(positions64)
	for start := uint32(0); start < positions; {
		columns := min(uint32(min(capacity, uint64(math.MaxUint32))), positions-start)
		count64 := uint64(inner) * uint64(columns)
		if count64 > math.MaxUint32 {
			return errors.New("Conv2D im2col launch overflows")
		}
		count := uint32(count64)
		if err := launch1DABI(
			state, functions[kernelConv2dIm2colF32], count,
			&input, &blas.staging, &channelsIn, &inputW, &inputH,
			&kernelW, &kernelH, &outputW, &outputH, &strideX, &strideY,
			&padLeft, &padTop, &start, &columns, &inner, &count,
		); err != nil {
			return err
		}
		tileOutput := output + driver.DevicePtr(uint64(start)*uint64(channelsOut)*4)
		if err := blas.projectF32(state, cublas.DataF32, weight, blas.staging, tileOutput, channelsOut, columns, inner, channelsOut); err != nil {
			return err
		}
		if hasBias != 0 {
			tileCount := channelsOut * columns
			one := uint32(1)
			if err := launch1DABI(
				state, functions[kernelBroadcastAddF32], tileCount,
				&tileOutput, &bias, &tileOutput, &tileCount,
				&channelsOut, &columns, &one, &one,
				&channelsOut, &one, &one, &one,
				&channelsOut, &columns, &one,
			); err != nil {
				return err
			}
		}
		start += columns
	}
	blas.stagedNode = nil
	return nil
}

func launchNativeGroupNorm(state *device.State, functions functionSet, blas *blasState,
	node *tensor.Tensor, pointers launchPointerFrame, fusion *compiledFusion) error {
	attrs := node.Attrs.(tensor.GroupNormAttributes)
	channels, tokens := rowWords(node.Shape)
	groups, epsilon, count := attrs.Groups, attrs.Epsilon, shapeCount32(node.Shape)
	input, weight, bias, output := pointers.input(0), pointers.input(1), pointers.input(2), pointers.output()
	threads := groupReductionThreads
	if count/groups < groupReductionThreads {
		threads = groupWarpThreads
	}
	// A spatial convolution already owns scratch for entire planes.
	// Borrow two floats per channel. Transpose into the unfilled
	// output so the Welford reduction reads contiguous values.
	var planar uint32
	src, dst := input, output
	if blas != nil && len(blas.convolutionPlans) != 0 && input != output &&
		tokens >= groupReductionThreads && blas.stagingBytes >= 2*uint64(channels)*f32ScalarBytes() {
		if fusion != nil && fusion.peer != nil {
			convBias, one := pointers.input(3), uint32(1)
			if err := launch1DABI(state, functions[kernelBroadcastAddF32], count,
				&input, &convBias, &output, &count,
				&tokens, &channels, &one, &one,
				&one, &channels, &one, &one,
				&tokens, &channels, &one); err != nil {
				return err
			}
		} else if err := launch1DABI(state, functions[kernelTranspose2dF32], count, &input, &output, &channels, &tokens, &count); err != nil {
			return err
		}
		blas.stagedNode = nil
		src, dst, planar = output, blas.staging, 1
	} else if fusion != nil {
		return errors.New("spatial SiLU requires planar normalization scratch")
	}
	err := launchGridABI(
		state, functions[kernelGroupNormNativeF32], kernel.Grid1D(int(groups)), kernel.Grid1D(int(threads)),
		&src, &weight, &bias, &dst, &channels, &tokens, &groups, &epsilon, &planar,
	)
	if err != nil || planar == 0 {
		return err
	}
	if fusion != nil {
		return launch1DABI(state, functions[kernelSiluNativePlanarF32], count, &output, &dst, &tokens, &count)
	}
	return launch1DABI(state, functions[kernelGroupNormApplyF32], count, &input, &dst, &output, &channels, &count)
}
