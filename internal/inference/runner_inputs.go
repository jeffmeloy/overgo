package inference

import (
	"fmt"
	"slices"

	"overgo/internal/cuda/driver"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
)

// hasPreloadedWeights says the runner's weights are on the card, as its open realized them (realizedResidency): a fact
// of the open, which a park keeps, so it reads no card state.
func (r *Runner) hasPreloadedWeights() bool {
	return r != nil && slices.Contains(deviceResidencies, r.realizedResidency)
}

// deviceResidencies are the realized residencies whose weights are on the card (realizedResidencyForOpen).
var deviceResidencies = []recipe.RealizedResidency{
	recipe.RealizedDeviceF32, recipe.RealizedDeviceNative, recipe.RealizedDeviceNativeBF16, recipe.RealizedExpertOffloaded,
}

// A file can pad a matrix or vector to four axes. The loader verifies
// and retains that exact directory entry. Give only the new graph input
// its catalog rank. Removing trailing unit axes preserves every stride.
func catalogInput(builder *tensor.Builder, info gguf.TensorInfo, bind func(*tensor.Builder, string) (*tensor.Tensor, driver.DevicePtr, error)) (*tensor.Tensor, driver.DevicePtr, error) {
	node, ptr, err := bind(builder, info.Name)
	if err == nil && info.Dimensions != 0 && uint32(node.Shape.Rank) > info.Dimensions {
		shape, err := tensor.NewShapePrefix(info.Shape[:], info.Dimensions)
		if err != nil {
			return nil, 0, fmt.Errorf("inference: tensor %q catalog shape: %w", info.Name, err)
		}
		if shape.Dims != node.Shape.Dims {
			return nil, 0, fmt.Errorf("inference: tensor %q catalog and resident dimensions differ", info.Name)
		}
		node.Shape = shape
	}
	return node, ptr, err
}

func (r heldRunner) deviceInput(
	builder *tensor.Builder,
	info gguf.TensorInfo,
) (*tensor.Tensor, driver.DevicePtr, error) {
	if r.rawWeights != nil {
		if _, ok := r.rawWeights.Lookup(info.Name); ok || r.rawWeights.IsExpertBank(info.Name) {
			return catalogInput(builder, info, r.rawWeights.Input)
		}
	}
	if r.deviceWeights != nil {
		return catalogInput(builder, info, r.deviceWeights.Input)
	}
	return nil, 0, fmt.Errorf("inference: device tensor %q is not preloaded", info.Name)
}

func (r heldRunner) decodeDeviceInput(
	builder *tensor.Builder,
	info gguf.TensorInfo,
) (*tensor.Tensor, driver.DevicePtr, error) {
	if r.decodeWeights != nil {
		if _, ok := r.decodeWeights.Lookup(info.Name); ok {
			return catalogInput(builder, info, r.decodeWeights.Input)
		}
	}
	return r.deviceInput(builder, info)
}

func (r heldRunner) applyDeviceOutputNorm(
	builder *tensor.Builder,
	input *tensor.Tensor,
	deviceFeeds *tensor.InputBindings[driver.DevicePtr],
) (*tensor.Tensor, error) {
	return r.buildOutputNorm(builder, input, func(info gguf.TensorInfo) (*tensor.Tensor, error) {
		node, pointer, err := r.deviceInput(builder, info)
		if err == nil {
			deviceFeeds.Add(node, pointer)
		}
		return node, err
	})
}

func (r *Runner) buildOutputNorm(
	builder *tensor.Builder,
	input *tensor.Tensor,
	bind func(gguf.TensorInfo) (*tensor.Tensor, error),
) (*tensor.Tensor, error) {
	if r.program.Model.Terminal().Normalization == model.OutputNormAbsent {
		return input, nil
	}
	normalization := r.program.Model.Normalization()
	if normalization.Operation == model.NormalizationUnweightedLayer {
		return builder.LayerNorm(input, r.spec.LayerNormEpsilon), builder.Err()
	}
	if normalization.Operation == model.NormalizationUnweightedRMS {
		return builder.RMSNorm(input, r.spec.RMSNormEpsilon), builder.Err()
	}
	weight, err := bind(r.weights.OutputNorm)
	if err != nil {
		return nil, err
	}
	var bias *tensor.Tensor
	if r.weights.OutputNormBias != nil {
		bias, err = bind(*r.weights.OutputNormBias)
		if err != nil {
			return nil, err
		}
	}
	return r.program.Model.Normalization().Apply(builder, input, weight, bias), builder.Err()
}
