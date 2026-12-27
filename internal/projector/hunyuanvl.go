package projector

import (
	"errors"
	"fmt"

	"overgo/internal/checked"
	"overgo/internal/gguf"
	"overgo/internal/tensor"
)

const hunyuanVLProjectorType = "hunyuanvl"

type hunyuanVLSpec struct {
	rasterVisionSpec
	ConvIntermediate int
	ProjectorInput   int
}

type hunyuanVLRunner struct {
	rasterPatchEncoder
	spec hunyuanVLSpec
}

func readHunyuanVLSpec(file *gguf.File) (hunyuanVLSpec, error) {
	spec := hunyuanVLSpec{}
	if err := readVisionBackbone(file, hunyuanVLProjectorType, &spec.OutputHidden, &spec.visionBackboneSpec); err != nil {
		return hunyuanVLSpec{}, err
	}
	conv0, ok := file.Tensor(projectionFirstWeightTensor)
	convIntermediate, conv0OK := checked.Int(conv0.Shape[tensor.TripleExtent])
	if !ok || conv0.Dimensions != tensor.MaxDimensions || !conv0OK {
		return hunyuanVLSpec{}, errors.New("projector: Hunyuan-VL first convolution is unavailable or invalid")
	}
	conv2, ok := file.Tensor(projectionSecondWeightTensor)
	projectorInput, conv2OK := checked.Int(conv2.Shape[tensor.TripleExtent])
	if !ok || conv2.Dimensions != tensor.MaxDimensions || !conv2OK {
		return hunyuanVLSpec{}, errors.New("projector: Hunyuan-VL second convolution is unavailable or invalid")
	}
	spec.ConvIntermediate = convIntermediate
	spec.ProjectorInput = projectorInput
	if err := spec.readRasterFields(file); err != nil {
		return hunyuanVLSpec{}, err
	}
	if err := spec.validate(); err != nil {
		return hunyuanVLSpec{}, err
	}
	return spec, nil
}

func (s hunyuanVLSpec) validate() error {
	if err := s.visionBackboneSpec.validate(); err != nil {
		return err
	}
	if !checked.PositiveInts(s.OutputHidden, s.MergeSize, s.MinPixels, s.ConvIntermediate, s.ProjectorInput) ||
		s.MaxPixels < s.MinPixels || len(s.FusedQKV) != s.Layers {
		return fmt.Errorf("projector: invalid Hunyuan-VL metadata: %+v", s)
	}
	return nil
}

func validateHunyuanVLCatalog(file *gguf.File, spec hunyuanVLSpec) ([]string, error) {
	required := map[string][]uint64{
		"mm.pre_norm.weight":         {uint64(spec.Hidden)},
		projectionFirstWeightTensor:  {uint64(spec.MergeSize), uint64(spec.MergeSize), uint64(spec.Hidden), uint64(spec.ConvIntermediate)},
		projectionFirstBiasTensor:    {uint64(spec.ConvIntermediate)},
		projectionSecondWeightTensor: {tensor.SingletonExtent, tensor.SingletonExtent, uint64(spec.ConvIntermediate), uint64(spec.ProjectorInput)},
		projectionSecondBiasTensor:   {uint64(spec.ProjectorInput)},
		visionImageNewlineTensor:     {uint64(spec.ProjectorInput)},
		multimodalProjectionWeight:   {uint64(spec.ProjectorInput), uint64(spec.OutputHidden)},
		multimodalProjectionBias:     {uint64(spec.OutputHidden)},
		"mm.image_begin":             {uint64(spec.OutputHidden)}, "mm.image_end": {uint64(spec.OutputHidden)},
		"mm.post_norm.weight": {uint64(spec.OutputHidden)},
	}
	if err := spec.addSpatialLayers(file, required, spec.FusedQKV, 0); err != nil {
		return nil, err
	}
	return validateProjectorTensorCatalog(file, required, projectionFirstWeightTensor)
}
