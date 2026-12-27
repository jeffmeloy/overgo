package projector

import (
	"errors"
	"fmt"

	"overgo/internal/checked"
	"overgo/internal/gguf"
	"overgo/internal/tensor"
)

const paddleOCRProjectorType = "paddleocr"

type paddleOCRSpec struct {
	rasterVisionSpec
	ProjectorIntermediate int
	Activation            visionActivation
}

type paddleOCRRunner struct {
	rasterPatchEncoder
	spec paddleOCRSpec
}

func readPaddleOCRSpec(file *gguf.File) (paddleOCRSpec, error) {
	spec := paddleOCRSpec{}
	if err := readRotaryVisionBackbone(file, paddleOCRProjectorType, &spec.OutputHidden, &spec.visionBackboneSpec); err != nil {
		return paddleOCRSpec{}, err
	}
	if err := readProjectionNorm(file, &spec.ProjectionNormEpsilon); err != nil {
		return paddleOCRSpec{}, err
	}
	activation, err := readVisionActivationFlags(file, "projector: GELU and SiLU are both enabled")
	if err != nil {
		return paddleOCRSpec{}, err
	}
	merger, ok := file.Tensor("mm.1.weight")
	spec.ProjectorIntermediate, ok = matrixRowsInt(merger, ok)
	if !ok {
		return paddleOCRSpec{}, errors.New("projector: PaddleOCR merger tensor is unavailable or invalid")
	}
	spec.Activation = activation
	if err := spec.readRasterFields(file); err != nil {
		return paddleOCRSpec{}, err
	}
	if err := spec.validate(); err != nil {
		return paddleOCRSpec{}, err
	}
	return spec, nil
}

func (s paddleOCRSpec) validate() error {
	if err := s.visionBackboneSpec.validateRotary(); err != nil {
		return err
	}
	headWidth, headsOK := checked.DivExactInt(s.Hidden, s.Heads)
	_, rotaryOK := checked.DivExactInt(headWidth, tensor.PairedExtent*tensor.PairedExtent)
	if !checked.PositiveInts(s.ProjectorIntermediate, s.OutputHidden, s.MergeSize, s.MinPixels) ||
		s.MaxPixels < s.MinPixels || !checked.PositiveFinite32(s.ProjectionNormEpsilon) ||
		!headsOK || !rotaryOK || len(s.FusedQKV) != s.Layers {
		return fmt.Errorf("projector: invalid PaddleOCR metadata: %+v", s)
	}
	return nil
}

func validatePaddleOCRCatalog(file *gguf.File, spec paddleOCRSpec) ([]string, error) {
	required := map[string][]uint64{
		"mm.input_norm.weight": {uint64(spec.Hidden)}, "mm.input_norm.bias": {uint64(spec.Hidden)},
		"mm.1.weight":                {uint64(spec.Hidden * spec.MergeSize * spec.MergeSize), uint64(spec.ProjectorIntermediate)},
		"mm.1.bias":                  {uint64(spec.ProjectorIntermediate)},
		projectionSecondWeightTensor: {uint64(spec.ProjectorIntermediate), uint64(spec.OutputHidden)},
		projectionSecondBiasTensor:   {uint64(spec.OutputHidden)},
	}
	if err := spec.addSpatialLayers(file, required, spec.FusedQKV, 0); err != nil {
		return nil, err
	}
	return validateProjectorTensorCatalog(file, required)
}
