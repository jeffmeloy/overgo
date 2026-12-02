package latentimage

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func syntheticImageTransformerSpec(encoder TextEncoderSpec) TransformerSpec {
	const transformerHeadDim = 8
	return TransformerSpec{
		Layers: 1, Heads: 4, KVHeads: 2, HeadDim: transformerHeadDim,
		Hidden: 4 * transformerHeadDim, KVDim: 2 * transformerHeadDim, InChannels: 16, Intermediate: 8,
		RopeAxes: [3]int{2, 2, 4}, RopeTheta: 1000, NormEps: 1e-5, TimestepEmbed: 8, ModFields: 6,
		TextLayers: len(encoder.SelectLayers), TextHidden: encoder.Hidden, TextIntermediate: 8,
		TextHeads: encoder.Hidden / transformerHeadDim, TextKVHeads: 1, LayerwiseTextBlocks: 1, RefinerTextBlocks: 1,
	}
}

func writePipelineWeights(t *testing.T, directory string, weights map[string][]float32, shapes map[string][]int) {
	t.Helper()
	testcheck.NoError(t, os.MkdirAll(directory, 0o700))
	testcheck.NoError(t, safetensors.Save(filepath.Join(directory, "model.safetensors"), weights, shapes, nil))
}

func TestSelectedHiddenBridgePreservesTokenLayerOrder(t *testing.T) {
	const (
		fixtureHidden = 2
		fixtureSeq    = 2
		fixtureLayers = 3
	)
	builder := tensor.NewBuilder()
	selected := make([]*tensor.Tensor, fixtureLayers)
	for index := range selected {
		selected[index] = builder.Input(
			"selected", dtype.F32, tensor.MustShape(fixtureHidden, fixtureSeq),
		)
	}
	program := &EncoderProgram{
		E: TextEncoderSpec{Hidden: fixtureHidden}, Seq: fixtureSeq, Selected: selected,
	}
	inputs, output, err := selectedHiddenBridge(program, fixtureSeq)
	testcheck.NoError(t, err)
	feeds := make(map[*tensor.Tensor]reference.Value, fixtureLayers)
	for layer, input := range inputs {
		data := make([]float32, fixtureHidden*fixtureSeq)
		for token := range fixtureSeq {
			for feature := range fixtureHidden {
				data[token*fixtureHidden+feature] = float32(
					layer*fixtureSeq*fixtureHidden + token*fixtureHidden + feature,
				)
			}
		}
		feeds[input] = reference.Value{Shape: input.Shape, Data: data}
	}
	results := testcheck.Must(reference.Execute([]*tensor.Tensor{output}, feeds))(t)
	got := results[output].Data
	want := []float32{0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11}
	if !slices.Equal(got, want) {
		t.Fatalf("bridge output = %v, want %v", got, want)
	}
}

func TestSelectedHiddenBridgeDropsEncoderPrefix(t *testing.T) {
	const (
		fixtureHidden = 2
		fixtureSeq    = 3
		outputSeq     = 2
	)
	builder := tensor.NewBuilder()
	selected := builder.Input("selected", dtype.F32, tensor.MustShape(fixtureHidden, fixtureSeq))
	program := &EncoderProgram{
		E: TextEncoderSpec{Hidden: fixtureHidden}, Seq: fixtureSeq,
		Selected: []*tensor.Tensor{selected},
	}
	inputs, output, err := selectedHiddenBridge(program, outputSeq)
	testcheck.NoError(t, err)
	results := testcheck.Must(reference.Execute([]*tensor.Tensor{output}, map[*tensor.Tensor]reference.Value{
		inputs[0]: {Shape: inputs[0].Shape, Data: []float32{0, 1, 2, 3, 4, 5}},
	}))(t)
	want := []float32{2, 3, 4, 5}
	if !slices.Equal(results[output].Data, want) {
		t.Fatalf("cropped output = %v, want %v", results[output].Data, want)
	}
}

func f64of(v []float32) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}
