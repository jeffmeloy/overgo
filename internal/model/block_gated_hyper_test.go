package model

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// hostBridgeOperation finds an operation among the outputs' inputs that the CUDA executor computes on the host.
//   - each such operation waits for the device and copies its inputs to the host, once a token in decode
func hostBridgeOperation(outputs ...*tensor.Tensor) (tensor.Op, bool) {
	seen := map[*tensor.Tensor]bool{}
	pending := append([]*tensor.Tensor(nil), outputs...)
	for len(pending) > 0 {
		node := pending[len(pending)-1]
		pending = pending[:len(pending)-1]
		if node == nil || seen[node] {
			continue
		}
		seen[node] = true
		switch node.Op {
		case tensor.OpHyperConnectionInit, tensor.OpHyperConnectionPre, tensor.OpHyperConnectionPost,
			tensor.OpHyperConnectionHead, tensor.OpCompressedAttention:
			return node.Op, true
		}
		pending = append(pending, node.Inputs...)
	}
	return 0, false
}

// TestFlashNextGatedBlocks compares loaded GGUF-layout weights with the original
// Python model's FP32 forward and continuation state, including distinct streams,
// and holds the block to operations the device computes itself.
func TestFlashNextGatedBlocks(t *testing.T) {
	checkGatedBlocks(t, false)
}

func checkGatedBlocks(t *testing.T, joined bool) {
	t.Helper()
	data := testcheck.Must(os.ReadFile("testdata/flashnext_gated.json"))(t)
	var fixture struct {
		Tolerance float64
		Weights   map[string]struct {
			Shape []uint64
			Data  []float32
		}
		Cases []struct {
			Name                       string
			Start, Tokens              uint32
			Input, Output, Conv, State []float32
		}
	}
	testcheck.NoError(t, json.Unmarshal(data, &fixture))
	if joined {
		// Repack the original rows exactly as conversion/qwen4exp.py
		// does. Keep the independent forward and cache targets unchanged.
		for _, pair := range [][3]string{
			{"hc_attn_down_inject", "hc_attn_down", "hc_attn_inject"},
			{"hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject"},
			{"attn_qkv_gate", "attn_qkv", "attn_gate"},
			{"ssm_beta_alpha", "ssm_beta", "ssm_alpha"},
		} {
			for i := range pair {
				pair[i] = "blk.0." + pair[i] + ".weight"
			}
			left, right := fixture.Weights[pair[1]], fixture.Weights[pair[2]]
			left.Shape[1] += right.Shape[1]
			left.Data = append(left.Data, right.Data...)
			fixture.Weights[pair[0]] = left
			delete(fixture.Weights, pair[1])
			delete(fixture.Weights, pair[2])
		}
	}
	spec := qwen35TestSpec()
	spec.Architecture, spec.BlockCount, spec.VocabularySize = "qwen4exp", 1, 32
	spec.HyperConnectionCount, spec.HyperConnectionRank = 4, 3
	spec.SSMGroupCount, spec.SSMTimeStepRank, spec.SSMInnerSize = 2, 4, 8
	spec.ExpertCount, spec.ExpertUsedCount, spec.ExpertFeedForward, spec.SharedExpertFF = 3, 2, 6, 4
	spec.ExpertWeightsScale, spec.ExpertWeightsNorm = 1, true
	spec = bindFixtureSpec(spec)
	file := &gguf.File{Tensors: []gguf.TensorInfo{tensorInfo("token_embd.weight", 8, 32)}}
	for name, value := range fixture.Weights {
		file.Tensors = append(file.Tensors, tensorInfo(name, value.Shape...))
	}
	inventory := testcheck.Must(ReadWeights(file, spec))(t)
	var conv, state reference.Value
	for _, test := range fixture.Cases {
		t.Run(fmt.Sprintf("%s/%d", test.Name, test.Start), func(t *testing.T) {
			builder := tensor.NewBuilder()
			feeds := map[*tensor.Tensor]reference.Value{}
			input := fedInput(builder, feeds)
			weights := LayerGraphWeights{Recurrent: true}
			testcheck.NoError(t, BindLayerGraphInventory(&inventory.Layers[0], &weights, func(_ LayerBindingSlot, info *gguf.TensorInfo) (*tensor.Tensor, error) {
				value := fixture.Weights[info.Name]
				return input(info.Name, reference.Value{Shape: tensor.MustShape(value.Shape...), Data: value.Data}), nil
			}))
			if test.Start == 0 {
				conv = reference.ZeroValue(tensor.MustShape(2, 16))
				state = reference.ZeroValue(tensor.MustShape(2, 2, 4, 1))
			}
			shape := tensor.MustShape(8, uint64(test.Tokens))
			if test.Name == "distinct-streams" {
				shape = tensor.MustShape(8, 4, uint64(test.Tokens))
			}
			positions := make([]uint32, test.Tokens)
			for i := range positions {
				positions[i] = test.Start + uint32(i)
			}
			plan := spec.PlanLayer(0, true)
			result := testcheck.Must(executeCompiledLayer(blockDispatchOptions{
				Spec: spec, Weights: weights, Plan: &plan,
				Context: CachedBlockContext{
					Builder: builder, Input: input("input", reference.Value{Shape: shape, Data: test.Input}),
					Positions: positions, Recurrent: true, Sequences: 1,
					PastKey: input("conv", conv), PastValue: input("state", state),
				},
			}))(t)
			if op, found := hostBridgeOperation(result.Output, result.Key, result.Value); found {
				t.Fatalf("the gated block holds %s, which the device runs through the host bridge", op)
			}
			values := testcheck.Must(reference.Execute([]*tensor.Tensor{result.Output, result.Key, result.Value}, feeds))(t)
			for _, check := range []struct {
				name string
				node *tensor.Tensor
				want []float32
			}{
				{"output", result.Output, test.Output}, {"convolution", result.Key, test.Conv}, {"recurrent", result.Value, test.State},
			} {
				got := values[check.node].Data
				if len(got) != len(check.want) {
					t.Fatalf("%s length %d, want %d", check.name, len(got), len(check.want))
				}
				for i, want := range check.want {
					difference := math.Abs(float64(got[i] - want))
					if math.IsNaN(difference) || difference > fixture.Tolerance*(1+math.Abs(float64(want))) {
						t.Fatalf("%s[%d] = %.9g, original %.9g", check.name, i, got[i], want)
					}
				}
			}
			conv, state = values[result.Key], values[result.Value]
		})
	}
}

// fedInput declares an F32 input of each value's shape in builder and feeds the value to it.
func fedInput(builder *tensor.Builder, feeds map[*tensor.Tensor]reference.Value) func(name string, value reference.Value) *tensor.Tensor {
	return func(name string, value reference.Value) *tensor.Tensor {
		node := builder.Input(name, dtype.F32, value.Shape)
		feeds[node] = value
		return node
	}
}

// TestResidualMeanKeepsTokenAndChannelOrder checks distinct streams against
// an explicit FP32 sum. A reduction across tokens or channels would mix them.
func TestResidualMeanKeepsTokenAndChannelOrder(t *testing.T) {
	spec := qwen35TestSpec()
	spec.HyperConnectionCount = 4
	builder := tensor.NewBuilder()
	width := int(spec.EmbeddingLength)
	const tokens = 3
	input := builder.Input("streams", dtype.F32, tensor.MustShape(uint64(width), 4, tokens))
	got := spec.MeanResidualStreams(builder, input)
	testcheck.NoError(t, builder.Err())
	feed := reference.Value{Shape: input.Shape, Data: make([]float32, width*4*tokens)}
	for i := range feed.Data {
		feed.Data[i] = float32(i*i - i + 3)
	}
	out := testcheck.Must(reference.Execute([]*tensor.Tensor{got}, map[*tensor.Tensor]reference.Value{input: feed}))(t)[got]
	if out.Shape != tensor.MustShape(uint64(width), tokens) {
		t.Fatalf("unexpected residual mean shape %v", out.Shape)
	}
	for row := range tokens {
		for channel := range width {
			var want float32
			for stream := range 4 {
				want += feed.Data[(row*4+stream)*width+channel]
			}
			if v := out.Data[row*width+channel]; v != want/4 {
				t.Errorf("row %d channel %d got %g want %g", row, channel, v, want/4)
			}
		}
	}
}

// TestJoinedDraftMatchesBothProjectionsPerStreamAndToken uses a sparse
// basis so that each output has one product from each half. The two
// reductions then agree exactly, even when the hidden streams differ.
func TestJoinedDraftMatchesBothProjectionsPerStreamAndToken(t *testing.T) {
	t.Parallel()
	spec := qwen35TestSpec()
	spec.HyperConnectionCount = 4
	const tokens = 3
	width, count := int(spec.EmbeddingLength), int(spec.HyperConnectionCount)
	builder := tensor.NewBuilder()
	feeds := map[*tensor.Tensor]reference.Value{}
	input := fedInput(builder, feeds)
	data := func(name string, w, h int, values []float32) *tensor.Tensor {
		shape := tensor.MustShape(uint64(w), uint64(h))
		if h == 1 {
			shape = tensor.MustShape(uint64(w))
		}
		if values == nil {
			values = make([]float32, w*h)
			for i := range values {
				values[i] = float32(i + 1)
			}
		}
		return input(name, reference.Value{Shape: shape, Data: values})
	}
	e := data("embedding", width, tokens, nil)
	h := data("streams", width*count, tokens, nil)
	en := data("enorm", width, 1, nil)
	hn := data("hnorm", width*count, 1, nil)
	a, b := make([]float32, width*width), make([]float32, width*width)
	var joined []float32
	for j := range width {
		a[j*width+j] = 1
		b[j*width+width-1-j] = -1
		joined = append(joined, a[j*width:(j+1)*width]...)
		joined = append(joined, b[j*width:(j+1)*width]...)
	}
	split := testcheck.Must(BuildHyperDraftInput(builder, spec, e, h, en, hn, data("e", width, width, a), data("h", width, width, b)))(t)
	fused := testcheck.Must(BuildHyperDraftInput(builder, spec, e, h, en, hn, data("eh", 2*width, width, joined), nil))(t)
	values := testcheck.Must(reference.Execute([]*tensor.Tensor{split, fused}, feeds))(t)
	if fused.Shape != tensor.MustShape(uint64(width), uint64(count), tokens) || len(values[fused].Data) != width*count*tokens {
		t.Fatal("wrong fused draft dimensions", fused.Shape)
	}
	for i, v := range values[split].Data {
		if v != values[fused].Data[i] || math.IsInf(float64(v), 0) {
			t.Fatalf("joined draft at %d = %g, separate projections %g", i, values[fused].Data[i], v)
		}
	}
}
