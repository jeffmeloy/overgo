package inference

import (
	"errors"
	"math"
	"slices"
	"testing"

	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

func TestLayerInputCapturePreservesRequestedOrder(t *testing.T) {
	capture := testcheck.Must(newLayerInputCapture([]int32{2, 0}, 3))(t)
	capture.set(0, reference.Value{Shape: tensor.MustShape(2, 2), Data: []float32{1, 2, 3, 4}})
	capture.set(2, reference.Value{Shape: tensor.MustShape(2, 2), Data: []float32{5, 6, 7, 8}})
	result := testcheck.Must(capture.result(2, 2))(t)
	want := []float32{5, 6, 1, 2, 7, 8, 3, 4}
	if !result.Shape.Equal(tensor.MustShape(4, 2)) || !slices.Equal(result.Data, want) {
		t.Fatalf("captured layer inputs = %v/%v, want %v", result.Shape.Slice(), result.Data, want)
	}
}

func TestLayerInputCaptureRejectsMissingLayer(t *testing.T) {
	capture := testcheck.Must(newLayerInputCapture([]int32{1}, 2))(t)
	if _, err := capture.result(2, 1); err == nil {
		t.Fatal("accepted missing captured layer")
	}
	if _, err := newLayerInputCapture([]int32{2}, 2); err == nil {
		t.Fatal("accepted out-of-range capture layer")
	}
}

// TestLayerInterventionIsPrivate checks that failed or invalid edits
// cannot change an earlier activation or leave partial state behind.
func TestLayerInterventionIsPrivate(t *testing.T) {
	t.Parallel()
	original := []float32{1, 2, 3, 4}
	input := reference.Value{Shape: tensor.MustShape(2, 2), Data: original}
	refused := errors.New("refused edit")
	capture := layerInputCapture{edit: func(x []float32) error { x[0] = 3; return refused }}
	if err := capture.intervene(&input); !errors.Is(err, refused) || input.Data[0] != 1 {
		t.Fatal("failed edit changed the layer", err, input.Data)
	}
	capture.edit = func(x []float32) error { x[1] = float32(math.NaN()); return nil }
	if capture.intervene(&input) == nil || input.Data[1] != 2 {
		t.Fatal("accepted a nonfinite edit")
	}
	capture.edit = func(x []float32) error { x[2]++; return nil }
	testcheck.NoError(t, capture.intervene(&input))
	if capture.edit != nil || original[2] != 3 || !slices.Equal(input.Data, []float32{1, 2, 4, 4}) {
		t.Fatal("edit was shared or not consumed", input.Data)
	}
}

// The second visit predicts the previous position's output. Moving to the
// next state therefore gets every target right, while the real positions miss.
func TestLayerReadoutControls(t *testing.T) {
	t.Parallel()
	var report modelapi.LayerReadout
	logits := []reference.Value{
		testcheck.Must(reference.NewMatrixRows([][]float32{{2, 1, 0}, {0, 1, 1}, {0, 0, 0}}))(t),
		testcheck.Must(reference.NewMatrixRows([][]float32{{0, 0, 2}, {2, 0, 0}, {0, 2, 0}}))(t),
		testcheck.Must(reference.NewMatrixRows([][]float32{{1000, 1, 0}, {0, 2, 1}, {0, 1, 2}}))(t),
	}
	testcheck.NoError(t, scoreLayerReadout(t.Context(), &report, []int{0, 0, 1}, 3, 3, func(i int) (reference.Value, error) { return logits[i], nil }))
	a, b, last := report.Layers[0], report.Layers[1], report.Layers[2]
	if a.Pass != 1 || a.Layer != 0 || b.Pass != 2 || b.Layer != 0 || last.Layer != 1 || last.Pass != 1 ||
		a.Agreement != 2.0/3 || a.ControlAgreement != 0 || b.Agreement != 0 || b.ControlAgreement != 1 || last.Agreement != 1 || last.ControlAgreement != 0 {
		t.Fatalf("wrong pass or control: %+v", report)
	}
	if a.Tokens[1].Rank != 1 || a.Tokens[2].Rank != 3 || a.Tokens[2].LogProbability != -math.Log(3) ||
		b.Tokens[0].Rank != 2 || b.Tokens[0].LogProbability != -(2+math.Log(1+2*math.Exp(-2))) || last.Tokens[0].LogProbability != 0 {
		t.Fatalf("wrong tie break, rank or normalization: %+v", report)
	}
	logits[1].Data[0] = float32(math.NaN())
	if err := scoreLayerReadout(t.Context(), &report, []int{0, 1, 2}, 3, 3, func(i int) (reference.Value, error) { return logits[i], nil }); err == nil {
		t.Fatal("accepted a nonfinite earlier layer")
	}
	encoder := fixtureRunner(model.Spec{CommonSpec: model.CommonSpec{Architecture: "bert"}}, model.Weights{})
	if _, _, err := encoder.ExtractLayerReadout(t.Context(), []tokenizer.TokenID{1, 2}, 0); !errors.Is(err, errors.ErrUnsupported) {
		t.Fatalf("encoder readout error = %v", err)
	}
}

// Opposite streams have zero mean. The learned gates give distinct
// magnitudes when the streams change signs.
func TestLayerReadoutMixesTheStreamsOnce(t *testing.T) {
	t.Parallel()
	spec := model.Spec{CommonSpec: model.CommonSpec{EmbeddingLength: 2}}
	spec.HyperConnectionCount, spec.HyperConnectionRank, spec.RMSNormEpsilon = 2, 1, 1e-6
	b := tensor.NewBuilder()
	feeds := map[*tensor.Tensor]reference.Value{}
	input := func(name string, data []float32, shape ...uint64) *tensor.Tensor {
		node := b.Input(name, dtype.F32, tensor.MustShape(shape...))
		feeds[node] = reference.Value{Data: data, Shape: node.Shape}
		return node
	}
	streams := input("streams", []float32{1, 1, -1, -1, -1, -1, 1, 1}, 2, 2, 2)
	last := input("last", []float32{2, 3, 4, 5}, 2, 2)
	head := model.LayerGraphWeights{
		HyperHeadNorm: input("norm", []float32{3, 1, 1, 3}, 4),
		HyperHeadDown: input("down", []float32{2, 0, 0, 0}, 4, 1),
		HyperHeadUp:   input("up", []float32{1, 1, 1, 1}, 1, 4),
	}
	e := deviceEncoder{layerInputCapture: testcheck.Must(newLayerInputCapture([]int32{1}, 3))(t), readout: &modelapi.LayerReadout{}}
	e.tap(b, spec, 1, streams)
	e.tap(b, spec, 2, last)
	testcheck.NoError(t, e.mixStreams(b, spec, head))
	if e.residuals[1] != last {
		t.Fatal("mixed the final residual twice")
	}
	got := testcheck.Must(reference.Execute([]*tensor.Tensor{e.nodes[0], e.residuals[0]}, feeds))(t)
	// Round at the same FP32 boundaries as the norm, SiLU, sigmoid
	// and weighted stream sum. The down projection doubles the
	// first coordinate before the two-stream average cancels it.
	mixed := func(sign float32) float32 {
		x := sign * float32(1/math.Sqrt(1+float64(spec.RMSNormEpsilon)))
		scale := 3 * x
		gate := scale / (1 + float32(math.Exp(float64(-scale))))
		weight := float32(1) / (1 + float32(math.Exp(float64(-gate))))
		return (scale*weight - x*weight) / 2
	}
	a, z := mixed(1), mixed(-1)
	if !slices.Equal(got[e.nodes[0]].Data, []float32{0, 0, 0, 0}) || !slices.Equal(got[e.residuals[0]].Data, []float32{a, -a, z, -z}) {
		t.Fatalf("structure / readout = %v / %v", got[e.nodes[0]], got[e.residuals[0]])
	}
}

func TestLayerReadoutUsesServedHostHead(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	r := testcheck.Must(openFixtureRunnerWithResidency(t, testutil.HermeticLlamaGGUF(t, 16), OpenOptions{}, recipe.ResidencyHostReference))(t)
	defer r.Close()
	ids := []tokenizer.TokenID{1, 4, 5, 6}
	if _, _, err := r.ExtractLayerReadout(ctx, ids[:1], 0); err == nil {
		t.Fatal("one position cannot supply a different control")
	}
	// A rank-one update only to the vocabulary head must affect readouts
	// exactly as it affects the ordinary one-position projection.
	h := heldForTest(r)
	hidden := testcheck.Must(r.Forward(ctx, ids))(t)
	head := r.outputTensor()
	r.loraAdapters = []loadedLoRA{{scale: 1, adapter: &model.LoRAAdapter{Weights: map[string]model.LoRAWeight{
		head.Name: {
			A: reference.Value{Shape: tensor.MustShape(8, 1), Data: []float32{1, 0, 0, 0, 0, 0, 0, 0}},
			B: reference.Value{Shape: tensor.MustShape(1, 8), Data: []float32{-5, 0, 0, 0, 0, 0, 0, 5}},
		},
	}}}}
	_, got, err := r.ExtractLayerReadout(ctx, ids, 0)
	testcheck.NoError(t, err)
	for i, target := range got.Emitted {
		row := testcheck.Must(h.logits(ctx, head, hidden.RowView(uint64(i)).Data))(t)
		nll := testcheck.Must(negativeLogProbability(row, int(target)))(t)
		if target != greedyTokenID(row) || got.Layers[0].Tokens[i].LogProbability != -nll {
			t.Fatalf("layer readout %v uses a different head than %v", got, row)
		}
	}
}
