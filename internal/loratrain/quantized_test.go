package loratrain

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/densecausal"
	"overgo/internal/gguf"
	"overgo/internal/tensorcatalog"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// quantizedLayers is the depth of the fixture the test trains over: enough layers that the
// scratch one layer reads through is a small part of what a dense model would hold.
const quantizedLayers = 6

// TestQuantizedBaseHoldsNoFullSizeWeightGradients holds a step over a quantized base to
// the gradients of one layer at a time: as each layer's backward finishes its weight
// gradients are projected to the factors' and released, so the full-size gradient values
// live at once never exceed one layer's seven projections, where holding every layer's
// until the end would need the layers' sum; and the factors it leaves are, to the last
// bit, what projecting every layer's gradients at the end gives.
func TestQuantizedBaseHoldsNoFullSizeWeightGradients(t *testing.T) {
	t.Parallel()
	path := testutil.QuantizedDenseGGUF(t, quantizedLayers)
	frozen := testcheck.Must(densecausal.LoadGGUFFrozen(path, Adapts(nil)))(t)
	trainer := testcheck.Must(New(frozen, Config{Rank: 4, Alpha: 8, Seed: 1}))(t)
	var oneLayer int
	for name, module := range trainer.Adapter().Modules {
		if layer, _ := moduleLayer(name); layer == 0 {
			oneLayer += module.Out * module.In
		}
	}
	var peak, settles int
	trainer.onSettle = func(live int) { peak, settles = max(peak, live), settles+1 }
	if _, err := trainer.Step(periodic, nil, 0.02, 0.9); err != nil {
		t.Fatal(err)
	}
	if settles != quantizedLayers {
		t.Fatalf("the step settled %d layers, want each of %d", settles, quantizedLayers)
	}
	if peak > oneLayer || peak == 0 {
		t.Fatalf("a step held %d full-size gradient values at once, want no more than one layer's %d (all %d layers' would be %d)", peak, oneLayer, quantizedLayers, oneLayer*quantizedLayers)
	}

	// The factors are the ones every layer's gradients projected at the end give.
	second := testcheck.Must(densecausal.LoadGGUFFrozen(path, Adapts(nil)))(t)
	reference := testcheck.Must(New(second, Config{Rank: 4, Alpha: 8, Seed: 1}))(t)
	_, grads, err := second.MaskedLossAndLayerGradsOf(periodic, nil, reference.adapted, nil)
	testcheck.NoError(t, err)
	testcheck.NoError(t, projectAll(reference, grads))
	for name, gradient := range reference.gradients {
		if !slices.Equal(gradient, trainer.gradients[name]) {
			t.Fatalf("%s: the gradient projected as each layer finished differs from the one projected at the end", name)
		}
	}
}

// TestAdapterOnQuantizedBase trains the same adapter over a Q8_0 GGUF held two ways,
// every weight dequantized at load and the adapted projections kept as stored and
// dequantized as each layer reads them: the two runs have the same losses and end
// with the same factors, to the last bit, since the weights the layers read are the
// same; the second model holds under half the weight bytes of the first; stopping
// the update returns it to the base; and a model with frozen weights is refused
// anything but an adapter over them.
func TestAdapterOnQuantizedBase(t *testing.T) {
	t.Parallel()
	path := testutil.QuantizedDenseGGUF(t, quantizedLayers)
	batches := make([][]int, 6)
	for index := range batches {
		batches[index] = periodic
	}
	config := Config{Rank: 4, Alpha: 8, Seed: 1}

	dense := testcheck.Must(densecausal.LoadGGUF(path))(t)
	frozen := testcheck.Must(densecausal.LoadGGUFFrozen(path, Adapts(nil)))(t)
	if !frozen.Frozen("model.layers.0.self_attn.q_proj.weight") || !frozen.Frozen("model.layers.5.mlp.down_proj.weight") || frozen.Frozen("model.embed_tokens.weight") {
		t.Fatal("the model froze the wrong weights: want the seven projections of every layer, and nothing else")
	}
	var denseFull, frozenFull, frozenStored, frozenScratch int
	for _, values := range dense.Weights {
		denseFull += len(values) * 4
	}
	for _, values := range frozen.Weights {
		frozenFull += len(values) * 4
	}
	file := testcheck.Must(gguf.Open(path))(t)
	scratchByKind := map[string]int{}
	for _, info := range file.Tensors {
		name, ok := tensorcatalog.HFDenseTensorName(info.Name)
		if !ok || !frozen.Frozen(name) {
			continue
		}
		frozenStored += int(info.Size)
		kind := name
		if rest, found := strings.CutPrefix(name, "model.layers."); found {
			if _, suffix, found := strings.Cut(rest, "."); found {
				kind = suffix
			}
		}
		elements := 1
		for _, extent := range frozen.Shapes[name] {
			elements *= extent
		}
		if elements*4 > scratchByKind[kind] {
			scratchByKind[kind] = elements * 4
		}
	}
	testcheck.NoError(t, file.Close())
	for _, size := range scratchByKind {
		frozenScratch += size
	}
	t.Logf("weight bytes: dense %d, with frozen weights %d (%d full, %d stored, %d scratch)", denseFull, frozenFull+frozenStored+frozenScratch, frozenFull, frozenStored, frozenScratch)
	if resident := frozenFull + frozenStored + frozenScratch; resident*2 >= denseFull {
		t.Fatalf("the model with frozen weights holds %d bytes (%d full, %d stored, %d scratch) against the dense model's %d: want under half", resident, frozenFull, frozenStored, frozenScratch, denseFull)
	}
	base := loss(t, dense, periodic)
	if got := loss(t, frozen, periodic); got != base {
		t.Fatalf("before an adapter the frozen model's loss is %v, the dense model's %v", got, base)
	}

	denseTrainer := testcheck.Must(New(dense, config))(t)
	frozenTrainer := testcheck.Must(New(frozen, config))(t)
	denseLosses := testcheck.Must(denseTrainer.Train(batches, nil, 0.02, 0.9, nil))(t)
	frozenLosses := testcheck.Must(frozenTrainer.Train(batches, nil, 0.02, 0.9, nil))(t)
	if !slices.Equal(denseLosses, frozenLosses) {
		t.Fatalf("losses differ: dense %v, frozen %v", denseLosses, frozenLosses)
	}
	if denseLosses[len(denseLosses)-1] >= denseLosses[0] {
		t.Fatalf("the adapter did not lower the loss: %v", denseLosses)
	}
	for name, module := range denseTrainer.Adapter().Modules {
		other := frozenTrainer.Adapter().Modules[name]
		if !slices.Equal(module.Down, other.Down) || !slices.Equal(module.Up, other.Up) {
			t.Fatalf("%s: the factors differ between the dense and the frozen run", name)
		}
	}
	if got, want := loss(t, frozen, periodic), loss(t, dense, periodic); got != want {
		t.Fatalf("after training the frozen model's loss is %v, the dense model's %v", got, want)
	}

	frozenTrainer.RestoreBase()
	if got := loss(t, frozen, periodic); got != base {
		t.Fatalf("with the update stopped the loss is %v, the base's %v", got, base)
	}
	if _, err := frozen.TrainingPlan(); err == nil {
		t.Error("a model with frozen weights was given a plan to train its own")
	}
	if _, err := densecausal.LoadGGUFFrozen(path, nil); err == nil {
		t.Error("freezing weights without naming them was accepted")
	}
}
