package routedlm

import (
	"bytes"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

func TestGenerationRetainedPrefixDirectBinding(t *testing.T) {
	b := tensor.NewBuilder()
	row := b.Input("row", dtype.F32, tensor.MustShape(1))
	prefixKey := b.Input("prefix-key", dtype.F32, tensor.MustShape(1))
	prefixValue := b.Input("prefix-value", dtype.F32, tensor.MustShape(1))
	output := b.Add(b.Add(row, prefixKey), prefixValue)
	indexed := testcheck.Must(executor.CompileIndexed(output))(t)
	rowSlot, _ := indexed.Graph.InputSlot(row)
	keySlot, _ := indexed.Graph.InputSlot(prefixKey)
	valueSlot, _ := indexed.Graph.InputSlot(prefixValue)
	graph := &DeviceGenerationLayerGraph{
		Row: row, PrefixKey: prefixKey, PrefixValue: prefixValue,
		Vision: DevicePrefillBranch{},
	}
	branch := &generationStackBranch{
		IndexedGraph: indexed, graph: graph,
		prefixKey: keySlot, prefixValue: valueSlot,
		prefixKeys: []driver.DevicePtr{11, 12}, prefixValues: []driver.DevicePtr{21, 22},
		row: 31,
	}
	branch.Inputs.Pointers[rowSlot] = branch.row
	branch.bindPrefix(1)
	if branch.Inputs.Pointers[keySlot] != 12 || branch.Inputs.Pointers[valueSlot] != 22 || branch.Inputs.Pointers[rowSlot] != 31 {
		t.Fatalf("generation inputs=%v", branch.Inputs.Pointers)
	}
}

func TestBF16MatrixDeviceBytesPreserveStorage(t *testing.T) {
	raw := []byte{1, 2, 3, 4}
	if got := bf16MatrixBytes(BF16Matrix{Raw: raw, In: 2, Out: 1}); !bytes.Equal(got, raw) {
		t.Fatalf("raw device bytes=%v", got)
	}
	words := []uint16{0x1234, 0xabcd}
	if got := bf16MatrixBytes(BF16Matrix{Data: words, In: 2, Out: 1}); !bytes.Equal(got, driver.Bytes(words)) {
		t.Fatalf("decoded device bytes=%v", got)
	}
}

// TestBranchWeightBytesNeedsOnlyHeaders checks admission with no readable payload.
func TestBranchWeightBytesNeedsOnlyHeaders(t *testing.T) {
	cfg := Config{HiddenSize: 4, IntermediateSize: 6, NumHiddenLayers: 2, NumAttentionHeads: 2, NumKeyValueHeads: 1, HeadDim: 2}
	binding := SenseNovaBinding()
	for branch := range 2 {
		source := &safetensors.Source{Tensors: make(map[string]safetensors.Tensor)}
		for layer := range cfg.NumHiddenLayers {
			add := func(suffix, kind string, count uint64) {
				name := binding.LayerTensorName(layer, branch, suffix)
				shape := []uint64{count}
				size := testcheck.Must(safetensors.TensorBytes(kind, shape))(t)
				source.Tensors[name] = testcheck.Must(safetensors.NewTensor(name, kind, shape, bytes.NewReader(nil), 0, int64(size)))(t)
			}
			for suffix, elements := range map[string]uint64{
				suffixQProj: 16, suffixKProj: 8, suffixVProj: 8, suffixOProj: 16,
				suffixGateProj: 24, suffixUpProj: 24, suffixDownProj: 24,
			} {
				add(suffix, "BF16", elements)
			}
			add(suffixInputNorm, "F32", 4)
			add(suffixPostNorm, "F16", 4)
			for _, sections := range [][]string{binding.QNormSections, binding.KNormSections} {
				for _, suffix := range sections {
					add(suffix, "BF16", 1)
				}
			}
		}
		// Each layer uploads 120 BF16 matrix values and 12 F32 norm values.
		if got, err := BranchWeightBytes(source, cfg, binding, branch); err != nil || got != 2*(120*2+12*4) {
			t.Errorf("branch %d admission from headers = %d bytes, %v", branch, got, err)
		}
		delete(source.Tensors, binding.LayerTensorName(1, branch, suffixDownProj))
		if _, err := BranchWeightBytes(source, cfg, binding, branch); err == nil {
			t.Errorf("branch %d admitted without the last layer's down projection", branch)
		}
	}
}
