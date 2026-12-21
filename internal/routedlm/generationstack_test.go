package routedlm

import (
	"bytes"
	"errors"
	"io"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"overgo/internal/corepool"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

type stalledBranchReader struct {
	*bytes.Reader
	release chan struct{}
	started atomic.Int32
}

func (r *stalledBranchReader) ReadAt(dst []byte, off int64) (int, error) {
	r.started.Add(1)
	<-r.release
	return r.Reader.ReadAt(dst, off)
}

func TestBranchStagingReadsIndependentRanges(t *testing.T) {
	workers := corepool.Cache.Size()
	synctest.Test(t, func(t *testing.T) {
		// One byte per MiB of the seven projections, in upload order.
		payload := make([]byte, 368)
		for i := range payload {
			payload[i] = byte(i + 1)
		}
		reader := &stalledBranchReader{Reader: bytes.NewReader(payload), release: make(chan struct{})}
		matrix := func(name string, start, end int64) branchTensorPlan {
			n := (end - start) / 2
			tensor := testcheck.Must(safetensors.NewTensor(name, "BF16", []uint64{uint64(n)}, reader, start, end-start))(t)
			return branchTensorPlan{tensor: tensor, elements: int(n)}
		}
		norm := branchTensorPlan{tensor: testcheck.Must(safetensors.NewTensor("norm", "BF16", []uint64{1},
			bytes.NewReader([]byte{0x80, 0x3f}), 0, 2))(t), elements: 1}
		plan := branchLayerPlan{
			inputNorm: norm, postNorm: norm, qNorm: []branchTensorPlan{norm}, kNorm: []branchTensorPlan{norm},
			q: matrix("q", 0, 32), k: matrix("k", 32, 40), v: matrix("v", 40, 48), o: matrix("o", 48, 80),
			gate: matrix("gate", 80, 176), up: matrix("up", 176, 272), down: matrix("down", 272, 368),
		}
		var staging BranchLayerWeights
		done := make(chan error, 1)
		go func() { done <- plan.loadInto(&staging) }()
		synctest.Wait()
		if workers > 1 && reader.started.Load() < 2 {
			t.Error("one stalled range blocked every other branch read")
		}
		close(reader.release)
		testcheck.NoError(t, <-done)
		one := []byte{0, 0, 0x80, 0x3f}
		want := [][]byte{one, payload[:32], payload[32:40], payload[40:48], payload[48:80],
			one, one, one, payload[80:176], payload[176:272], payload[272:]}
		for i, part := range branchWeightParts(staging) {
			if !bytes.Equal(part, want[i]) {
				t.Errorf("upload part %d = %x, want %x", i, part, want[i])
			}
		}
		// Reusing a full previous layer must not hide a missing final byte.
		reader.Reset(payload[:len(payload)-1])
		if err := plan.loadInto(&staging); !errors.Is(err, io.EOF) {
			t.Errorf("short down projection returned %v, want EOF", err)
		}
	})
}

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
