package latentvideo

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"
	"unsafe"

	"overgo/internal/graphruntime"
	"overgo/internal/pytorchzip"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// Check both checkpoint layouts before any CUDA allocation. The block's
// indexed inputs must follow the checkpoint plan, including the F32 bias.
func TestUMT5StreamBindings(t *testing.T) {
	cfg := encoderConfig{Layers: 2, Dim: 4096, Heads: 64, FFNDim: 10240, RelativeBuckets: 32, NormEps: 1e-6}
	for _, storage := range []dtype.Type{dtype.BF16, dtype.F8E4M3} {
		full := testcheck.Must(compileUMT5Program(cfg, 17, storage, false))(t)
		part := testcheck.Must(compileUMT5Program(cfg, 17, storage, true))(t)
		if len(part.weights) != 1 || part.weights[0].Name != "norm.weight" || len(part.blockWeights) != blockTensorCount || !tensor.Compatible(part.block, part.Embed) {
			t.Fatal("unexpected streamed UMT5 graph boundary")
		}
		for i, name := range encoderBlockTensorNames(1) {
			if !tensor.Compatible(part.blockWeights[i], full.weights.Node(name)) || part.blockWeights[i].Name != encoderBlockTensorNames(0)[i] {
				t.Fatal("wrong streamed UMT5 input for", name)
			}
		}
		block := testcheck.Must(graphruntime.CompileResidentProgram("umt5 block", part.blockWeights, []*tensor.Tensor{part.block}))(t)
		testcheck.Must(graphruntime.CompileResidentProgram("umt5 norm", []*tensor.Tensor{part.Embed}, []*tensor.Tensor{part.Output}))(t)
		reserve := testcheck.Must(block.Graph.RetainedPoolBytes(block.Inputs, part.blockWeights))(t)
		if reserve < 2*testcheck.Must(part.Embed.Shape.Bytes(dtype.F32))(t) {
			t.Fatal("missing simultaneous input and output leases")
		}
	}
}

// heldTensor is a checkpoint that gives back the values it holds, so a test sees whether what is uploaded is them, and
// records whether a read was handed storage to reuse.
type heldTensor struct {
	words  []uint16
	floats []float32
	reused *bool
}

func (h heldTensor) ReadBinding(pytorchzip.TensorBinding) ([]float32, error) { return h.floats, nil }
func (h heldTensor) ReadBindingValues([]pytorchzip.TensorBinding) ([][]float32, error) {
	return [][]float32{h.floats}, nil
}
func (h heldTensor) ReadBF16(_ pytorchzip.TensorBinding, scratch []uint16) ([]uint16, error) {
	*h.reused = *h.reused || scratch != nil
	return h.words, nil
}
func (h heldTensor) ReadTensorRows(pytorchzip.TensorBinding, []int, int) ([]float32, error) {
	return h.floats, nil
}
func (h heldTensor) Close() error { return nil }

// TestUMT5PayloadIsTheValuesRead: the bytes the text encoder's weight uploads are the values its checkpoint read,
// little-endian as the card reads them, and not a copy made of them word by word; the read is handed no storage to
// reuse, so the slab it returns is the payload's alone until the upload that takes it returns.
func TestUMT5PayloadIsTheValuesRead(t *testing.T) {
	held := heldTensor{words: []uint16{0x3f80, 0xbf80, 0x0001, 0x7f7f}, floats: []float32{1, -2.5, 0, float32(math.Pi)}, reused: new(bool)}
	var words, floats []byte
	for _, word := range held.words {
		words = binary.LittleEndian.AppendUint16(words, word)
	}
	for _, value := range held.floats {
		floats = binary.LittleEndian.AppendUint32(floats, math.Float32bits(value))
	}
	for _, c := range []struct {
		storage dtype.Type
		read    unsafe.Pointer
		want    []byte
	}{
		{dtype.BF16, unsafe.Pointer(unsafe.SliceData(held.words)), words},
		{dtype.F32, unsafe.Pointer(unsafe.SliceData(held.floats)), floats},
	} {
		payload, err := umt5Payload(held, pytorchzip.TensorBinding{}, c.storage)
		if err != nil {
			t.Fatalf("%s payload: %v", c.storage, err)
		}
		if !slices.Equal(payload, c.want) {
			t.Fatalf("%s payload %x, want %x", c.storage, payload, c.want)
		}
		if unsafe.Pointer(unsafe.SliceData(payload)) != c.read {
			t.Fatalf("%s payload is a copy of the values read, not them", c.storage)
		}
	}
	if *held.reused {
		t.Fatal("the BF16 read was handed storage to reuse, so its slab is not the payload's alone")
	}
}
