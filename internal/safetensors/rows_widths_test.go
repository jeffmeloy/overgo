package safetensors

import (
	"encoding/binary"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestTensorRowsF32ReadsEveryFloatWidth holds the one row gather to the three float widths its readers store
// (SQA-730): routedlm's embedding and head rows are BF16 or F32 and latentvideo's text embedding rows F16 as well, each
// of which had its own copy of the gather.
func TestTensorRowsF32ReadsEveryFloatWidth(t *testing.T) {
	t.Parallel()
	values := []float32{1, 2, 3, 4, 5, 6}
	// Each value is exact in every width: F16 1..6 are 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600.
	f16 := []uint16{0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600}
	encoded := map[string][]byte{"F32": make([]byte, 4*len(values)), "F16": make([]byte, 2*len(values)), "BF16": make([]byte, 2*len(values))}
	for index, value := range values {
		binary.LittleEndian.PutUint32(encoded["F32"][4*index:], math.Float32bits(value))
		binary.LittleEndian.PutUint16(encoded["F16"][2*index:], f16[index])
		binary.LittleEndian.PutUint16(encoded["BF16"][2*index:], uint16(math.Float32bits(value)>>16))
	}
	tensors := map[string]testTensor{}
	for dataType, data := range encoded {
		tensors[dataType] = testTensor{dataType: dataType, shape: []uint64{3, 2}, data: data}
	}
	directory := t.TempDir()
	writeShard(t, filepath.Join(directory, "model.safetensors"), tensors)
	source := testcheck.Must(OpenSource(directory))(t)
	defer source.Close()
	for dataType := range encoded {
		rows, err := TensorRowsF32(source.Tensors[dataType], 2, []int{2, 0})
		if err != nil || !slices.Equal(rows, []float32{5, 6, 1, 2}) {
			t.Errorf("%s rows 2 and 0 read %v, err=%v; want [5 6 1 2]", dataType, rows, err)
		}
	}
}
