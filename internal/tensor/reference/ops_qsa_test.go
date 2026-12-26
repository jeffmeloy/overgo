package reference

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

// The serial implementation at e1257b750 accumulated one column at a
// time. Preserve each bit across both KV heads, all quantization groups,
// and a noncontiguous selection with the maximum possible tail.
func TestQSAReferenceRows(t *testing.T) {
	const count = tensor.QSABudget + tensor.QSATailRows
	const pages = 2 * (count + 1) / tensor.QSABlockCells
	const codes = pages * tensor.QSABlockCells * tensor.QSAKeyValueHeads * tensor.QSAHeadWidth
	rng := rand.New(rand.NewPCG(41, 43))
	fill := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(rng.IntN(255) - 127)
		}
		return x
	}
	s := qsaHostState{keyCodes: fill(codes), valueCodes: fill(codes), keyScales: fill(codes / tensor.QSAScaleGroup), valueScales: fill(codes / tensor.QSAScaleGroup), table: make([]float32, pages)}
	for i := range s.table {
		s.table[i] = float32(pages - 1 - i)
	}
	for _, scales := range [][]float32{s.keyScales, s.valueScales} {
		for i, x := range scales {
			scales[i] = (x + 128) / 16384
		}
	}
	cells := make([]int, count)
	for i := range cells {
		cells[i] = 2 * i
	}
	query := fill(tensor.QSAQueryHeads * tensor.QSAHeadWidth)
	for i := range query {
		query[i] /= 128
	}
	output := make([]float32, len(query))
	allocs := testing.AllocsPerRun(1, func() { s.attend(cells, query, output) })
	h := sha256.New()
	testcheck.NoError(t, binary.Write(h, binary.LittleEndian, output))
	if got := fmt.Sprintf("%x", h.Sum(nil)); got != "0b30dbcf410b1a96f833c084a141bedc5dc9297f7046fba3c4656c47771548cd" {
		t.Errorf("changed reference output %s", got)
	}
	if allocs != 0 {
		t.Errorf("attention allocated %g times per query", allocs)
	}
	// Zero queries attend uniformly to their own prefix. Cell i stores
	// (i+1)*127 exactly, so the row mean is known without a second kernel.
	const kv = tensor.QSAKeyValueHeads * tensor.QSAHeadWidth
	const iw = tensor.QSAIndexerWidth
	for _, n := range []int{1, 32, 33} {
		blocks := (n + tensor.QSABlockCells - 1) / tensor.QSABlockCells
		values := blocks * tensor.QSABlockCells * kv
		inputs := make([]Value, tensor.QSAAttentionInputs)
		for slot, size := range map[int]int{
			qsaQuery: n * len(query), qsaKey: n * kv, qsaValue: n * kv, qsaIndexerKey: n * iw, qsaIndexerQuery: n * iw * tensor.QSAIndexerHeads,
			qsaIndexerNorm: iw, qsaKeyCodes: values, qsaValueCodes: values, qsaKeyScales: values / tensor.QSAScaleGroup,
			qsaValueScales: values / tensor.QSAScaleGroup, qsaPageTable: blocks, qsaPooled: (blocks + tensor.QSAPooledSpare) * iw,
			qsaBlockPosition: 1, qsaPositions: n * tensor.QSAPositionAxes, qsaRopeCos: n * tensor.QSARotated / 2,
		} {
			inputs[slot].Data = make([]float32, size)
		}
		for page := range blocks {
			inputs[qsaPageTable].Data[page] = float32(page)
		}
		a := tensor.QSAAttentionAttributes{Cells: make([]uint32, n), Epsilon: 1e-6}
		for i := range n {
			a.Cells[i] = uint32(i)
			for j := range kv {
				inputs[qsaValue].Data[i*kv+j] = float32((i + 1) * 127)
			}
		}
		got := testcheck.Must(qsaAttention(tensor.MustShape(tensor.QSAAttentionOutputValues(uint64(n))), inputs, a))(t)
		for j, x := range got.Data[:n*len(query)] {
			if want := float32((j/len(query)+2)*127) / 2; x != want {
				t.Fatalf("batch %d output %d = %g, want %g", n, j, x, want)
			}
		}
	}
}
