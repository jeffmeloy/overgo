package executor

import (
	"math"
	"math/rand/v2"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestAttentionBlockReplayPreservesVisibility transposes the query-to-key relation offline.
// A logical block indexes work. It never grants access to other keys in that block.
func TestAttentionBlockReplayPreservesVisibility(t *testing.T) {
	const (
		width = 128
		block = 64
		rows  = 2*block + 1
		keys  = 3*block + 5
		start = keys - rows
	)
	scale := float32(1 / math.Sqrt(width))
	draws := rand.New(rand.NewPCG(rows, keys))
	builder := tensor.NewBuilder()
	feeds := map[*tensor.Tensor]reference.Value{}
	input := func(name string, n uint64) *tensor.Tensor {
		x := builder.Input(name, dtype.F32, tensor.MustShape(width, 1, n))
		data := make([]float32, n*width)
		for i := range data {
			data[i] = float32(draws.NormFloat64())
		}
		feeds[x] = reference.Value{Shape: x.Shape, Data: data}
		return x
	}
	q, k, v := input("q", rows), input("k", keys), input("v", keys)
	// A high-scoring last key exposes both future leakage and lossy tail pruning.
	query, key, value := feeds[q].Data, feeds[k].Data, feeds[v].Data
	query[0] = 16
	key[(keys-1)*width] = 16
	value[(keys-1)*width] = 4

	type partial struct {
		peak, sum float64
		out       [width]float64
	}
	add := func(dst *partial, x partial) {
		if dst.sum == 0 {
			*dst = x
			return
		}
		peak := max(dst.peak, x.peak)
		a, b := math.Exp(dst.peak-peak), math.Exp(x.peak-peak)
		dst.peak, dst.sum = peak, a*dst.sum+b*x.sum
		for d := range dst.out {
			dst.out[d] = a*dst.out[d] + b*x.out[d]
		}
	}
	// A row's slice is an ordered multiset. -1 is padding and repeated IDs
	// count twice, even when they belong to the same logical block.
	replay := func(name string, causal bool, window int, selected [][]int, tile int, expectSaving bool) []partial {
		t.Helper()
		var node *tensor.Tensor
		if selected == nil {
			options := tensor.AttentionOptions{Scale: scale, Causal: causal, Window: uint32(window)}
			if causal {
				options.QueryStart = start
			}
			node = builder.AttentionWithOptions(q, k, v, options)
		} else {
			indices := builder.Input(name, dtype.F32, tensor.MustShape(uint64(len(selected[0])), rows))
			var ids []float32
			for _, row := range selected {
				for _, id := range row {
					ids = append(ids, float32(id))
				}
			}
			feeds[indices] = reference.Value{Shape: indices.Shape, Data: ids}
			node = builder.SparseAttentionWithOffset(q, k, v, indices, scale, causal, start)
		}
		testcheck.NoError(t, builder.Err())
		want := testcheck.Must(reference.Execute([]*tensor.Tensor{node}, feeds))(t)[node].Data
		// Reverse lists contain only visible edges. Count distinct key loads
		// per query tile and across the entire reverse scan, before any caches.
		var reverse [(keys + block - 1) / block][rows][]int
		loads := map[[2]int]bool{}
		unique := map[int]bool{}
		ids := 0
		for row := range rows {
			visit := func(id int) {
				if id < 0 || (causal && id > start+row) || (window > 0 && id <= start+row-window) {
					return
				}
				b := id / block
				reverse[b][row] = append(reverse[b][row], id)
				loads[[2]int{row / tile, id}], unique[id] = true, true
				if selected != nil {
					ids++
				}
			}
			if selected != nil {
				for _, id := range selected[row] {
					visit(id)
				}
			} else {
				for id := range keys {
					visit(id)
				}
			}
		}
		var out [rows]partial
		partials := 0
		for b := len(reverse) - 1; b >= 0; b-- {
			for row, list := range reverse[b] {
				if len(list) == 0 {
					continue
				}
				var local partial
				for _, id := range list {
					var x partial
					x.sum = 1
					for d := range width {
						x.peak += float64(query[row*width+d]) * float64(key[id*width+d])
						x.out[d] = float64(value[id*width+d])
					}
					x.peak *= float64(scale)
					add(&local, x)
				}
				add(&out[row], local)
				partials++
			}
		}
		for row := range out {
			p := &out[row]
			for d := range p.out {
				p.out[d] /= p.sum
				if float32(p.out[d]) != want[row*width+d] {
					t.Fatalf("%s row %d channel %d: got %g, reference %g", name, row, d, p.out[d], want[row*width+d])
				}
			}
		}
		// Optimistic device traffic model in F32. Write and read a CSR index
		// (block offsets, query and span per partial, explicit IDs), and each
		// partial including max and sum. Each extra split rereads its query.
		saved := (len(loads) - len(unique)) * 2 * width * 4
		index := 2 * 4 * (len(reverse) + 1 + 2*partials + ids)
		merge := 2*4*partials*(width+2) + (partials-rows)*width*4
		t.Logf("%s: %d query-first loads, %d unique, %d B saved, %d B index traffic, %d B split and merge traffic", name, len(loads), len(unique), saved, index, merge)
		if (saved > index+merge) != expectSaving {
			t.Fatalf("%s: unexpected byte balance %d", name, saved-index-merge)
		}
		return out[:]
	}

	// The dense baseline already reuses each tile across 64 queries.
	const denseRows = int(attentionRegistersRows)
	dense := replay("dense", false, 0, nil, denseRows, false)
	replay("window", true, block+3, nil, denseRows, false)
	var shared, disjoint, pruned [rows][]int
	for row := range rows {
		shared[row] = []int{-1, keys - 1, row % block}
		for i := range block {
			shared[row] = append(shared[row], (row+i)%block)
		}
		disjoint[row] = []int{start + row}
		for id := range keys - keys%block {
			pruned[row] = append(pruned[row], id)
		}
	}
	// The sparse baseline shares keys across heads of one query at a time.
	replay("shared", true, 0, shared[:], 1, true)
	replay("disjoint", true, 0, disjoint[:], 1, false)
	// This deliberately changes the dense contract. Measure it separately.
	short := replay("pruned", false, 0, pruned[:], denseRows, false)
	var mass, worst float64
	for row, p := range dense {
		s := short[row]
		mass += 1 - math.Exp(s.peak-p.peak)*s.sum/p.sum
		for d, y := range p.out {
			worst = max(worst, math.Abs(y-s.out[d]))
		}
	}
	t.Logf("omitting the final %d keys loses mean softmax mass %.6f, maximum output error %.6f", keys%block, mass/rows, worst)
	if !(mass > 0 && mass <= rows && worst > 1) {
		t.Fatal("the omitted high-scoring key must change the dense result")
	}
}
