package executor

import (
	"math"
	"math/rand/v2"
	"slices"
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

// TestAttentionSensitivityReplay tests query-weighted reconstruction error
// and guidance differences inspired by MACaQ and Diff4Diff (huawei-csl/MACaQ
// at 5509bc081ce5f46948e548c7b56857b09cabf77e). Only the keys lose precision.
// A changed correlation can defeat calibration even at the same scale and norm.
func TestAttentionSensitivityReplay(t *testing.T) {
	const width = tensor.QSAScaleGroup
	// Each key is one group. An exact maximum of 127 fixes the stored
	// FP16 scale at one, including for channels the queries never read.
	keys := func(rows int, sign float32) ([]float32, []float32) {
		draws := rand.New(rand.NewPCG(width, uint64(rows)))
		raw := make([]float32, rows*width)
		for row := range rows {
			k := raw[row*width:][:width]
			for i := range k {
				k[i] = float32(draws.IntN(5) - 2)
			}
			// A one-code margin separates the first two keys. Their
			// rounding errors reinforce along one direction and cancel
			// along the other. The remaining keys trail the pair along
			// the reinforcing direction.
			if row < 2 {
				k[0], k[1] = 3, float32(3-row)
			}
			residual := float32(2*(row%2)-1) * 0.375
			k[0] += residual
			k[1] = sign * (k[1] + residual)
			k[width-1] = 127
		}
		packed := make([]float32, len(raw))
		for i, x := range raw {
			packed[i] = float32(math.RoundToEven(float64(x)))
		}
		return raw, packed
	}

	// Estimate E[e_i²] and one E[e_i e_j] on separate rows. Never fit
	// on a query, key or output from either of the held-out grids.
	var diagonal [width]float64
	var cross float64
	const calibration = 32
	raw, packed := keys(calibration, 1)
	for row := range calibration {
		var e [width]float64
		for ch := range width {
			i := row*width + ch
			e[ch] = float64(raw[i] - packed[i])
			diagonal[ch] += e[ch] * e[ch] / calibration
		}
		cross += e[0] * e[1] / calibration
	}
	// Equal norms include a sign reversal and a direction with no error.
	queries := [][width]float32{{1, 1}, {1, -1}, {-1, -1}, {2: 1, 3: 1}}
	t.Logf("before quantization: the diagonal estimate reads %d F32 profile bytes and weights %d squared query channels, one cross term adds %d bytes",
		width*f32Bytes, width, f32Bytes)
	for _, grid := range []struct {
		name string
		rows int
		sign float32
	}{
		{"image", 8 * 8, 1}, {"clip", 3 * 8 * 8, -1},
	} {
		t.Run(grid.name, func(t *testing.T) {
			k, rounded := keys(grid.rows, grid.sign)
			b := tensor.NewBuilder()
			feeds := map[*tensor.Tensor]reference.Value{}
			input := func(name string, data []float32) *tensor.Tensor {
				x := b.Input(name, dtype.F32, tensor.MustShape(width, 1, uint64(len(data)/width)))
				feeds[x] = reference.Value{Shape: x.Shape, Data: data}
				return x
			}
			var all []float32
			for _, q := range queries {
				all = append(all, q[:]...)
			}
			// Values identify the two leading keys independently of their scores.
			values := make([]float32, len(k))
			values[0], values[width+1] = 1, 1
			q, v := input("query", all), input("values", values)
			options := tensor.AttentionOptions{Scale: 1}
			base := b.AttentionWithOptions(q, input("raw", k), v, options)
			low := b.AttentionWithOptions(q, input("rounded", rounded), v, options)
			testcheck.NoError(t, b.Err())
			out := testcheck.Must(reference.Execute([]*tensor.Tensor{base, low}, feeds))(t)
			var branch [2]float64
			var scoreError, outputError [3]float64
			var flips int
			for i, query := range queries {
				var norm, predicted, actual float64
				for ch, x := range query {
					square := float64(x * x)
					norm += square
					predicted += square * diagonal[ch]
				}
				paired := predicted + 2*float64(query[0]*query[1])*cross
				for row := range grid.rows {
					var diff float64
					for ch, x := range query {
						at := row*width + ch
						diff += float64(x) * float64(k[at]-rounded[at])
					}
					actual += diff * diff
				}
				actual /= float64(grid.rows)
				a, z := out[base].Data[i*width:][:width], out[low].Data[i*width:][:width]
				flip := (a[0] > a[1]) != (z[0] > z[1])
				if i < 2 {
					branch[i] = float64(z[0]) - float64(a[0])
					if flip {
						flips++
					}
					if flip != (actual > 0) {
						t.Fatalf("query %d unexpected ranking %v to %v", i, a[:2], z[:2])
					}
				}
				// Dyadic residuals make these identities exact. A unit
				// quantization step with uniform noise predicts norm/12.
				if norm != 2 || (actual == 0) != slices.Equal(a, z) || (paired == actual) != (grid.sign > 0 || predicted == 0) {
					t.Fatalf("query %d squared error %g, calibrated %g, paired %g", i, actual, predicted, paired)
				}
				distance := math.Hypot(float64(a[0])-float64(z[0]), float64(a[1])-float64(z[1]))
				if i < len(scoreError) {
					scoreError[i], outputError[i] = actual, distance
				}
				t.Logf("query %d score MSE: scale %g diagonal %g paired %g actual %g, first pair reversed %t, output error %g",
					i, norm/12, predicted, paired, actual, flip, distance)
			}
			if flips != 1 || scoreError[0] == scoreError[1] {
				t.Fatal("the equal-norm pair must expose one rank reversal and two distinct score errors")
			}
			if scoreError[0] != scoreError[2] || grid.sign > 0 && outputError[0] <= outputError[2] {
				t.Fatalf("sign reversal: squared score errors %v, output errors %v", scoreError, outputError)
			}
			// Sweep guidance on the difference without retaining another live branch.
			for _, gain := range []float64{1, 2, 4} {
				guided := branch[1] + gain*(branch[0]-branch[1])
				if gain == 4 && math.Abs(guided) <= max(math.Abs(branch[0]), math.Abs(branch[1])) {
					t.Fatalf("guidance did not amplify branch errors %v", branch)
				}
				t.Logf("guidance %g first value error %g", gain, guided)
			}
		})
	}
}

// TestGuidedAttentionReuse checks that shared image dots still need
// separate masked normalization, values and quantization statistics.
func TestGuidedAttentionReuse(t *testing.T) {
	t.Run("Krea", func(t *testing.T) {
		// One group of four query heads. The text ends inside a key tile.
		const width, heads, text, image = 128, 4, 3, 65
		const rows = text + image
		draws := rand.New(rand.NewPCG(text, image))
		random := func(n int) []float32 {
			x := make([]float32, n)
			for i := range x {
				x[i] = float32(draws.NormFloat64())
			}
			return x
		}
		type branch struct{ q, k, v, bias, want []float32 }
		var pair [2]branch
		scale := float32(1 / math.Sqrt(width))
		for i := range pair {
			x := &pair[i]
			x.q, x.k, x.v, x.bias = random(rows*heads*width), random(rows*width), random(rows*width), make([]float32, rows)
			x.bias[text-1-i] = -1e9
			for j := range text * width {
				x.v[j] *= []float32{0.5, 1.75}[i]
			}
			if i == 1 {
				copy(x.q[text*heads*width:], pair[0].q[text*heads*width:])
				copy(x.k[text*width:], pair[0].k[text*width:])
				copy(x.v[text*width:], pair[0].v[text*width:])
				// A masked text outlier still reaches Sage's channel statistics.
				x.k[width], x.v[width] = 1024, 2048
			}
			b := tensor.NewBuilder()
			feeds := map[*tensor.Tensor]reference.Value{}
			input := func(name string, data []float32, dims ...uint64) *tensor.Tensor {
				node := b.Input(name, dtype.F32, tensor.MustShape(dims...))
				feeds[node] = reference.Value{Shape: node.Shape, Data: data}
				return node
			}
			q, k, v := b.BF16Round(input("q", x.q, width, heads, rows)), b.BF16Round(input("k", x.k, width, 1, rows)), b.BF16Round(input("v", x.v, width, 1, rows))
			out := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{KeyBias: input("bias", x.bias, rows), Scale: scale})
			testcheck.NoError(t, b.Err())
			x.want = testcheck.Must(reference.Execute([]*tensor.Tensor{out}, feeds))(t)[out].Data
		}
		// Sage centers K across the whole sequence and scales each V channel
		// against its maximum. Even the final all-image tile sees both changes.
		stats := func(x branch) (float64, float64) {
			var sum, peak float64
			for i := range rows {
				sum += float64(x.k[i*width])
				peak = max(peak, math.Abs(float64(x.v[i*width])))
			}
			return sum / rows, peak / 448
		}
		a, b := stats(pair[0])
		c, d := stats(pair[1])
		if a == c || b == d {
			t.Fatal("changed text must change both Sage statistics")
		}
		for _, x := range pair {
			dtype.RoundBF16Slice(x.q)
			dtype.RoundBF16Slice(x.k)
			dtype.RoundBF16Slice(x.v)
		}
		saved := 0
		for r := range rows {
			for h := range heads {
				offset := (r*heads + h) * width
				var common [rows]float64
				for i, x := range pair {
					var scores [rows]float64
					peak := math.Inf(-1)
					for j := range rows {
						if i == 1 && r >= text && j >= text {
							saved++
						} else {
							var dot float64
							for ch := range width {
								dot += float64(x.q[offset+ch]) * float64(x.k[j*width+ch])
							}
							common[j] = dot * float64(scale)
						}
						scores[j] = common[j] + float64(x.bias[j])
						peak = max(peak, scores[j])
					}
					var sum float64
					for j, s := range scores {
						scores[j] = math.Exp(s - peak)
						sum += scores[j]
					}
					for ch := range width {
						var weighted float64
						for j, s := range scores {
							weighted += s * float64(x.v[j*width+ch])
						}
						if float32(weighted/sum) != x.want[offset+ch] {
							t.Fatalf("branch %d row %d head %d channel %d changed", i, r, h, ch)
						}
					}
				}
			}
		}
		if saved != heads*image*image || slices.Equal(pair[0].want[text*heads*width:], pair[1].want[text*heads*width:]) {
			t.Fatal("expected shared scores and distinct image outputs")
		}
	})
}
