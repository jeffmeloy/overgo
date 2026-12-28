package main

import (
	"cmp"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"testing"

	"overgo/internal/checked"
	"overgo/internal/model"
	"overgo/internal/roundoff"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/tensorstats"
	"overgo/internal/testcheck"
)

const (
	denseArm = iota
	selectedArm
	recentArm
	displacedArm
	indexerArms
)

var indexerNames = [...]string{"dense", "selected", "recent", "displaced"}

type indexerReplay struct {
	arm, budget, tokens int
	logits              *tensor.Tensor
	rows                []indexerRow
}

type indexerRow struct {
	layer, block        int
	scale               float32
	query, key, indices *tensor.Tensor
}

// build copies the graph downstream of each changed selection. The original
// query, key, value and output head operations are common to all four arms.
// Even dense uses the same sparse attention kernel, with every key selected.
func (r *indexerReplay) build(b *tensor.Builder, logits *tensor.Tensor, layers []model.LayerPlan, feeds map[*tensor.Tensor]reference.Value) ([]*tensor.Tensor, error) {
	nodes, err := tensor.Topological(logits)
	if err != nil {
		return nil, err
	}
	changed := map[*tensor.Tensor]*tensor.Tensor{}
	var outputs []*tensor.Tensor
	for _, original := range nodes {
		node := original
		for i, input := range original.Inputs {
			if x := changed[input]; x != nil {
				if node == original {
					clone := *original
					clone.Inputs = slices.Clone(original.Inputs)
					node = &clone
				}
				node.Inputs[i] = x
			}
		}
		if node.Op == tensor.OpSparseAttention {
			if len(r.rows) >= len(layers) {
				return nil, errors.New("unexpected sparse attention")
			}
			plan := layers[len(r.rows)]
			attrs := node.Attrs.(tensor.SparseAttentionAttributes)
			if !plan.DenseAttentionReplay() || !attrs.Causal || attrs.QueryStart != 0 || len(node.Inputs) != 4 {
				return nil, fmt.Errorf("layer %d cannot replay dense causal attention", plan.Layer)
			}
			q, k, v, ids := node.Inputs[0], node.Inputs[1], node.Inputs[2], node.Inputs[3]
			block := int(plan.AttentionGraph.BlockSize)
			if q.Shape.Dims[2] != uint64(r.tokens) || k.Shape.Dims[2] != uint64(r.tokens) {
				return nil, errors.New("indexer replay lost prompt rows")
			}
			indices, err := r.selection(b, ids, block, feeds)
			if err != nil {
				return nil, err
			}
			if indices != ids {
				node = b.SparseAttentionWithOffset(q, k, v, indices, attrs.Scale, true, 0)
			}
			last := func(x *tensor.Tensor) *tensor.Tensor {
				dims := x.Shape.Slice()
				row := dims[:len(dims)-1]
				width := uint64(1)
				for _, d := range row {
					width *= d
				}
				return b.FlatSlice(x, uint64(r.tokens-1)*width, row...)
			}
			row := indexerRow{layer: int(plan.Layer), block: block, scale: attrs.Scale, indices: last(indices)}
			outputs = append(outputs, row.indices)
			if r.arm == denseArm {
				row.query, row.key = last(q), k
				outputs = append(outputs, row.query, k)
			}
			r.rows = append(r.rows, row)
		}
		if node != original {
			changed[original] = node
		}
	}
	if len(layers) == 0 || len(r.rows) != len(layers) {
		return nil, fmt.Errorf("replayed %d of %d block-sparse layers", len(r.rows), len(layers))
	}
	r.logits = logits
	if x := changed[logits]; x != nil {
		r.logits = x
	}
	return append([]*tensor.Tensor{r.logits}, outputs...), b.Err()
}

// The pinned prompts fit one score chunk. Scores hold every block for every
// query before causal selection. Moving a score row therefore changes only
// the query. BlockTopK still applies the destination's visibility and tail.
func (r *indexerReplay) selection(b *tensor.Builder, ids *tensor.Tensor, block int, feeds map[*tensor.Tensor]reference.Value) (*tensor.Tensor, error) {
	a, ok := ids.Attrs.(tensor.TopKAttributes)
	if !ok || ids.Op != tensor.OpTopK || block <= 0 || int(a.BlockSize) != block || a.QueryStart != 0 ||
		r.budget <= 0 || int(a.K)*block != r.budget || r.tokens < r.budget+block || ids.Shape.Dims[1] != uint64(r.tokens) {
		return nil, errors.New("expected a whole-prompt block selector with at least one omitted block")
	}
	scores, budget := ids.Inputs[0], r.budget
	blocks := uint64(r.tokens / block)
	switch r.arm {
	case selectedArm:
		return ids, nil
	case denseArm:
		budget = r.tokens / block * block
	case recentArm, displacedArm:
		// Preserve score order until the first query that drops a block.
		start := r.budget + block - 1
		count := uint64(r.tokens - start)
		prefix := b.FlatSlice(scores, 0, blocks, uint64(start))
		var suffix *tensor.Tensor
		if r.arm == recentArm {
			ranks := b.Input(fmt.Sprintf("recency.%d", ids.ID), dtype.F32, tensor.MustShape(blocks, 1))
			data := make([]float32, blocks)
			for i := range data {
				data[i] = float32(i)
			}
			feeds[ranks] = reference.Value{Shape: ranks.Shape, Data: data}
			suffix = b.GetRows(ranks, make([]uint32, count))
		} else {
			suffix = b.FlatSlice(scores, uint64(start-r.budget)*blocks, blocks, count)
		}
		scores = b.Concat(prefix, suffix, 1)
	default:
		return nil, errors.New("unknown indexer arm")
	}
	return b.BlockTopK(scores, uint32(budget), uint32(block), 0, uint32(r.tokens)), b.Err()
}

// Average the final dense query's probability of each key over query heads,
// mapping each contiguous group to its KV head. Normalize each head separately.
func (row indexerRow) probabilities(values map[*tensor.Tensor]reference.Value, tokens int) ([]float64, error) {
	q, k := values[row.query], values[row.key]
	width, heads, kv := int(q.Shape.Dims[0]), int(q.Shape.Dims[1]), int(k.Shape.Dims[1])
	if width <= 0 || heads <= 0 || kv <= 0 || heads%kv != 0 || !checked.PositiveFinite64(float64(row.scale)) ||
		len(q.Data) != width*heads || len(k.Data) != width*kv*tokens {
		return nil, errors.New("invalid attention capture")
	}
	prob, scores := make([]float64, tokens), make([]float64, tokens)
	for h := range heads {
		for token := range tokens {
			key := (token*kv + h/(heads/kv)) * width
			var dot float64
			for d, x := range q.Data[h*width : (h+1)*width] {
				dot += float64(x) * float64(k.Data[key+d])
			}
			scores[token] = dot * float64(row.scale)
		}
		peak := slices.Max(scores)
		var sum float64
		for i, x := range scores {
			scores[i] = math.Exp(x - peak)
			sum += scores[i]
		}
		if !checked.PositiveFinite64(sum) {
			return nil, errors.New("nonfinite dense attention")
		}
		for i, x := range scores {
			prob[i] += x / sum / float64(heads)
		}
	}
	return prob, nil
}

// Read the actual indices used by each layer. Include the compulsory
// unfinished block in every arm, outside the budget of complete blocks.
func (row indexerRow) mass(prob []float64, ids []float32, budget, arm int) (float64, error) {
	n, block := len(prob), row.block
	if block <= 0 || budget <= 0 || budget%block != 0 || n < budget+block {
		return 0, errors.New("no active block selection")
	}
	complete := n - n%block
	if arm == denseArm {
		budget = complete
	}
	seen := make([]bool, n)
	count := 0
	for _, x := range ids {
		if x == -1 {
			continue
		}
		i := int(x)
		if i < 0 || i >= n || float32(i) != x || seen[i] {
			return 0, fmt.Errorf("bad key %g at layer %d", x, row.layer)
		}
		seen[i] = true
		count++
	}
	if count != budget+n%block {
		return 0, fmt.Errorf("layer %d selected %d keys, want %d", row.layer, count, budget+n%block)
	}
	var mass float64
	for i, held := range seen {
		if held != seen[i-i%block] || i >= complete && !held || arm == recentArm && held != (i >= complete-budget) {
			return 0, fmt.Errorf("wrong block or tail at key %d", i)
		}
		if held {
			mass += prob[i]
		}
	}
	return mass, nil
}

type indexerScore struct {
	kl, mass float64
	agreed   int
}

type indexerComparison struct {
	wins, losses, ties int
	nets               map[int]int64
}

func (c *indexerComparison) add(article, difference int) {
	if c.nets == nil {
		c.nets = make(map[int]int64)
	}
	c.nets[article] += int64(difference)
	switch difference {
	case 1:
		c.wins++
	case -1:
		c.losses++
	default:
		c.ties++
	}
}

type indexerPanel struct {
	pairs         int
	totals        [indexerArms]indexerScore
	kl, agreement [indexerArms]indexerComparison
}

func (p *indexerPanel) observe(article int, scores [indexerArms]indexerScore) {
	p.pairs++
	chosen := scores[selectedArm]
	for arm, s := range scores {
		p.totals[arm].kl += s.kl
		p.totals[arm].mass += s.mass
		p.totals[arm].agreed += s.agreed
		if arm >= recentArm {
			p.kl[arm].add(article, cmp.Compare(s.kl, chosen.kl))
			p.agreement[arm].add(article, chosen.agreed-s.agreed)
		}
	}
}

func (p *indexerPanel) report(logf func(string, ...any)) {
	compare := func(arm int, metric string, c indexerComparison) {
		tail := tensorstats.GroupedSignTail(slices.Collect(maps.Values(c.nets)))
		logf("selected vs %s %s wins/losses/ties=%d/%d/%d families=%d wins-losses=%v exact grouped one-sided p=%g",
			indexerNames[arm], metric, c.wins, c.losses, c.ties, len(c.nets), c.nets, tail)
	}
	for arm, s := range p.totals {
		logf("%s mean dense mass=%g mean KL(dense||arm) nats=%g top-1 agreement=%d/%d", indexerNames[arm], s.mass/float64(p.pairs), s.kl/float64(p.pairs), s.agreed, p.pairs)
		if arm >= recentArm {
			compare(arm, "lower KL", p.kl[arm])
			compare(arm, "top-1 agreement", p.agreement[arm])
		}
	}
}

// The earlier query sees only blocks 0 and 1 in its own position. It
// prefers block 2 when offered the final position's four complete blocks.
func TestIndexerReplayKeepsCurrentCandidatesAndTail(t *testing.T) {
	t.Parallel()
	const tokens, budget, block = 9, 4, 2
	b := tensor.NewBuilder()
	feeds := make(map[*tensor.Tensor]reference.Value)
	input := func(name string, data []float32, dims ...uint64) *tensor.Tensor {
		node := b.Input(name, dtype.F32, tensor.MustShape(dims...))
		feeds[node] = reference.Value{Shape: node.Shape, Data: data}
		return node
	}
	scores := make([]float32, 4*tokens)
	copy(scores[4*4:], []float32{3, 1, 5, 2})
	copy(scores[4*8:], []float32{4, 3, 2, 1})
	ids := b.BlockTopK(input("scores", scores, 4, tokens), budget, block, 0, tokens)
	q := input("queries", make([]float32, tokens), 1, 1, tokens)
	k := input("keys", make([]float32, tokens), 1, 1, tokens)
	v := input("values", []float32{0, 1, 2, 3, 4, 5, 6, 7, 8}, 1, 1, tokens)
	attention := b.SparseAttentionWithOffset(q, k, v, ids, 1, true, 0)
	out := b.Scale(attention, 2)
	dense := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Causal: true, Scale: 1})
	layers := []model.LayerPlan{{HasKV: true, AttentionGraph: model.AttentionGraphPlan{Causal: true, BlockSize: block}}}
	if layers[0].ExactAttentionReplay() {
		t.Fatal("unmasked replay described as exact sparse attention")
	}
	var probabilities []float64
	for arm, want := range [][]float32{{0, 1, 2, 3, 4, 5, 6, 7, 8}, {0, 1, 2, 3, 8}, {6, 7, 4, 5, 8}, {4, 5, 0, 1, 8}} {
		r := indexerReplay{arm: arm, budget: budget, tokens: tokens}
		outputs := testcheck.Must(r.build(b, out, layers, feeds))(t)
		values := testcheck.Must(reference.Execute(append(outputs, dense), feeds))(t)
		row := r.rows[0]
		got := values[row.indices].Data
		if !slices.Equal(got, want) {
			t.Fatalf("%s selects %v, want %v", indexerNames[arm], got, want)
		}
		if arm == denseArm {
			probabilities = testcheck.Must(row.probabilities(values, tokens))(t)
			for i, x := range values[dense].Data {
				if values[r.logits].Data[i] != 2*x {
					t.Fatalf("replay differs from dense at %d", i)
				}
			}
		}
		mass := testcheck.Must(row.mass(probabilities, got, budget, arm))(t)
		if math.Abs(mass-float64(len(want))/tokens) > tokens*roundoff.F64Epsilon {
			t.Fatal(mass)
		}
		var sum float32
		for _, x := range want {
			sum += x
		}
		if values[r.logits].Data[tokens-1] != 2*sum/float32(len(want)) {
			t.Fatal("selected keys did not reach head")
		}
	}
	for _, bad := range [][]float32{{0, 1, 2, 2, 8}, {0, 1, 2, 4, 8}, {0, 1, 2, 3}, {0, 1, 2, 3, 9}, {0, 1, 2, 3, 7}} {
		if _, err := (indexerRow{block: block}).mass(probabilities, bad, budget, selectedArm); err == nil {
			t.Fatal("accepted invalid mask", bad)
		}
	}
	for _, bad := range []indexerReplay{{tokens: budget, budget: budget}, {tokens: tokens, budget: 2}, {tokens: tokens - 1, budget: budget}} {
		if _, err := bad.build(b, out, layers, feeds); err == nil {
			t.Fatal("accepted short or mismatched replay")
		}
	}
	// A later layer must use the changed values of the earlier layer at
	// every position. Replaying only the final query gives a different row.
	stack := b.SparseAttentionWithOffset(q, k, attention, ids, 1, true, 0)
	full := b.AttentionWithOptions(q, k, dense, tensor.AttentionOptions{Causal: true, Scale: 1})
	r := indexerReplay{arm: denseArm, budget: budget, tokens: tokens}
	outputs := testcheck.Must(r.build(b, stack, append(layers, layers[0]), feeds))(t)
	values := testcheck.Must(reference.Execute(append(outputs, full), feeds))(t)
	if !slices.Equal(values[r.logits].Data, values[full].Data) {
		t.Fatal("earlier layers did not replay the whole prefix")
	}
	layers[0].AttentionGraph.Window = block
	if _, err := (&indexerReplay{tokens: tokens, budget: budget}).build(b, out, layers, feeds); err == nil {
		t.Fatal("discarded a score policy")
	}
}

func TestIndexerMassNormalizesEachGroupedQuery(t *testing.T) {
	t.Parallel()
	q, k := new(tensor.Tensor), new(tensor.Tensor)
	values := map[*tensor.Tensor]reference.Value{
		q: {Shape: tensor.MustShape(1, 4), Data: []float32{0, 2, 1, 1}},
		k: {Shape: tensor.MustShape(1, 2, 2), Data: []float32{0, 0, 2, -2}},
	}
	row := indexerRow{query: q, key: k, scale: 0.5}
	p := testcheck.Must(row.probabilities(values, 2))(t)
	want := (0.5 + 1/(1+math.Exp(2)) + 2/(1+math.Exp(-1))) / 4
	if math.Abs(p[0]-want) > roundoff.F64Epsilon || math.Abs(p[1]-(1-want)) > roundoff.F64Epsilon {
		t.Fatalf("got %v want %g for first key", p, want)
	}
	values[q].Data[0] = float32(math.NaN())
	if _, err := row.probabilities(values, 2); err == nil {
		t.Fatal("accepted nonfinite query")
	}
}

func TestIndexerSignFlipsWholeArticles(t *testing.T) {
	t.Parallel()
	var panel indexerPanel
	for _, article := range []int{1, 1, 2, 2} {
		var scores [indexerArms]indexerScore
		scores[selectedArm] = indexerScore{kl: 1, agreed: 1}
		scores[recentArm] = indexerScore{kl: 2, agreed: 1}
		scores[displacedArm] = indexerScore{kl: 0}
		panel.observe(article, scores)
	}
	positive := map[int]int64{1: 2, 2: 2}
	if !maps.Equal(panel.kl[recentArm].nets, positive) || !maps.Equal(panel.kl[displacedArm].nets, map[int]int64{1: -2, 2: -2}) ||
		!maps.Equal(panel.agreement[displacedArm].nets, positive) || panel.agreement[recentArm].ties != 4 {
		t.Fatal(panel)
	}
	panel.kl[recentArm].add(1, -1)
	panel.kl[recentArm].add(1, -1)
	if !maps.Equal(panel.kl[recentArm].nets, map[int]int64{1: 0, 2: 2}) {
		t.Fatal("offsetting outcomes were counted as independent")
	}
}
