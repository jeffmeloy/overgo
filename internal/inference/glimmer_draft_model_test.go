//go:build modeltest

package inference

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modeldevice"
	"overgo/internal/parity"
	"overgo/internal/processmeasure"
	"overgo/internal/quant"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// DFlash2 geometry from ggml-org 4d7120d7. The target supplies its own
// embeddings, head and inputs to the five blocks named in the draft file.
// Compare the proposal path with b13584's independent greedy selector.
type blockDraft struct {
	store          *modeldevice.DeviceWeights
	previous, next []float32
	mask           uint32
}

const (
	blockRows     = 16
	blockWidth    = 6656
	blockHeads    = 32
	blockKV       = 8
	blockChannels = 128
	blockGroup    = 16
	blockRank     = 256
	blockTop      = 16
)

func loadBlockDraft(t *testing.T, h heldRunner, file *gguf.File) *blockDraft {
	d := &blockDraft{store: testcheck.Must(modeldevice.NewDeviceWeights(h.worker))(t)}
	mask, ok := file.MetadataValue("tokenizer.ggml.mask_token_id")
	if !ok {
		t.Fatal("missing mask token")
	}
	d.mask = mask.Data.(uint32)
	loader := modeldevice.NewLoader(file)
	for _, w := range file.Tensors {
		switch w.Name {
		case "selector_predecessor.weight", "selector_successor.weight":
			if w.Shape[0] != blockRank || int(w.Shape[1]) != h.VocabularyLen() {
				t.Fatal("selector vocabulary differs")
			}
			raw := make([]byte, w.Size)
			testcheck.NoError(t, file.ReadTensorData(w, raw))
			table := testcheck.Must(quant.Dequantize(w.Type, raw, w.Shape[0]*w.Shape[1]))(t)
			if w.Name == "selector_predecessor.weight" {
				d.previous = table
			} else {
				d.next = table
			}
		default:
			loader.Raw(d.store, []gguf.TensorInfo{w})
		}
	}
	testcheck.NoError(t, loader.Load(t.Context()))
	return d
}

// The next position reads the code of the chosen predecessor only.
// Each unary score is adjusted by a gated bilinear transition.
func (d *blockDraft) selectIDs(anchor tokenizer.TokenID, pairs, gate []float32) []tokenizer.TokenID {
	out := make([]tokenizer.TokenID, len(gate)/blockRank)
	for i := range out {
		prev := d.previous[int(anchor)*blockRank:][:blockRank]
		var factor [blockRank]float32
		for j, v := range prev {
			factor[j] = gate[i*blockRank+j] * v
		}
		best := float32(math.Inf(-1))
		for j := range blockTop {
			k := 2 * (i*blockTop + j)
			id := int(pairs[k])
			var change float32
			for a, v := range d.next[id*blockRank:][:blockRank] {
				change += factor[a] * v
			}
			if s := pairs[k+1] + change; s > best {
				best = s
				out[i] = tokenizer.TokenID(id)
			}
		}
		anchor = out[i]
	}
	return out
}

// Both dynamic filters come from the same normalized input. The left
// padding belongs to this block, including when it follows a rejection.
func blockFilter(b *tensor.Builder, x, delta, base *tensor.Tensor, side uint64) *tensor.Tensor {
	const groups = blockWidth / blockGroup
	filter := func(tap uint64) *tensor.Tensor {
		offset := side*2 + tap
		change := b.GroupSlice(delta, offset*groups, groups, 1, groups)
		change = b.Reshape(change, 1, groups, blockRows)
		original := b.FlatSlice(base, offset*blockWidth, blockGroup, groups, 1)
		return b.Reshape(b.Add(original, change), blockWidth, blockRows)
	}
	padding := b.EmbeddedInput("left", tensor.MustShape(blockWidth, 1), make([]float32, blockWidth))
	lag := b.Concat(padding, b.FlatSlice(x, 0, blockWidth, blockRows-1), 1)
	return b.Add(b.Multiply(x, filter(0)), b.Multiply(lag, filter(1)))
}

type blockHistory struct {
	owner  *executor.RetainedOutputs
	values []executor.DeviceValue
	rows   int
}

func (s *blockHistory) release(t *testing.T) {
	if s.owner != nil {
		testcheck.NoError(t, s.owner.Release())
		s.owner = nil
	}
}

// Only the committed target rows advance history. The mask block is
// visible to itself, and none of its keys are retained across guesses.
func (d *blockDraft) propose(t *testing.T, h heldRunner, s *blockHistory, rows []float32, anchor tokenizer.TokenID, want int) []tokenizer.TokenID {
	b := h.newGraphBuilder()
	var bindings tensor.InputBindings[driver.DevicePtr]
	weight := func(name string) *tensor.Tensor {
		v, ok := d.store.Lookup(name)
		if !ok {
			t.Fatal("missing draft weight", name)
		}
		info := v.Info
		for info.Dimensions > 1 && info.Shape[info.Dimensions-1] == 1 {
			info.Dimensions--
		}
		node, ptr, err := catalogInput(b, info, d.store.Input)
		testcheck.NoError(t, err)
		bindings.Add(node, ptr)
		return node
	}
	main := func(info gguf.TensorInfo) *tensor.Tensor {
		node, ptr, err := h.deviceInput(b, info)
		testcheck.NoError(t, err)
		bindings.Add(node, ptr)
		return node
	}
	const features = 5 * blockWidth
	n := len(rows) / features
	end := s.rows + n
	if n == 0 || n*features != len(rows) || end+blockRows > 2048 {
		t.Fatal("invalid short draft history", end)
	}
	in := b.Input("committed", dtype.F32, tensor.MustShape(features, uint64(n)))
	norm := func(x, w *tensor.Tensor) *tensor.Tensor { return b.WeightedRMSNorm(x, w, 1e-5) }
	context := norm(b.MulMat(weight("fc.weight"), in), weight("enc.output_norm.weight"))
	var cache []*tensor.Tensor
	remember := func(x *tensor.Tensor) *tensor.Tensor {
		if s.rows > 0 {
			v := s.values[len(cache)]
			prev := b.Input(fmt.Sprintf("past.%d", len(cache)), dtype.F32, v.Shape)
			bindings.Add(prev, v.Pointer)
			x = b.Concat(prev, x, 2)
		}
		cache = append(cache, x)
		return x
	}
	tokens := slices.Repeat([]uint32{d.mask}, blockRows)
	tokens[0] = uint32(anchor)
	x := b.GetRows(main(h.weights.TokenEmbedding), tokens)
	for layer := range 5 {
		w := func(name string) *tensor.Tensor { return weight(fmt.Sprintf("blk.%d.%s", layer, name)) }
		matrix := func(name string, x *tensor.Tensor) *tensor.Tensor { return b.MulMat(w(name+".weight"), x) }
		sublayer := func(name string, f func(*tensor.Tensor) *tensor.Tensor) {
			input := norm(x, w(name+"_norm.weight"))
			base := w(name + "_conv_base")
			delta := matrix(name+"_conv_proj", input)
			transformed := f(blockFilter(b, input, delta, base, 0))
			x = b.Add(x, blockFilter(b, transformed, delta, base, 1))
		}
		sublayer("attn", func(z *tensor.Tensor) *tensor.Tensor {
			keys := w("attn_k.weight")
			values := w("attn_v.weight")
			keyNorm := w("attn_k_norm.weight")
			rotate := func(y *tensor.Tensor, position, count int) *tensor.Tensor {
				positions := make([]uint32, count)
				for j := range positions {
					positions[j] = uint32(position + j)
				}
				return b.RoPEWithOptions(y, tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, Positions: positions, RotaryDimensions: blockChannels, FrequencyBase: 500000, FrequencyScale: 1})
			}
			kv := func(y *tensor.Tensor, position, count int) (*tensor.Tensor, *tensor.Tensor) {
				k := b.Reshape(b.MulMat(keys, y), blockChannels, blockKV, uint64(count))
				v := b.Reshape(b.MulMat(values, y), blockChannels, blockKV, uint64(count))
				return rotate(norm(k, keyNorm), position, count), v
			}
			k, v := kv(context, s.rows, n)
			k, v = remember(k), remember(v)
			k2, v2 := kv(z, end, blockRows)
			q := b.Reshape(matrix("attn_q", z), blockChannels, blockHeads, blockRows)
			q = rotate(norm(q, w("attn_q_norm.weight")), end, blockRows)
			attn := b.AttentionWithOptions(q, b.Concat(k, k2, 2), b.Concat(v, v2, 2), tensor.AttentionOptions{Scale: 1 / float32(math.Sqrt(blockChannels)), QueryStart: uint32(end)})
			return matrix("attn_output", b.Reshape(attn, blockChannels*blockHeads, blockRows))
		})
		sublayer("ffn", func(z *tensor.Tensor) *tensor.Tensor {
			return matrix("ffn_down", b.SwiGLU(matrix("ffn_gate", z), matrix("ffn_up", z)))
		})
		testcheck.NoError(t, b.Err())
	}
	x = norm(b.FlatSlice(x, blockWidth, blockWidth, uint64(want)), weight("output_norm.weight"))
	gate := b.MulMat(weight("selector_hidden.weight"), x)
	pairs := b.TopKPairs(b.MulMat(main(*h.weights.Output), x), blockTop)
	testcheck.NoError(t, b.Err())
	graph := testcheck.Must(executor.CompileIndexed(append(cache, pairs, gate)...))(t)
	testcheck.NoError(t, graph.Inputs.Bind(bindings))
	testcheck.NoError(t, graph.Graph.ReadBack(pairs, gate))
	feeds := map[*tensor.Tensor]reference.Value{in: {Shape: in.Shape, Data: rows}}
	result := testcheck.Must(h.cuda.ExecuteRetainedCompiledOnce(t.Context(), graph.Graph, feeds, graph.Inputs, nil, nil))(t)
	s.release(t)
	s.owner, s.rows = result, end
	s.values = s.values[:0]
	for _, node := range cache {
		v, ok := result.Value(node)
		if !ok {
			t.Fatal("lost target state")
		}
		s.values = append(s.values, v)
	}
	return d.selectIDs(anchor, testcheck.Must(result.CopyToHost(t.Context(), pairs))(t).Data, testcheck.Must(result.CopyToHost(t.Context(), gate))(t).Data)
}

type blockReading struct {
	Name                 string
	Width, Limit         int
	Sampled              bool
	Prompt, Output       []tokenizer.TokenID
	Offers               []loopOffer
	First, Decode, Draft time.Duration
}

// A 16-row Q6_K product reads its weights once. The old width sweep
// took 82–98 ms per target pass at 16 rows and 92–114 at 9–15.
// Spend the full tile only after two uninterrupted accepted windows.
// A rejection returns to the width chosen on the development prompts.
func blockOfferWidth(width, remaining int, offers []loopOffer, adaptive bool) int {
	if adaptive && len(offers) >= 2 {
		full := true
		for _, w := range offers[len(offers)-2:] {
			full = full && len(w.Picks) == len(w.Drafts)+1
		}
		if full {
			width = blockRows - 1
			if remaining < width {
				width = 7
			}
		}
	}
	return min(width, remaining)
}

func (d *blockDraft) measure(t *testing.T, h heldRunner, name string, prompt []tokenizer.TokenID, limit, width int, sampled, adaptive bool) blockReading {
	row := blockReading{Name: name, Width: width, Limit: limit, Sampled: sampled, Prompt: prompt}
	ctx := t.Context()
	var opts modelapi.GenerateOptions
	var layers [][]float32
	var plan deviceOutputPlan
	plan.mode = deviceOutputGreedy
	if sampled {
		opts.Sampler = testcheck.Must(sampling.New(sampling.Config{Temperature: 1, TopP: 0.95, TopK: 64, Seed: 42}))(t)
		plan.mode, plan.topK = deviceOutputTopK, 64
	}
	var history blockHistory
	defer history.release(t)
	var past *deviceKVCache
	defer func() { testcheck.NoError(t, past.Release()) }()
	if width > 0 {
		plan.tapLayers = testcheck.Must(newLayerInputCapture([]int32{2, 14, 26, 38, 50}, h.program.Model.LayerCount()))(t)
		plan.tapRows = &layers
	}
	run := func(ids []tokenizer.TokenID) {
		next := testcheck.Must(h.forwardDeviceCachedBranchedBatchLocked(ctx, []deviceBatchAppend{{Tokens: ids, Reserve: uint32(len(prompt) + limit), Past: past}}, plan))(t)[0]
		testcheck.NoError(t, past.Release())
		past = next
	}
	ids := slices.Clone(prompt)
	choose := func(ch []LogitCandidate) tokenizer.TokenID {
		return testcheck.Must(h.sampleGenerationRow(nil, ch, ids, opts))(t).ID
	}
	start := time.Now()
	run(prompt)
	testcheck.NoError(t, h.cuda.ReleasePromptMemory(ctx))
	first := past.Selected
	if sampled {
		first = choose(past.Candidates)
	}
	ids = append(ids, first)
	row.First = time.Since(start)
	start = time.Now()
	if width > 0 {
		plan.mode = deviceOutputGreedySpan
		if sampled {
			plan.mode = deviceOutputTopKSpan
		}
	}
	var rows []float32
	var source strataDraftSource = func(ids []tokenizer.TokenID, want int) []tokenizer.TokenID {
		n := int(past.Tokens) - history.rows
		if len(layers) != 5 || n <= 0 {
			t.Fatal("missing target inputs")
		}
		rows = slices.Grow(rows[:0], n*blockWidth*len(layers))
		for i := range n {
			for _, l := range layers {
				rows = append(rows, l[i*blockWidth:][:blockWidth]...)
			}
		}
		// All mask tokens still attend to one another. Only project
		// the vocabulary and selector for positions that can be used.
		projected := blockRows - 1
		if adaptive {
			projected = want
		}
		return d.propose(t, h, &history, rows, ids[len(ids)-1], projected)[:want]
	}
	for len(ids) < len(prompt)+limit && !h.vocab.IsEOG(ids[len(ids)-1]) {
		pending := ids[len(ids)-1:]
		if width == 0 {
			run(pending)
			next := past.Selected
			if sampled {
				next = choose(past.Candidates)
			}
			ids = append(ids, next)
			continue
		}
		var window loopOffer
		if want := blockOfferWidth(width, len(prompt)+limit-len(ids)-1, row.Offers, adaptive); want > 0 {
			before := time.Now()
			window.Drafts = source(ids, want)
			row.Draft += time.Since(before)
		}
		run(slices.Concat(pending, window.Drafts))
		for i := 0; ; i++ {
			var next tokenizer.TokenID
			if sampled {
				next = choose(past.SpanCandidates[i])
			} else {
				next = past.SpanSelected[i]
			}
			window.Picks = append(window.Picks, next)
			ids = append(ids, next)
			if h.vocab.IsEOG(next) || i == len(window.Drafts) || next != window.Drafts[i] {
				break
			}
		}
		if keep := uint32(len(ids) - 1); keep < past.Tokens {
			testcheck.NoError(t, trimDeviceCacheSuffix(past, keep, h.program.Decode.Session, h.cacheType))
		}
		row.Offers = append(row.Offers, window)
	}
	row.Decode = time.Since(start)
	row.Output = ids[len(prompt):]
	return row
}
func checkDraftArithmetic(t *testing.T) {
	const groups = blockWidth / blockGroup
	build := tensor.NewBuilder()
	x := make([]float32, blockWidth*blockRows)
	delta := make([]float32, 4*groups*blockRows)
	base := make([]float32, 4*blockWidth)
	fill := func(v []float32) {
		for i := range v {
			v[i] = float32(i%23 - 11)
		}
	}
	fill(x)
	fill(base)
	fill(delta)
	z := build.EmbeddedInput("z", tensor.MustShape(blockWidth, blockRows), x)
	change := build.EmbeddedInput("change", tensor.MustShape(4*groups, blockRows), delta)
	initial := build.EmbeddedInput("base", tensor.MustShape(blockWidth, 2, 2), base)
	for side := range 2 {
		node := blockFilter(build, z, change, initial, uint64(side))
		testcheck.NoError(t, build.Err())
		out := testcheck.Must(reference.Execute([]*tensor.Tensor{node}, nil))(t)[node].Data
		for i, y := range out {
			pos, ch := i/blockWidth, i%blockWidth
			var want float32
			for lag := 0; lag <= min(1, pos); lag++ {
				idx := 2*side + lag
				want += x[i-lag*blockWidth] * (base[idx*blockWidth+ch] + delta[(4*pos+idx)*groups+ch/blockGroup])
			}
			if y != want {
				t.Fatalf("side=%d row=%d channel=%d got=%g want=%g", side, pos, ch, y, want)
			}
		}
	}
	// A high unary pick loses at alternate positions only when the
	// preceding token was the first candidate and the gate is open.
	d := blockDraft{previous: make([]float32, blockRank*blockTop), next: make([]float32, blockRank*blockTop)}
	d.previous[1] = 1
	d.next[blockRank+1] = 2
	pairs := make([]float32, (blockRows-1)*2*blockTop)
	gate := make([]float32, (blockRows-1)*blockRank)
	for i := range blockRows - 1 {
		gate[i*blockRank+1] = 1
		for j := range blockTop {
			a := 2 * (i*blockTop + j)
			pairs[a] = float32(j)
			pairs[a+1] = float32(-j)
		}
	}
	for i, id := range d.selectIDs(0, pairs, gate) {
		if int(id) != (i+1)%2 {
			t.Fatal("wrong conditional choice", i, id)
		}
	}
}

var recordBlocks = flag.String("record-blocks", "", "capture a new draft comparison to a new file")

type draftPrompt struct {
	glimmerTrace
	ids []tokenizer.TokenID
}

func blockComparison(t *testing.T, roots dataroot.Roots, pin model.Recipe, dev []draftPrompt, read func(string, string) []byte) {
	// Keep checking the fixed-width capture that selected the control.
	if *recordBlocks == "" {
		compareBlocks(t, roots, pin, dev, read, false)
	}
	compareBlocks(t, roots, pin, dev, read, true)
}

func compareBlocks(t *testing.T, roots dataroot.Roots, pin model.Recipe, dev []draftPrompt, read func(string, string) []byte, candidate bool) {
	dir := roots.References("muse-glimmer", "b13584-cuda")
	var draft *blockDraft
	var h heldRunner
	var enc *json.Encoder
	var dec *json.Decoder
	name, digest, summary := "blocks.jsonl", "9ecd5469d0e500db2e21cedbd210560f29db637844be9662499c64765330c442", "bf5a8264b03e86ee65b4a085486008d9935163ed5358e244d57b2b6384f21a94"
	if candidate {
		name, digest, summary = "blocks-adaptive.jsonl", "8261eb31c659d0fc649f67ac7bbe25dfafb7e1a2c33ff78cfc16624b06b37cc6", "e1724b31ae1ef09386621bf21b47320b29554fa90c9dfd95377cc910511ba53a"
	}
	if *recordBlocks != "" {
		start := time.Now()
		r := testcheck.Must(openNativeFixtureRunner(t, pin.Paths()[0], OpenOptions{}))(t)
		defer func() { testcheck.NoError(t, r.Close()) }()
		h = heldForTest(r)
		src := testcheck.Must(gguf.Open(pin.Paths()[2]))(t)
		defer func() { testcheck.NoError(t, src.Close()) }()
		draft = loadBlockDraft(t, h, src)
		defer func() { testcheck.NoError(t, draft.store.Close()) }()
		t.Logf("load %v GPU %s", time.Since(start), testcheck.Must(r.DeviceUUID(t.Context()))(t))
		f := testcheck.Must(os.OpenFile(*recordBlocks, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600))(t)
		defer func() { testcheck.NoError(t, f.Close()) }()
		enc = json.NewEncoder(f)
	} else {
		dec = json.NewDecoder(bytes.NewReader(read(filepath.Join(dir, name), digest)))
		dec.DisallowUnknownFields()
	}
	type task struct {
		Name   string
		Prompt []tokenizer.TokenID
		Limit  int
	}
	var development []task
	for _, p := range dev {
		first, ids := p.Rounds[0], p.ids
		if first.Position != len(ids)-1 || first.Anchor != ids[first.Position] {
			t.Fatal("wrong anchor")
		}
		var got []tokenizer.TokenID
		if enc != nil {
			v := parity.Tensor{Sha256: p.Inputs, Shape: []int{len(ids) + len(p.Greedy) - 1, 5, blockWidth}}
			inputs := testcheck.Must(v.Load(dir, p.Inputs+".f32"))(t)
			var state blockHistory
			got = draft.propose(t, h, &state, inputs[:first.Position*5*blockWidth], first.Anchor, blockRows-1)
			state.release(t)
			testcheck.NoError(t, enc.Encode(got))
		} else {
			testcheck.NoError(t, dec.Decode(&got))
		}
		k := 0
		for k < len(got) && k < len(first.Proposed) && got[k] == first.Proposed[k] {
			k++
		}
		t.Logf("%s first draft agrees on %d/%d before divergence, proposed %v reference %v", p.Name, k, len(first.Proposed), got, first.Proposed)
		if k != blockRows-1 || len(got) != k || len(first.Proposed) != k {
			t.Fatal("draft input or projection differs")
		}
		development = append(development, task{p.Name, ids, 32})
	}
	run := func(q task, width int, sample, adaptive bool) blockReading {
		var a blockReading
		if enc != nil {
			a = draft.measure(t, h, q.Name, q.Prompt, q.Limit, width, sample, adaptive)
			testcheck.NoError(t, enc.Encode(a))
		} else {
			testcheck.NoError(t, dec.Decode(&a))
		}
		if a.Width != width || a.Sampled != sample || a.Name != q.Name || a.Limit != q.Limit || !slices.Equal(q.Prompt, a.Prompt) || a.First <= 0 || a.Decode <= 0 || len(a.Output) < 2 || len(a.Output) > q.Limit {
			t.Fatal("wrong comparison", q.Name)
		}
		end := func(id tokenizer.TokenID) bool { return id == 200001 || id == 200008 }
		if slices.ContainsFunc(a.Output[:len(a.Output)-1], end) || len(a.Output) < q.Limit && !end(a.Output[len(a.Output)-1]) {
			t.Fatal("unfinished output", q.Name)
		}
		if width > 0 {
			at := 1
			for i, w := range a.Offers {
				if len(w.Drafts) != blockOfferWidth(width, q.Limit-at-1, a.Offers[:i], adaptive) || len(w.Picks) < 1 || len(w.Picks) > len(w.Drafts)+1 || at+len(w.Picks) > len(a.Output) || !slices.Equal(w.Picks, a.Output[at:at+len(w.Picks)]) {
					t.Fatal("incomplete window")
				}
				for j, id := range w.Picks {
					stop := end(id) || j == len(w.Drafts) || w.Drafts[j] != id
					if stop != (j == len(w.Picks)-1) {
						t.Fatal("wrong accepted prefix")
					}
				}
				at += len(w.Picks)
			}
			if at != len(a.Output) || a.Draft <= 0 || a.Draft > a.Decode {
				t.Fatal("incomplete draft timing")
			}
		} else if a.Draft != 0 || len(a.Offers) > 0 {
			t.Fatal("speculative baseline")
		}
		return a
	}
	if len(development) != 2 {
		t.Fatal("missing development prompts")
	}
	var plain []blockReading
	for _, q := range development {
		plain = append(plain, run(q, 0, false, false))
	}
	var best int
	var fastest time.Duration
	for w := 1; w < blockRows; w++ {
		var elapsed, drafting time.Duration
		exact := true
		offered, kept := 0, 0
		for i, q := range development {
			a := run(q, w, false, candidate)
			elapsed += a.Decode
			drafting += a.Draft
			exact = exact && slices.Equal(a.Output, plain[i].Output)
			for _, offer := range a.Offers {
				offered += len(offer.Drafts)
				kept += len(offer.Picks) - 1
			}
		}
		t.Logf("width %d kept %d/%d draft %v decode %v exact %t", w, kept, offered, drafting, elapsed, exact)
		if exact && (best == 0 || elapsed < fastest) {
			best, fastest = w, elapsed
		}
	}
	if best == 0 {
		t.Fatal("no exact width")
	}
	var workload struct {
		Spec struct {
			Prompts []struct {
				Name  string
				IDs   []tokenizer.TokenID `json:"token_ids"`
				Limit int                 `json:"max_tokens"`
				Floor float64             `json:"min_tokens_per_second"`
			}
		} `json:"spec_bench"`
	}
	testcheck.NoError(t, json.Unmarshal(read("../parity/testdata/glimmer_forge.json", "0900c4ed0821764564bb216445ee9c0b510eaf59359599c8fc88b760b8b8b540"), &workload))
	if len(workload.Spec.Prompts) != 2 {
		t.Fatal("missing comparison prompts")
	}
	// The host benchmark uses only these fields. Bind them to the full
	// recorded windows in the same order, including every failed pair.
	type turn struct {
		Name         string
		Width, Limit int
		Sampled      bool
		Output       []tokenizer.TokenID
		Decode       time.Duration
	}
	var turns []turn
	for i, p := range workload.Spec.Prompts {
		for _, sample := range []bool{false, true} {
			q := task{p.Name, p.IDs, p.Limit}
			wins, met := 0, 0
			for round := range 5 {
				var pair [3]blockReading
				order := []int{0, 2}
				if candidate {
					order = []int{0, 1, 2}
				}
				if (i+round)%2 != 0 {
					slices.Reverse(order)
				}
				for _, a := range order {
					v := run(q, [3]int{0, 5, best}[a], sample, candidate && a == 2)
					pair[a] = v
					turns = append(turns, turn{v.Name, v.Width, v.Limit, v.Sampled, v.Output, v.Decode})
				}
				a, b := pair[0], pair[2]
				if candidate {
					t.Logf("control width=5 decode=%v exact=%t candidate gain=%.3fx", pair[1].Decode, slices.Equal(a.Output, pair[1].Output), float64(pair[1].Decode)/float64(b.Decode))
				}
				exact := slices.Equal(a.Output, b.Output)
				rate := float64(len(b.Output)-1) / b.Decode.Seconds()
				if exact && b.Decode < a.Decode {
					wins++
				}
				if exact && rate >= p.Floor {
					met++
				}
				t.Logf("%s sampled=%t width=%d round=%d first %v/%v decode %v/%v picks %d/%d exact=%t rate=%.2f floor=%.1f", q.Name, sample, best, round+1, a.First, b.First, a.Decode, b.Decode, len(a.Output), len(b.Output), exact, rate, p.Floor)
			}
			t.Logf("%s sampled=%t faster and exact %d/5 above floor and exact %d/5", p.Name, sample, wins, met)
		}
	}
	if enc != nil {
		t.Logf("compact digest %s", artifact.SHA256Hex(testcheck.Must(json.Marshal(turns))(t)))
		t.Logf("peak device %d host %d", testcheck.Must(h.DeviceMemoryStats())(t).PeakBytes, testcheck.Must(processmeasure.SelfPeakWorkingSet())(t))
	} else if artifact.SHA256Hex(testcheck.Must(json.Marshal(turns))(t)) != summary {
		t.Fatal("benchmark differs from the recorded pairs")
	} else if dec.Decode(new(blockReading)) != io.EOF {
		t.Fatal("extra readings")
	}
}
