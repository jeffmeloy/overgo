//go:build modeltest

package main

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/hostmath"
	"overgo/internal/inference"
	"overgo/internal/modelintake"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// LatentPort 45d1c5430ac11a8c2dda0fdaa8165a5fb6df6b97, _reference/
// architecture.py and bridge.py. The mixed release inherits the parent's
// terminal and persistent states. Only its K/V path uses overridden weights.
type bridgeTrial struct {
	t        *testing.T
	worker   *device.Worker
	exec     *executor.Executor
	w        modelintake.BridgeWeights
	matrices map[string]driver.DevicePtr
}
type bridgeGraph struct {
	*bridgeTrial
	*tensor.Builder
	feeds *graphruntime.Feeds
	tuned bool
}

func (b *bridgeTrial) graph(tuned bool) *bridgeGraph {
	return &bridgeGraph{b, tensor.NewBuilder(), graphruntime.NewFeeds(b.t.Context(), b.exec), tuned}
}

func (b *bridgeTrial) load() {
	t := b.t
	b.worker = testcheck.Must(device.New(device.DefaultOrdinal()))(t)
	t.Cleanup(func() { testcheck.NoError(t, b.worker.Close()) })
	b.exec = testcheck.Must(executor.NewWithWorker(b.worker))(t)
	t.Cleanup(func() { testcheck.NoError(t, b.exec.Close()) })
	mem := device.NewAllocationSet(b.worker)
	t.Cleanup(func() { testcheck.NoError(t, mem.Close()) })
	b.matrices = map[string]driver.DevicePtr{}
	for _, catalog := range []safetensors.F32Catalog{b.w.Parent, b.w.Compact, b.w.Terminal} {
		for name, shape := range catalog.Shapes {
			if len(shape) == 2 {
				b.matrices[name] = testcheck.Must(mem.Upload(t.Context(), driver.Bytes(catalog.Values[name])))(t)
			}
		}
	}
}

func (g *bridgeGraph) input(name string, data []float32, width int) *tensor.Tensor {
	return g.feeds.Input(g.Builder, name, reference.Value{Shape: tensor.MustShape(uint64(width), uint64(len(data)/width)), Data: data})
}

func (g *bridgeGraph) result(nodes ...*tensor.Tensor) [][]float32 {
	testcheck.NoError(g.t, g.Err())
	result := testcheck.Must(g.feeds.Execute(nodes...))(g.t)
	out := make([][]float32, len(nodes))
	for i, n := range nodes {
		out[i] = result[n].Data
	}
	return out
}

func (g *bridgeGraph) weight(name string) *tensor.Tensor {
	cat := g.w.Parent
	if g.tuned && g.w.Compact.Values["KV."+name] != nil {
		name = "KV." + name
		cat = g.w.Compact
	}
	if g.w.Terminal.Values[name] != nil {
		cat = g.w.Terminal
	}
	s := cat.Shapes[name]
	if len(s) == 1 {
		return g.feeds.Input(g.Builder, name, reference.Value{Shape: tensor.MustShape(uint64(s[0])), Data: cat.Values[name]})
	}
	if len(s) != 2 {
		g.t.Fatalf("missing bridge matrix %s", name)
	}
	n := g.Input(name, dtype.F32, tensor.MustShape(uint64(s[1]), uint64(s[0])))
	g.feeds.SetDevice(n, g.matrices[name])
	return n
}

func (g *bridgeGraph) linear(name string, x *tensor.Tensor) *tensor.Tensor {
	return g.MulMat(g.weight(name+".weight"), x)
}

func (g *bridgeGraph) norm(name string, x *tensor.Tensor) *tensor.Tensor {
	return g.WeightedRMSNorm(x, g.weight(name+".weight"), 1e-6)
}

func (g *bridgeGraph) ffn(name string, x *tensor.Tensor) *tensor.Tensor {
	return g.linear(name+".down", g.SwiGLU(g.linear(name+".gate", x), g.linear(name+".up", x)))
}

func (g *bridgeGraph) attention(name string, query, memory *tensor.Tensor) *tensor.Tensor {
	project := func(key string, x *tensor.Tensor) *tensor.Tensor {
		return g.Reshape(g.linear(name+"."+key, x), 96, 12, x.Shape.Dims[1])
	}
	y := g.AttentionWithOptions(project("q", query), project("k", memory), project("v", memory), tensor.AttentionOptions{Scale: hostmath.InvSqrt32(96)})
	return g.linear(name+".o", g.Reshape(y, 1152, query.Shape.Dims[1]))
}

type bridgeState map[string][]float32

func bridgeField(field string, i int) string { return fmt.Sprintf("%s.%d", field, i) }
func bridgeNormalize(out, x []float32, mean, std float32) {
	for i, v := range x {
		out[i] = (dtype.RoundBF16(v) - mean) / max(std, 1e-8)
	}
}

func bridgeAverage(x []float32, width int) []float32 {
	out := make([]float32, width)
	for i, v := range x {
		out[i%width] += v
	}
	for i := range out {
		out[i] /= float32(len(x) / width)
	}
	return out
}

func (b *bridgeTrial) persistent(x bridgeState) (memory, global, modulation []float32) {
	g := b.graph(false)
	weights := b.w.Parent.Values
	stats := weights["base.terminal_stats"]
	terminal := make([]float32, len(x["H"]))
	bridgeNormalize(terminal, x["H"], stats[0], stats[1])
	conv, rec := make([]float32, 24*8192*4), make([]float32, 24*32*128*128)
	var order []uint32
	for i := range 32 {
		if i%4 == 3 {
			continue
		}
		j := len(order) / 2
		normalize := func(out []float32, name string, family int) {
			k := i*2 + family
			bridgeNormalize(out, x[bridgeField(name, i)], weights["base.source_mean"][k], weights["base.source_std"][k])
		}
		normalize(conv[j*8192*4:], "C", 0)
		normalize(rec[j*32*128*128:], "R", 1)
		order = append(order, uint32(j), uint32(j+24))
	}
	c := g.linear("base.conv_input", g.linear("base.conv_input_basis", g.input("conv", conv, 8192*4)))
	r := g.linear("base.rec_input", g.Reshape(g.linear("base.rec_input_basis", g.input("rec", rec, 128*128)), 32*128, 24))
	h := g.linear("base.terminal_input", g.input("terminal", terminal, len(terminal)))
	s := g.Add(g.Concat(g.GetRows(g.Concat(c, r, 1), order), h, 1), g.weight("base.source_identity"))
	for i := range 2 {
		p := bridgeField("base.state_encoder", i)
		y := g.norm(p+".norm1", s)
		s = g.Add(s, g.Scale(g.attention(p+".attn", y, y), .5))
		s = g.Add(s, g.Scale(g.ffn(p+".ffn", g.norm(p+".norm2", s)), .5))
	}
	memory = g.result(g.norm("base.state_norm", s))[0]
	global = bridgeAverage(memory, 1152)
	g = b.graph(false)
	modulation = g.result(g.linear("base.modulation", g.input("global", global, len(global))))[0]
	return memory, global, modulation
}

func (b *bridgeTrial) encode(flat, modulation []float32, tuned bool) []float32 {
	g := b.graph(tuned)
	x := g.linear("base.kv_input", g.input("history", flat, 16384))
	scale, shift := slices.Clone(modulation[:2560]), slices.Clone(modulation[2560:])
	for i, v := range scale {
		scale[i] = 1 + .1*float32(math.Tanh(float64(v)))
		shift[i] *= .1
	}
	a, c := g.input("scale", scale, 2560), g.input("shift", shift, 2560)
	for i := range 4 {
		p := bridgeField("base.core", i)
		y := g.Add(g.Multiply(g.norm(p+".norm", x), a), c)
		x = g.Add(x, g.Scale(g.ffn(p+".ffn", y), .25))
	}
	return g.result(g.norm("base.kv_norm", x))[0]
}

// The router sees a local band, one ragged mean from each resolution
// and a global token. Invalid neighbours never enter the softmax.
func (b *bridgeTrial) local(q, z, global, centers, corrected []float32, tuned bool) []float32 {
	const width = 256
	n := len(z) / width
	bank := slices.Clone(z)
	var starts []int
	for _, scale := range []int{16, 64} {
		starts = append(starts, len(bank)/width)
		for chunk := range slices.Chunk(z, width*scale) {
			bank = append(bank, bridgeAverage(chunk, width)...)
		}
	}
	tail := bridgeAverage(z, width)
	for i := range tail {
		tail[i] += global[i]
	}
	bank = append(bank, tail...)
	radius, name := 8, "mixer"
	if corrected != nil {
		radius, name = 16, "route"
	}
	p := "base.position_router." + name
	g := b.graph(tuned)
	mem := g.input("bank", bank, width)
	projected := g.result(g.linear(p+".q", g.input("query", q, width)), g.linear(p+".k", mem), g.linear(p+".v", mem))
	bias := b.w.Parent.Values["base.position_router.pool_bias"]
	if tuned {
		bias = b.w.Compact.Values["KV.base.position_router.pool_bias"]
	}
	out := make([]float32, len(q))
	for i, center := range centers {
		mid := int(center)
		point := center
		if corrected != nil {
			point = corrected[i]
		}
		var positions [36]int
		var scores [36]float32
		used := 0
		add := func(j int, prior float32) {
			var dot float32
			for d, x := range projected[0][i*width:][:width] {
				dot += x * projected[1][j*width+d]
			}
			positions[used] = j
			scores[used] = dot/16 + prior
			used++
		}
		for j := max(0, mid-radius); j <= min(n-1, mid+radius); j++ {
			delta := float32(j) - point
			add(j, -delta*delta/4.5)
		}
		add(starts[0]+mid/16, bias[0])
		add(starts[1]+mid/64, bias[1])
		add(len(bank)/width-1, bias[2])
		hostmath.SoftmaxInPlace(scores[:used])
		row := out[i*width:][:width]
		for j, prob := range scores[:used] {
			for d, x := range projected[2][positions[j]*width:][:width] {
				row[d] += prob * x
			}
		}
	}
	g = b.graph(tuned)
	return g.result(g.linear(p+".o", g.input("mixed", out, width)))[0]
}

func (b *bridgeTrial) route(content, global, centers []float32, tuned bool) []float32 {
	const p = "base.position_router."
	n, m := len(content)/2560, len(centers)
	g := b.graph(tuned)
	first := g.result(g.norm(p+"source_norm", g.linear(p+"down", g.input("content", content, 2560))), g.linear(p+"global_projection", g.input("global", global, 1152)))
	z, global := first[0], first[1]
	positions := make([]float32, n)
	for i := range positions {
		positions[i] = float32(i)
	}
	mixed := b.local(z, z, global, positions, nil, tuned)
	for i, x := range mixed {
		z[i] += .25 * x
	}
	features := make([]float32, 10*m)
	anchors := make([]uint32, m)
	for i, center := range centers {
		a := features[i*10:][:10]
		a[0], a[1] = center/float32(max(1, n-1)), float32(i)/float32(max(1, m-1))
		for k, d := range []float64{1, 16, 256} {
			s, c := math.Sincos(float64(i) / d)
			a[2+k*2], a[3+k*2] = float32(s), float32(c)
		}
		a[8], a[9] = float32(math.Log1p(float64(n))/16), float32(math.Log1p(float64(m))/16)
		anchors[i] = uint32(math.RoundToEven(float64(center)))
	}
	g = b.graph(tuned)
	norm := g.norm(p+"mixed_norm", g.input("z", z, 256))
	pos := g.linear(p+"position", g.input("features", features, 10))
	q := g.norm(p+"query_norm", g.Add(g.Add(g.GetRows(norm, anchors), pos), g.input("global", global, 256)))
	result := g.result(norm, q, g.linear(p+"offset", q))
	z, offsets := result[0], result[2]
	var previous float32
	for i, v := range offsets {
		previous = max(previous, min(float32(n-1), centers[i]+4*float32(math.Tanh(float64(v)))))
		offsets[i] = previous
	}
	routed := b.local(result[1], z, global, centers, offsets, tuned)
	for i, j := range anchors {
		for k, x := range z[int(j)*256:][:256] {
			routed[i*256+k] -= x
		}
	}
	g = b.graph(tuned)
	up := g.linear(p+"up", g.input("routed", routed, 256))
	return g.result(g.Add(g.GetRows(g.input("content", content, 2560), anchors), g.Scale(up, .25)))[0]
}

// The source and target share 4 heads of width 256. Convert the first
// 64 channels of each key at its own clock, with the release's BF16
// coefficients. The inverse also undoes the scale from rounding them.
func bridgeRotate(x, freq []float32, pos int, inverse bool) {
	for i, f := range freq {
		s, c := math.Sincos(float64(float32(pos) * f))
		si, co := dtype.RoundBF16(float32(s)), dtype.RoundBF16(float32(c))
		a, d := x[i], x[i+len(freq)]
		if inverse {
			mag := si*si + co*co
			x[i], x[i+len(freq)] = (a*co+d*si)/mag, (d*co-a*si)/mag
		} else {
			x[i] = dtype.RoundBF16(dtype.RoundBF16(a*co) - dtype.RoundBF16(d*si))
			x[i+len(freq)] = dtype.RoundBF16(dtype.RoundBF16(d*co) + dtype.RoundBF16(a*si))
		}
	}
}

func (b *bridgeTrial) history(state bridgeState, n int) []float32 {
	w := b.w.Parent.Values
	flat := make([]float32, n*16384)
	for j := range 8 {
		layer := 4*j + 3
		for family, label := range []string{"K", "V"} {
			data := state[bridgeField(label, layer)]
			mean, std := w["base.source_mean"][2*layer+family], w["base.source_std"][2*layer+family]
			for t := range n {
				for head := range 4 {
					row := flat[t*16384+(2*j+family)*1024+head*256:][:256]
					for k, v := range data[(head*n+t)*256:][:256] {
						row[k] = dtype.RoundBF16(v)
					}
					if family == 0 {
						bridgeRotate(row, w["base.source_rope.inv_freq"], t, true)
					}
					for k, v := range row {
						row[k] = (v - mean) / max(1e-8, std)
					}
				}
			}
		}
	}
	return flat
}

// A layer's recurrent heads are independent small matrix products.
func (b *bridgeTrial) products(left, right []float32, m, k, n int) []float32 {
	t := b.t
	count := len(left) / (m * k)
	if count*m*k != len(left) || count*k*n != len(right) {
		t.Fatal("inconsistent recurrent factors")
	}
	out := make([]float32, count*m*n)
	mem := device.NewAllocationSet(b.worker)
	defer func() { testcheck.NoError(t, mem.Close()) }()
	a := testcheck.Must(mem.Upload(t.Context(), driver.Bytes(left)))(t)
	d := testcheck.Must(mem.Upload(t.Context(), driver.Bytes(right)))(t)
	c := testcheck.Must(mem.Allocate(t.Context(), uint64(len(out))*4))(t)
	testcheck.NoError(t, b.worker.Do(t.Context(), func(s *device.State) (err error) {
		lib, err := cublas.Open()
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, lib.Close()) }()
		h, err := lib.Create()
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, lib.Destroy(h)) }()
		if err := lib.RowMajorGEMMStridedBatchedF32(h, false, false, int32(m), int32(k), int32(n), a, int64(m*k), d, int64(k*n), c, int64(m*n), int32(count)); err != nil {
			return err
		}
		return s.Driver.MemcpyDtoH(driver.Bytes(out), c)
	}))
	return out
}

func (b *bridgeTrial) decode(out bridgeState, memory, global, last []float32, mode int) {
	w := b.w.Parent.Values
	g := b.graph(false)
	final := g.linear("base.final_kv_condition", g.input("last", last, 2560))
	q := g.Add(g.Add(g.weight("base.target_queries"), g.input("global", global, 1152)), final)
	mem := g.Add(g.input("memory", memory, 1152), final)
	q = g.Add(q, g.attention("base.cross", g.norm("base.query_norm", q), g.norm("base.memory_norm", mem)))
	q = g.norm("base.decoder_norm", g.Add(q, g.Scale(g.ffn("base.query_ffn", g.norm("base.query_ffn_norm", q)), .5)))
	// The identity hook applies only to the paired convolution and recurrent queries.
	term := g.linear("base.terminal_output", g.GetRows(q, []uint32{96}))
	indices := make([]uint32, 96)
	for i := range indices {
		indices[i] = uint32(i)
	}
	identity := g.RMSNorm(g.GetRows(g.weight("base.target_queries"), indices), 1e-6)
	q = g.RMSNorm(g.Add(g.GetRows(q, indices), identity), 1e-6)
	even, odd := make([]uint32, 48), make([]uint32, 48)
	for i := range even {
		even[i], odd[i] = uint32(2*i), uint32(2*i+1)
	}
	conv := g.linear("base.conv_output_basis", g.linear("base.conv_output", g.GetRows(q, even)))
	z := g.Reshape(g.linear("base.rec_output", g.GetRows(q, odd)), 128, 48*48)
	result := g.result(term, conv, g.linear("base.rec_output_basis.left", z), g.linear("base.rec_output_basis.right", z), g.linear("head_basis.g", z))
	stats := w["base.terminal_stats"]
	h := result[0]
	for i, v := range h {
		h[i] = dtype.RoundBF16(v*w["base.terminal_gain"][0]*stats[3] + stats[2])
	}
	g = b.graph(false)
	bank := bridgeField("banks", mode)
	residual := g.result(g.linear(bank+".up", g.linear(bank+".down", g.RMSNorm(g.input("h", h, 5120), 1e-6))))[0]
	for i, v := range h {
		h[i] = dtype.RoundBF16(v + residual[i])
	}
	out["H"] = h
	r := b.products(result[2], result[3], 128, 96, 128)
	u := slices.Clone(w["head_basis.U"])
	coeff := result[4]
	for j, v := range coeff {
		coeff[j] = 1 + .1*float32(math.Tanh(float64(v+w["head_basis.g.bias"][j%128])))
	}
	for i := range u {
		u[i] *= coeff[(i/(128*128))*128+i%128]
	}
	delta := b.products(u, w["head_basis.V"], 128, 128, 128)
	var ld, lu, rd, ru []float32
	for j := range 48 {
		layer := j + j/3
		selectMode := func(name string) []float32 {
			values := b.w.Compact.Values[fmt.Sprintf("CR.p.%s_%d", name, layer)]
			return values[mode*len(values)/2:][:len(values)/2]
		}
		ld = append(ld, selectMode("R_left_down")...)
		lu = append(lu, selectMode("R_left_up")...)
		rd = append(rd, selectMode("R_right_down")...)
		ru = append(ru, selectMode("R_right_up")...)
		restore := func(row []float32, name string, family int) {
			slot := 2*layer + family
			mu := w["base.target_mean"][slot]
			means := b.w.Means.Values[bridgeField(name, layer)]
			for i, v := range row {
				if family == 1 {
					v *= float32(3 / math.Sqrt(96))
				}
				v = v*w["base.output_gain"][slot]*w["base.target_std"][slot] + mu
				if family == 0 {
					v = dtype.RoundBF16(v)
				}
				row[i] = v - mu + means[i]
			}
		}
		c := result[1][j*40960:][:40960]
		restore(c, "C", 0)
		var sq float64
		for i, v := range c {
			c[i] = dtype.RoundBF16(v)
			sq += float64(c[i] * c[i])
		}
		rms := float32(math.Sqrt(sq/float64(len(c)) + 1e-12))
		gain, bias := selectMode("C_gain"), selectMode("C_bias")
		for i, v := range c {
			c[i] = dtype.RoundBF16(v*(1+gain[i]) + rms*bias[i])
		}
		out[bridgeField("C", layer)] = c
		const size = 48 * 128 * 128
		rec := r[j*size:][:size]
		restore(rec, "R", 1)
		for i := range rec {
			rec[i] += delta[j*size+i] * w["head_basis.scale"][j]
		}
		out[bridgeField("R", layer)] = rec
	}
	left := b.products(lu, b.products(ld, r, 4, 128, 128), 128, 4, 128)
	right := b.products(b.products(r, rd, 128, 128, 4), ru, 128, 4, 128)
	for i := range r {
		r[i] += left[i]
		r[i] += right[i]
	}
}

func (b *bridgeTrial) translate(state bridgeState, n int, centers []float32, mode int) bridgeState {
	memory, global, mod := b.persistent(state)
	flat := b.history(state, n)
	parent := b.route(b.encode(flat, mod, false), global, centers, false)
	out := bridgeState{}
	b.decode(out, memory, global, parent[len(parent)-2560:], mode)
	content := b.route(b.encode(flat, mod, true), global, centers, true)
	m := len(centers)
	w := b.w.Parent.Values
	for j := range 16 {
		for _, kind := range []string{"K", "V"} {
			out[bridgeField(kind, j*4+3)] = make([]float32, m*1024)
		}
	}
	start := 0
	for chunk := range slices.Chunk(content, 512*2560) {
		g := b.graph(true)
		rows := g.result(g.linear("base.kv_output", g.input("content", chunk, 2560)))[0]
		for j := range 16 {
			layer := j*4 + 3
			for family, label := range []string{"K", "V"} {
				data := out[bridgeField(label, layer)]
				slot := 2*layer + family
				for t := range len(chunk) / 2560 {
					for head := range 4 {
						row := data[(head*m+start+t)*256:][:256]
						for i, v := range rows[t*32768+(j*2+family)*1024+head*256:][:256] {
							row[i] = dtype.RoundBF16(v*w["base.output_gain"][slot]*w["base.target_std"][slot] + w["base.target_mean"][slot])
						}
						if family == 0 {
							bridgeRotate(row, w["base.target_rope.inv_freq"], start+t, false)
						}
					}
				}
			}
		}
		start += len(chunk) / 2560
	}
	return out
}

// LatentPort native/layout.cu at 45d1c543. The cache stores [token,head,channel]
// for attention and [tiled value head,value,key] for recurrence. The bridge
// stores [head,token,channel] and [grouped value head,key,value].
func bridgeLayout(t *testing.T, r *inference.Runner, n int, state bridgeState, source *inference.BridgeSnapshot) (keys, values [][]float32) {
	spec := r.Spec()
	order := testcheck.Must(modelintake.BridgeHeadOrder(spec))(t)
	if source != nil && len(source.Cache.Layers) != int(spec.BlockCount) {
		t.Fatal("inconsistent bridge cache layer count")
	}
	if source == nil && len(state) != 1+2*int(spec.BlockCount) {
		t.Fatal("inconsistent translated cache layer count")
	}
	keys, values = make([][]float32, spec.BlockCount), make([][]float32, spec.BlockCount)
	for layer := range keys {
		linear := spec.IsRecurrentLayer(uint32(layer))
		width := len(order) * 128
		channels := 2*int(spec.SSMGroupCount)*128 + width
		nk, nv := n*1024, n*1024
		kind := "KV"
		ck, cv := nk, nv
		if linear {
			kind = "CR"
			nk, nv = channels*3, width*128
			ck, cv = channels*4, nv
		}
		key, value := bridgeField(kind[:1], layer), bridgeField(kind[1:], layer)
		if source != nil {
			keys[layer], values[layer] = source.Cache.Layers[layer].Key.Data, source.Cache.Layers[layer].Value.Data
			state[key], state[value] = make([]float32, ck), make([]float32, cv)
		} else {
			keys[layer], values[layer] = make([]float32, nk), make([]float32, nv)
		}
		a, b, c, d := keys[layer], values[layer], state[key], state[value]
		if len(a) != nk || len(b) != nv || len(c) != ck || len(d) != cv {
			t.Fatalf("wrong bridge geometry at layer %d", layer)
		}
		if !linear {
			for p := range n {
				for h := range 4 {
					i, j := (p*4+h)*256, (h*n+p)*256
					if source != nil {
						copy(c[j:j+256], a[i:i+256])
						copy(d[j:j+256], b[i:i+256])
					} else {
						copy(a[i:i+256], c[j:j+256])
						copy(b[i:i+256], d[j:j+256])
					}
				}
			}
			continue
		}
		for i := range channels {
			j := i
			if v := i - (channels - width); v >= 0 {
				j = channels - width + int(order[v/128])*128 + v%128
			}
			if source != nil {
				prior := source.Previous[layer]
				if len(prior) != nk || prior[3*i+1] != a[3*i] || prior[3*i+2] != a[3*i+1] {
					t.Fatalf("shifted convolution at layer %d channel %d", layer, i)
				}
				c[4*j] = prior[3*i]
				copy(c[4*j+1:4*j+4], a[3*i:3*i+3])
			} else {
				copy(a[3*i:3*i+3], c[4*j+1:4*j+4])
			}
		}
		for h, group := range order {
			for v := range 128 {
				for k := range 128 {
					i, j := (h*128+v)*128+k, (int(group)*128+k)*128+v
					if source != nil {
						d[j] = b[i]
					} else {
						b[i] = d[j]
					}
				}
			}
		}
	}
	return keys, values
}
