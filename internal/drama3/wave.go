package drama3

import (
	"context"
	"errors"
	"fmt"
	"math"

	"overgo/internal/gguf"
	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/model"
	"overgo/internal/recipecontract"
)

// What Fish Audio's codec fixes and its file does not state (codec.pth has no config; mtmd-model.cpp at llama.cpp b13584).
const (
	SampleRate     = 44100
	codebooks      = 10
	waveHeads      = 16
	waveWindow     = 128 // frames a frame's attention sees, its own among them
	waveRopeBase   = 10000
	waveNormGuard  = 1e-5
	blockNormGuard = 1e-6
	unitKernels    = 2 // a residual unit's dilated convolution and the pointwise one after it
	// piece is how many frames are drawn at a time. The widest activation of a piece is 96 channels of 2,048 samples a
	// frame, 25 MB, so a take of any length needs no more memory than that.
	piece = 32
	// span is the samples of one output row a convolution fills before it goes to the next: 8 KB, which stays in the first
	// cache beside a row of its input.
	span = 2048
	// sineCost is a sine's time in multiply-adds, which decides only over how many threads an activation is spread.
	sineCost = 16
)

// unitDilations are the reaches of a stage's three residual units.
var unitDilations = [...]int{1, 3, 9}

// weights reads the tensors of one file as float32, and holds the first refusal.
type weights struct {
	ctx  context.Context
	file *gguf.File
	err  error
}

// read is a tensor by its name and its shape, the slowest axis first; an extent of 0 is any.
func (w *weights) read(name string, shape ...int) []float32 {
	if w.err != nil {
		return nil
	}
	info, found := w.file.Tensor(name)
	if !found {
		w.err = fmt.Errorf("drama3: the file has no %s", name)
		return nil
	}
	held := info.Extents()
	fits := len(held) == len(shape)
	for i := range shape {
		fits = fits && (shape[i] == 0 || held[len(held)-1-i] == uint64(shape[i]))
	}
	if !fits {
		w.err = fmt.Errorf("drama3: %s is %v from its fastest axis, want %v from its slowest", name, held, shape)
		return nil
	}
	value, err := model.LoadHostTensor(w.ctx, w.file, info)
	w.err = err
	return value.Data
}

// extent is a tensor's length along an axis counted from its fastest, and 0 when the file has no such tensor.
func (w *weights) extent(name string, axis int) int {
	info, _ := w.file.Tensor(name)
	return int(info.Shape[axis])
}

// convolution is one causal 1-D convolution over planar rows, its weights [out][in][kernel]. A depthwise one reads the
// row it writes. interleave above 1 is a transposed one of that stride: each output channel is that many rows, one for
// each phase, which come together as one row that many times as long. gather above 1 is the reverse: that many ticks of
// a channel are as many rows of in, so a tick of the output reads them all.
type convolution struct {
	weight, bias                              []float32
	in, out, kernel, dilation, stride, gather int
	depthwise                                 bool
}

func (w *weights) convolution(name string, in, out, kernel, dilation int) convolution {
	return convolution{weight: w.read(name+".weight", out, in, kernel), bias: w.read(name+".bias", out),
		in: in, out: out, kernel: kernel, dilation: dilation, stride: 1}
}

// transposed reads a transposed convolution whose kernel is taps strides long. A sample at phase p of tick t is the sum
// over the ticks t-m of input times the kernel at p+m*stride, so its phases are convolutions of taps ticks.
func (w *weights) transposed(name string, in, out, stride, taps int) convolution {
	stored, bias := w.read(name+".weight", in, out, stride*taps), w.read(name+".bias", out)
	c := convolution{in: in, out: out, kernel: taps, dilation: 1, stride: stride}
	if w.err != nil {
		return c
	}
	c.weight = make([]float32, len(stored))
	for from := range in {
		for to := range out {
			for at, weight := range stored[(from*out+to)*stride*taps:][:stride*taps] {
				row, back := to*stride+at%stride, at/stride
				c.weight[(row*in+from)*taps+taps-1-back] = weight
			}
		}
	}
	c.bias = make([]float32, out*stride)
	for row := range c.bias {
		c.bias[row] = bias[row/stride]
	}
	return c
}

// run convolves n ticks of x, planar, after the ticks in past, which it replaces by the last ones of x.
func (c *convolution) run(x []float32, past *[]float32) []float32 {
	if c.gather > 1 {
		x = gathered(x, c.in/c.gather, c.gather)
	}
	reach := (c.kernel - 1) * c.dilation
	n := len(x) / c.in
	joined := x
	if reach > 0 {
		if *past == nil {
			*past = make([]float32, c.in*reach)
		}
		joined = make([]float32, c.in*(reach+n))
		for row := range c.in {
			line := joined[row*(reach+n):][:reach+n]
			copy(line, (*past)[row*reach:][:reach])
			copy(line[reach:], x[row*n:][:n])
			copy((*past)[row*reach:][:reach], line[n:])
		}
	}
	sources := c.in
	if c.depthwise {
		sources = 1
	}
	rows := c.out * c.stride
	// Tap k of source s reads the source's row k dilations on.
	offsets := make([]int, sources*c.kernel)
	for i := range offsets {
		offsets[i] = i/c.kernel*(reach+n) + i%c.kernel*c.dilation
	}
	y := make([]float32, rows*n)
	hostmath.ParallelRangeF64(rows, n*len(offsets), func(from, to int) {
		for row := from; row < to; row++ {
			source := joined
			if c.depthwise {
				source = joined[row*(reach+n):]
			}
			for at := 0; at < n; at += span {
				dst := y[row*n+at : row*n+min(at+span, n)]
				if c.bias != nil {
					for i := range dst {
						dst[i] = c.bias[row]
					}
				}
				hostmath.AccumulateTaps(dst, source[at:], offsets, c.weight[row*len(offsets):][:len(offsets)])
			}
		}
	})
	if c.stride == 1 {
		return y
	}
	joinedPhases := make([]float32, len(y))
	for row := range c.out {
		line := joinedPhases[row*n*c.stride:][:n*c.stride]
		for phase := range c.stride {
			for tick, value := range y[(row*c.stride+phase)*n:][:n] {
				line[tick*c.stride+phase] = value
			}
		}
	}
	return joinedPhases
}

// gathered turns channels rows into phases as many, every row's ticks dealt out in turn: the first ticks of every
// channel's phases first.
func gathered(x []float32, channels, phases int) []float32 {
	n := len(x) / channels / phases
	dealt := make([]float32, channels*phases*n)
	for channel := range channels {
		row := x[channel*n*phases:]
		for phase := range phases {
			line := dealt[(phase*channels+channel)*n:][:n]
			for tick := range line {
				line[tick] = row[tick*phases+phase]
			}
		}
	}
	return dealt
}

// pasts are what a take's convolutions look back on, in the order they run, so a piece begins where the one before it
// ended.
type pasts struct {
	held [][]float32
	next int
}

func (p *pasts) run(c *convolution, x []float32) []float32 {
	if p.next == len(p.held) {
		p.held = append(p.held, nil)
	}
	p.next++
	return c.run(x, &p.held[p.next-1])
}

// snake adds sin^2(alpha x) beta to every sample of a planar activation.
type snake struct{ alpha, beta []float32 }

func (w *weights) snake(name string, channels int) snake {
	return snake{w.read(name+".alpha", channels), w.read(name+".beta", channels)}
}

func (s snake) apply(x []float32) {
	n := len(x) / len(s.alpha)
	hostmath.ParallelRangeF64(len(s.alpha), n*sineCost, func(from, to int) {
		for channel := from; channel < to; channel++ {
			row := x[channel*n:][:n]
			for i, value := range row {
				sine := float32(math.Sin(float64(value * s.alpha[channel])))
				row[i] = value + sine*sine*s.beta[channel]
			}
		}
	})
}

// dense reads a linear layer as a convolution of one tick, for planar rows.
func (w *weights) dense(name string, in, out int) convolution {
	return convolution{weight: w.read(name+".weight", out, in), in: in, out: out, kernel: 1, dilation: 1, stride: 1}
}

// waveLayer is one layer of the codec's transformer: windowed causal attention, then a gated unit, each scaled a
// channel at a time before it is added.
type waveLayer struct {
	attentionNorm, unitNorm    []float32
	attentionScale, unitScale  []float32
	query, key, value, project convolution
	gate, up, down             convolution
}

// attention is one of the codec's transformers: its layers, each frame seeing window frames, its own among them.
type attention struct {
	width, window int
	layers        []waveLayer
	norm          []float32
	rotary        []float64
}

// attention reads the layers from and on, count of them or as many as there are, whose tensors name begins.
func (w *weights) attention(name string, from, count, window int, norm string) attention {
	a := attention{width: w.extent(norm, 0), window: window}
	a.norm, a.rotary = w.read(norm, a.width), hostmath.RopeInvFreq(waveRopeBase, a.width/waveHeads)
	for il := from; count == 0 || il < from+count; il++ {
		name := fmt.Sprintf(name, il)
		gated := w.extent(name+"ffn_up.weight", 1)
		if gated == 0 && count == 0 {
			break
		}
		square := func(part string) convolution { return w.dense(name+part, a.width, a.width) }
		row := func(part string) []float32 { return w.read(name+part+".weight", a.width) }
		a.layers = append(a.layers, waveLayer{
			attentionNorm: row("ln1"), unitNorm: row("ln2"), attentionScale: row("ls1"), unitScale: row("ls2"),
			query: square("attn_q"), key: square("attn_k"), value: square("attn_v"), project: square("attn_out"),
			gate: w.dense(name+"ffn_gate", a.width, gated), up: w.dense(name+"ffn_up", a.width, gated), down: w.dense(name+"ffn_down", gated, a.width),
		})
	}
	return a
}

// mixing is a depthwise convolution and two pointwise layers, added to what they read.
type mixing struct {
	spread               convolution
	norm, normBias, gain []float32
	expand, contract     convolution
}

func (w *weights) mixing(name string, width int, spread convolution) mixing {
	wide := w.extent(name+"pw1.weight", 1)
	m := mixing{
		spread: spread, norm: w.read(name+"norm.weight", width), normBias: w.read(name+"norm.bias", width), gain: w.read(name+"gamma", width),
		expand: w.dense(name+"pw1", width, wide), contract: w.dense(name+"pw2", wide, width),
	}
	m.expand.bias, m.contract.bias = w.read(name+"pw1.bias", wide), w.read(name+"pw2.bias", width)
	return m
}

func (m *mixing) add(x []float32, past *pasts) {
	width := len(m.norm)
	h := planar(past.run(&m.spread, x), len(x)/width)
	n := len(h) / width
	hostmath.LayerNormInto(h, h, m.norm, m.normBias, n, width, blockNormGuard)
	h = m.expand.run(planar(h, width), nil)
	hostmath.GELUErfInPlace(h)
	for i, value := range m.contract.run(h, nil) {
		x[i] += value * m.gain[i/n]
	}
}

// units are a stage's three residual units, each a dilated convolution and a pointwise one behind their snakes.
type units [len(unitDilations)][unitKernels]struct {
	open snake
	over convolution
}

// units reads a stage's, its convolutions by read.
func (w *weights) units(name string, channels int, read func(name string, dilation int) convolution) units {
	var u units
	for ir, dilation := range unitDilations {
		for ik, reach := range [unitKernels]int{dilation, 1} {
			part := fmt.Sprintf("%sres.%d.", name, ir)
			u[ir][ik].open = w.snake(fmt.Sprintf("%sact%d", part, ik+1), channels)
			u[ir][ik].over = read(fmt.Sprintf("%sconv%d", part, ik+1), reach)
		}
	}
	return u
}

func (u *units) add(x []float32, past *pasts) {
	for ir := range u {
		h := append([]float32(nil), x...)
		for ik := range u[ir] {
			unit := &u[ir][ik]
			unit.open.apply(h)
			h = past.run(&unit.over, h)
		}
		hostmath.AddBias(x, h)
	}
}

// widening doubles the ticks of a frame.
type widening struct {
	double convolution
	mixing
}

// stage is one block of the sample half: it halves the channels, multiplies the ticks and adds its units.
type stage struct {
	open  snake
	widen convolution
	units
}

// Wave turns a take's codes into its samples: the decoder half of Fish Audio's codec. Every layer of it is causal.
type Wave struct {
	width     int
	books     [codebooks][]float32
	frames    attention
	widenings []widening
	entry     convolution
	stages    []stage
	close     snake
	last      convolution
}

// ReadWave reads the decoder of a GGUF file mtmd's conversion wrote (Drama 3's mmproj).
func ReadWave(ctx context.Context, file *gguf.File) (*Wave, error) {
	const root = "a.gen.wav."
	w := &weights{ctx: ctx, file: file}
	d := &Wave{frames: w.attention(root+"tfm.blk.%d.", 0, 0, waveWindow, root+"tfm.output_norm.weight")}
	d.width = d.frames.width
	if d.width == 0 || d.width%waveHeads != 0 || len(d.frames.layers) == 0 {
		return nil, errors.New("drama3: the file holds no codec")
	}
	first := w.read(root+"quant.first.codebook.weight", 0, d.width)
	rest := w.read(root+"quant.rest.codebook.weight", codebooks-1, 0, d.width)
	if w.err != nil {
		return nil, w.err
	}
	d.books[0] = first
	for book := range d.books[1:] {
		size := len(rest) / (codebooks - 1)
		d.books[1+book] = rest[book*size:][:size]
	}
	for il := 0; w.extent(fmt.Sprintf(root+"up.blk.%d.gamma", il), 0) != 0; il++ {
		name := fmt.Sprintf(root+"up.blk.%d.", il)
		spread := convolution{in: d.width, out: d.width, kernel: w.extent(name+"dwconv.weight", 0), dilation: 1, stride: 1, depthwise: true,
			weight: w.read(name+"dwconv.weight", d.width, 1, 0), bias: w.read(name+"dwconv.bias", d.width)}
		d.widenings = append(d.widenings, widening{
			double: w.transposed(name+"conv", d.width, d.width, w.extent(name+"conv.weight", 0), 1), mixing: w.mixing(name, d.width, spread)})
	}
	// The sample half's kernels are as long as the file says; a stage's transposed kernel is two of its strides.
	kernel := func(name string) int { return w.extent(name+".weight", 0) }
	channels := w.extent(root+"dac.entry.weight", 2)
	d.entry = w.convolution(root+"dac.entry", d.width, channels, kernel(root+"dac.entry"), 1)
	for il := 0; w.extent(fmt.Sprintf(root+"dac.blk.%d.snake.alpha", il), 0) != 0; il++ {
		name := fmt.Sprintf(root+"dac.blk.%d.", il)
		s := stage{open: w.snake(name+"snake", channels), widen: w.transposed(name+"conv", channels, channels/2, kernel(name+"conv")/2, 2)}
		channels /= 2
		s.units = w.units(name, channels, func(name string, dilation int) convolution {
			return w.convolution(name, channels, channels, kernel(name), dilation)
		})
		d.stages = append(d.stages, s)
	}
	d.close = w.snake(root+"dac.post_snake", channels)
	d.last = w.convolution(root+"dac.post_conv", channels, 1, kernel(root+"dac.post_conv"), 1)
	return d, w.err
}

// Decode draws a take: codes holds ten a frame, a frame after another.
func (d *Wave) Decode(ctx context.Context, codes []int32) ([]float32, error) {
	frames := len(codes) / codebooks
	if frames == 0 || len(codes)%codebooks != 0 {
		return nil, fmt.Errorf("drama3: %d codes are no whole frames of %d", len(codes), codebooks)
	}
	rows := make([]float32, frames*d.width)
	for at, code := range codes {
		book := d.books[at%codebooks]
		if code < 0 || int(code) >= len(book)/d.width {
			return nil, fmt.Errorf("drama3: frame %d holds code %d of codebook %d, which has %d", at/codebooks, code, at%codebooks, len(book)/d.width)
		}
		hostmath.AddBias(rows[at/codebooks*d.width:][:d.width], book[int(code)*d.width:][:d.width])
	}
	d.frames.attend(rows)
	var samples []float32
	var past pasts
	for from := 0; from < frames; from += piece {
		if err := context.Cause(ctx); err != nil {
			return nil, err
		}
		drawn := d.draw(rows[from*d.width:min(from+piece, frames)*d.width], &past)
		if err := media.EmitAudio(ctx, media.DecodedAudio{Samples: drawn,
			Format: recipecontract.AudioFormat{SampleRate: SampleRate, Channels: 1, Encoding: "pcm-f32le"}}); err != nil {
			return nil, err
		}
		samples = append(samples, drawn...)
	}
	return samples, nil
}

// attend runs the transformer over a take's frames, a row each, in place.
func (a *attention) attend(rows []float32) {
	n, size := len(rows)/a.width, a.width/waveHeads
	scale := float32(1 / math.Sqrt(float64(size)))
	h := make([]float32, len(rows))
	normed := func(norm []float32) []float32 {
		hostmath.RMSNormInto(h, rows, norm, n, a.width, waveNormGuard)
		return planar(h, a.width)
	}
	add := func(part, gain []float32) {
		for i, value := range planar(part, n) {
			rows[i] += value * gain[i%a.width]
		}
	}
	for i := range a.layers {
		layer := &a.layers[i]
		x := normed(layer.attentionNorm)
		q, k, v := planar(layer.query.run(x, nil), n), planar(layer.key.run(x, nil), n), planar(layer.value.run(x, nil), n)
		for at := 0; at < len(rows); at += size {
			hostmath.ApplyRotaryHalf(q[at:][:size], a.rotary, at/a.width)
			hostmath.ApplyRotaryHalf(k[at:][:size], a.rotary, at/a.width)
		}
		for i := range q {
			q[i] *= scale
		}
		hostmath.WindowedCausalAttention(h, q, k, v, n, waveHeads, waveHeads, size, a.window)
		add(layer.project.run(planar(h, a.width), nil), layer.attentionScale)
		x = normed(layer.unitNorm)
		gate := layer.gate.run(x, nil)
		hostmath.SiLUGate(gate, gate, layer.up.run(x, nil))
		add(layer.down.run(gate, nil), layer.unitScale)
	}
	hostmath.RMSNormInto(rows, rows, a.norm, n, a.width, waveNormGuard)
}

// draw turns a piece's rows into samples.
func (d *Wave) draw(rows []float32, past *pasts) []float32 {
	past.next = 0
	x := planar(rows, d.width)
	for i := range d.widenings {
		up := &d.widenings[i]
		x = past.run(&up.double, x)
		up.add(x, past)
	}
	x = past.run(&d.entry, x)
	for i := range d.stages {
		s := &d.stages[i]
		s.open.apply(x)
		x = past.run(&s.widen, x)
		s.add(x, past)
	}
	d.close.apply(x)
	x = past.run(&d.last, x)
	for i, value := range x {
		x[i] = float32(math.Tanh(float64(value)))
	}
	return x
}

// planar turns rows of width values into width rows, a value of each.
func planar(rows []float32, width int) []float32 {
	n := len(rows) / width
	turned := make([]float32, len(rows))
	for i, value := range rows {
		turned[i%width*n+i/width] = value
	}
	return turned
}
