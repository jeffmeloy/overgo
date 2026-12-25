package drama3

import (
	"context"
	"fmt"
	"math"

	"overgo/internal/gguf"
)

// What the encoder's file does not state (fish-s2-spkenc.cpp at llama.cpp b13584).
const (
	frameSamples  = 2048 // of one frame of ten codes
	hearingLayers = 4    // of its transformer's, those that close the sample half
	hearingWindow = 512  // ticks a tick of theirs sees
)

// narrowing is one block of the encoder's sample half: its units, then a convolution that takes several ticks for one
// and doubles the channels.
type narrowing struct {
	units
	open   snake
	narrow convolution
}

// halving takes two ticks for one.
type halving struct {
	narrow convolution
	mixing
}

// Voice turns a recording into the codes of its frames: the encoder half of Fish Audio's codec.
type Voice struct {
	entry    convolution
	stages   []narrowing
	hearing  attention
	close    snake
	last     convolution
	halvings []halving
	frames   attention
	// into projects a frame for each codebook, entries are the codebook's directions there and books the rows they stand for.
	into    [codebooks]convolution
	entries [codebooks][]float32
	books   [codebooks][]float32
}

// tapsFirst reads a convolution the file holds by its taps, then its outputs; with a gather it takes that many ticks for
// one, and in counts the channels before that.
func (w *weights) tapsFirst(name string, in, out, dilation, gather int) convolution {
	c := convolution{in: in * gather, out: out, kernel: w.extent(name+".weight", 2), dilation: dilation, stride: 1, gather: gather}
	stored := w.read(name+".weight", c.kernel, out, c.in)
	c.weight, c.bias = make([]float32, len(stored)), w.read(name+".bias", out)
	for at, weight := range stored {
		c.weight[at%(out*c.in)*c.kernel+at/(out*c.in)] = weight
	}
	return c
}

// ReadVoice reads the encoder of the file whose decoder wave is.
func ReadVoice(ctx context.Context, file *gguf.File, wave *Wave) (*Voice, error) {
	const root = "a.codec."
	w := &weights{ctx: ctx, file: file}
	v := &Voice{books: wave.books}
	channels := w.extent(root+"enc.entry.weight", 1)
	if channels == 0 {
		return nil, fmt.Errorf("drama3: the file has no %senc.entry.weight, which hears a recording", root)
	}
	v.entry = w.tapsFirst(root+"enc.entry", 1, channels, 1, 1)
	// A convolution's stored inputs are its channels, as many times as the ticks it gathers.
	gathers := func(name string) int { return w.extent(name+".weight", 0) / channels }
	for il := 0; w.extent(fmt.Sprintf(root+"enc.blk.%d.snake.alpha", il), 0) != 0; il++ {
		name := fmt.Sprintf(root+"enc.blk.%d.", il)
		v.stages = append(v.stages, narrowing{
			units: w.units(name, channels, func(name string, dilation int) convolution { return w.tapsFirst(name, channels, channels, dilation, 1) }),
			open:  w.snake(name+"snake", channels), narrow: w.tapsFirst(name+"conv", channels, 2*channels, 1, gathers(name+"conv"))})
		channels *= 2
	}
	v.hearing = w.attention("a.blk.%d.", 0, hearingLayers, hearingWindow, "a.post_ln.weight")
	v.close, v.last = w.snake(root+"enc.post_snake", channels), w.tapsFirst(root+"enc.post_conv", channels, channels, 1, 1)
	for il := 0; w.extent(fmt.Sprintf(root+"down.blk.%d.gamma", il), 0) != 0; il++ {
		name := fmt.Sprintf(root+"down.blk.%d.", il)
		spread := convolution{in: channels, out: channels, kernel: w.extent(name+"dwconv.weight", 1), dilation: 1, stride: 1, depthwise: true,
			bias: w.read(name+"dwconv.bias", channels)}
		spread.weight = planar(w.read(name+"dwconv.weight", spread.kernel, channels), channels)
		v.halvings = append(v.halvings, halving{narrow: w.tapsFirst(name+"conv", channels, channels, 1, gathers(name+"conv")), mixing: w.mixing(name, channels, spread)})
	}
	v.frames = w.attention("a.blk.%d.", hearingLayers, 0, waveWindow, root+"pre_norm.weight")
	entry := w.extent(root+"vq.first.codebook.weight", 0)
	v.into[0], v.entries[0] = w.dense(root+"vq.first.in_proj", channels, entry), w.read(root+"vq.first.codebook.weight", 0, entry)
	v.into[0].bias = w.read(root+"vq.first.in_proj.bias", entry)
	projections, biases := w.read(root+"vq.rest.in_proj.weight", codebooks-1, entry, channels), w.read(root+"vq.rest.in_proj.bias", codebooks-1, entry)
	entries := w.read(root+"vq.rest.codebook.weight", codebooks-1, 0, entry)
	if w.err != nil {
		return nil, w.err
	}
	for rest := range codebooks - 1 {
		size := len(entries) / (codebooks - 1)
		v.into[1+rest] = convolution{weight: projections[rest*entry*channels:][:entry*channels], bias: biases[rest*entry:][:entry],
			in: channels, out: entry, kernel: 1, dilation: 1, stride: 1}
		v.entries[1+rest] = entries[rest*size:][:size]
	}
	return v, nil
}

// Codes hears samples at SampleRate, ten codes a frame, the last frame's sound filled up with silence.
func (v *Voice) Codes(ctx context.Context, samples []float32) ([]int32, error) {
	latent, err := v.latent(ctx, samples)
	if err != nil {
		return nil, err
	}
	width := v.frames.width
	codes := make([]int32, len(latent)/width*codebooks)
	for frame := range len(latent) / width {
		left := latent[frame*width:][:width]
		for book := range v.into {
			// The entry nearest by its direction, every entry being of one length; what it stands for is taken off, and the
			// next codebook hears the rest.
			heard := v.into[book].run(left, nil)
			code, best, size := 0, float32(math.Inf(-1)), len(heard)
			for at := range len(v.entries[book]) / size {
				var near float32
				for i, value := range v.entries[book][at*size:][:size] {
					near += value * heard[i]
				}
				if near > best {
					code, best = at, near
				}
			}
			for i, value := range v.books[book][code*width:][:width] {
				left[i] -= value
			}
			codes[frame*codebooks+book] = int32(code)
		}
	}
	return codes, nil
}

// latent is a recording's frames before they are coded, a row each.
func (v *Voice) latent(ctx context.Context, samples []float32) ([]float32, error) {
	frames := (len(samples) + frameSamples - 1) / frameSamples
	samples = append(samples[:len(samples):len(samples)], make([]float32, frames*frameSamples-len(samples))...)
	width := v.frames.width
	var ticks []float32
	var past pasts
	for from := 0; from < frames; from += piece {
		if err := context.Cause(ctx); err != nil {
			return nil, err
		}
		past.next = 0
		x := past.run(&v.entry, samples[from*frameSamples:min(from+piece, frames)*frameSamples])
		for i := range v.stages {
			s := &v.stages[i]
			s.add(x, &past)
			s.open.apply(x)
			x = past.run(&s.narrow, x)
		}
		ticks = append(ticks, planar(x, len(x)/width)...)
	}
	v.hearing.attend(ticks)
	x := planar(ticks, width)
	v.close.apply(x)
	var whole pasts
	x = whole.run(&v.last, x)
	for i := range v.halvings {
		h := &v.halvings[i]
		x = whole.run(&h.narrow, x)
		h.add(x, &whole)
	}
	rows := planar(x, len(x)/width)
	v.frames.attend(rows)
	return rows, nil
}
