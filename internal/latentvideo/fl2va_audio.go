package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/recipecontract"
	"overgo/internal/safetensors"
)

// stable-diffusion.cpp 532d2c15, pipeline/video.cpp and
// model/vae/minimax_h3_audio_vae.hpp. Each latent tick expands by
// 5 * 5 * 2^5 samples in BigVGAN. Left and right share all the weights.
const (
	audioRate     = 32000
	audioHop      = 800
	audioStreams  = 2
	audioChannels = 32
)

func audioTicks(frames, fps int) int {
	return (frames*(audioRate/audioHop) + fps/2) / fps
}

// audioDecoder reads one layer at a time for both streams, in either
// direction of the codec. Its activations are [stream, channel, time] so no
// padding can mix the two channels.
type audioDecoder struct {
	streams    int // independent input planes, always stereo on decode
	ctx        context.Context
	source     *safetensors.Source
	err        error
	activation []float32            // borrowed until the following convolution consumes it
	weights    map[string][]float32 // immutable codec parameters, reusable while the fileset is pinned
}

func (d *audioDecoder) read(name string, shape ...uint64) []float32 {
	if d.err != nil {
		return nil
	}
	if d.err = context.Cause(d.ctx); d.err != nil {
		return nil
	}
	t := d.source.Tensors[name]
	if t.DType != "F32" || !slices.Equal(t.Shape, shape) {
		d.err = fmt.Errorf("FL2VA: expected %s F32%v, got %s%v", name, shape, t.DType, t.Shape)
		return nil
	}
	if cached := d.weights[name]; cached != nil {
		return cached
	}
	values, err := safetensors.ReadF32(t)
	if err != nil {
		d.err = fmt.Errorf("FL2VA: read %s: %w", name, err)
		return nil
	}
	if d.weights != nil {
		d.weights[name] = values
	}
	return values
}

// conv accumulates each tap directly into the planar output in checkpoint
// order. Clipping each shifted row supplies symmetric zero padding.
func (d *audioDecoder) conv(x []float32, name string, in, out, kernel, dilation int) []float32 {
	w := d.read(name+".weight", uint64(out), uint64(in), uint64(kernel))
	var b []float32
	if out != 1 { // BigVGAN's final mono projection has no bias.
		b = d.read(name+".bias", uint64(out))
	}
	if d.err != nil {
		return nil
	}
	n := len(x) / (d.streams * in)
	// All taps overlap in the middle. Accumulate those together, still
	// in checkpoint order. Only the two margins need clipped rows.
	margin := kernel / 2 * dilation
	offsets := make([]int, in*kernel)
	for j := range offsets {
		offsets[j] = j/kernel*n + margin + (j%kernel-kernel/2)*dilation
	}
	y := make([]float32, d.streams*out*n)
	hostmath.ParallelRangeF64(d.streams*out, n*in*kernel, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			dst := y[row*n:][:n]
			weights := w[row%out*in*kernel:][:in*kernel]
			signal := x[row/out*in*n:][:in*n]
			if n > 2*margin {
				hostmath.AccumulateTaps(dst[margin:n-margin], signal, offsets, weights)
				if margin != 0 {
					audioMargin(dst, signal, weights, kernel, dilation, 0, margin)
					audioMargin(dst, signal, weights, kernel, dilation, n-margin, n)
				}
			} else {
				audioMargin(dst, signal, weights, kernel, dilation, 0, n)
			}
			if b != nil {
				bias := b[row%out]
				for i := range dst {
					dst[i] += bias
				}
			}
		}
	})
	return y
}

func audioMargin(dst, signal, weights []float32, kernel, dilation, lo, hi int) {
	n := len(dst)
	for j, weight := range weights {
		offset := (j%kernel - kernel/2) * dilation
		start, end := max(lo, -offset), min(hi, n-offset)
		if start < end {
			base := j/kernel*n + offset
			hostmath.AccumulateScaled(dst[start:end], signal[base+start:base+end], weight)
		}
	}
}

// up trims both sides of a transposed convolution. A zero input tick
// retains the right overlap that the causal codec would discard.
func (d *audioDecoder) up(x []float32, stage, channels, stride, kernel int) []float32 {
	name := fmt.Sprintf("decoder.ups.%d.0", stage)
	out := channels / 2
	w := d.read(name+".weight", uint64(channels), uint64(out), uint64(kernel))
	b := d.read(name+".bias", uint64(out))
	if d.err != nil {
		return nil
	}
	n := len(x) / (audioStreams * channels)
	pad := (kernel - stride) / 2
	padded := make([]float32, channels*(n+1))
	y := make([]float32, audioStreams*out*n*stride)
	for stream := range audioStreams {
		for c := range channels {
			copy(padded[c*(n+1):], x[(stream*channels+c)*n:][:n])
		}
		raw := hostmath.ConvTranspose1dSuffix(padded, channels, n+1, w, b, out, kernel, stride, 1, pad)
		for c := range out {
			copy(y[(stream*out+c)*n*stride:][:n*stride], raw[c*((n+1)*stride-pad):])
		}
	}
	return y
}

// snake applies LTXV::Activation1D (ltx_audio_vae.hpp at 532d2c15).
// The 12-tap interpolator and decimator replicate edges independently.
// Folding the crop into the tap index leaves five samples of left padding.
func (d *audioDecoder) snake(x []float32, name string, channels int) []float32 {
	alpha := d.read(name+".act.alpha", uint64(channels))
	beta := d.read(name+".act.beta", uint64(channels))
	up := d.read(name+".upsample.filter", 1, 1, 12)
	down := d.read(name+".downsample.lowpass.filter", 1, 1, 12)
	if d.err != nil {
		return nil
	}
	d.activation = slices.Grow(d.activation[:0], len(x))[:len(x)]
	y := d.activation
	n := len(x) / (channels * audioStreams)
	hostmath.ParallelRangeF64(channels*audioStreams, n*(len(up)+len(down)), func(lo, hi int) {
		high := make([]float32, 2*n)
		for row := lo; row < hi; row++ {
			a := float32(math.Exp(float64(alpha[row%channels])))
			b := float32(math.Exp(float64(beta[row%channels]))) + 1e-9
			signal := x[row*n:][:n]
			for i := range high {
				var v float32
				for k := (i + 5) % 2; k < len(up); k += 2 {
					v += signal[min(n-1, max(0, (i+5-k)/2))] * up[k]
				}
				v *= 2
				s := float32(math.Sin(float64(v * a)))
				high[i] = v + s*s/b
			}
			for t := range n {
				var v float32
				for k, weight := range down {
					v += high[min(len(high)-1, max(0, 2*t+k-5))] * weight
				}
				y[row*n+t] = v
			}
		}
	})
	return y
}

var audioStrides = [...]int{5, 5, 2, 2, 2, 2, 2}

func (d *audioDecoder) bigVGAN(z []float32) []float32 {
	x := d.conv(z, "dec_in_proj", audioChannels, 2048, 1, 1)
	x = d.conv(x, "decoder.conv_pre", 2048, 1024, 7, 1)
	channels := 1024
	for stage, stride := range audioStrides {
		kernel := []int{9, 9, 4, 4, 4, 4, 4}[stage]
		x = d.up(x, stage, channels, stride, kernel)
		channels /= 2
		var sum []float32
		for j, size := range []int{3, 7, 11} {
			block := fmt.Sprintf("decoder.resblocks.%d.", stage*3+j)
			h := x
			for i, dilation := range []int{1, 3, 5} {
				r := d.snake(h, fmt.Sprintf("%sactivations.%d", block, i*2), channels)
				r = d.conv(r, fmt.Sprintf("%sconvs1.%d", block, i), channels, channels, size, dilation)
				r = d.snake(r, fmt.Sprintf("%sactivations.%d", block, i*2+1), channels)
				r = d.conv(r, fmt.Sprintf("%sconvs2.%d", block, i), channels, channels, size, 1)
				if d.err != nil {
					return nil
				}
				for k := range r {
					r[k] += h[k]
				}
				h = r
			}
			if sum == nil {
				sum = h
			} else {
				for i := range sum {
					sum[i] += h[i]
				}
			}
		}
		for i := range sum {
			sum[i] *= 1.0 / 3
		}
		x = sum
	}
	return d.conv(d.snake(x, "decoder.activation_post", channels), "decoder.conv_post", channels, 1, 7, 1)
}

// decodeAudio turns the unpacked H3 [32, stereo, tick] latent into
// interleaved PCM. The final partial tick is trimmed to the video clock.
func (o FL2VAOutput) decodeAudio(ctx context.Context, latent []float32, frames, fps int) (audio media.DecodedAudio, err error) {
	ticks := audioTicks(frames, fps)
	if ticks <= 0 || len(latent) != ticks*audioChannels*audioStreams || !checked.AllFinite32(latent) {
		return audio, errors.New("FL2VA: expected finite stereo audio latents on the video clock")
	}
	if err := context.Cause(ctx); err != nil {
		return audio, err
	}
	source, err := safetensors.OpenFile(o.audioPath)
	if err != nil {
		return audio, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	matched, err := o.audioCheck.Matches(source, o.audioID.Digest())
	if err != nil {
		return audio, err
	}
	if !matched {
		return audio, errors.New("FL2VA: audio VAE differs from bound weights")
	}
	d := audioDecoder{ctx: ctx, source: source, streams: audioStreams}
	mean, std := d.read("latents_mean", audioChannels), d.read("latents_std", audioChannels)
	if err := errors.Join(d.err, media.ValidateChannelMoments(mean, std, audioChannels)); err != nil {
		return audio, err
	}
	z := make([]float32, len(latent))
	for c := range audioChannels {
		for stream := range audioStreams {
			for i, value := range latent[(c*audioStreams+stream)*ticks:][:ticks] {
				z[(stream*audioChannels+c)*ticks+i] = value*std[c] + mean[c]
			}
		}
	}
	wave := d.bigVGAN(z)
	if d.err != nil {
		return audio, d.err
	}
	if !checked.AllFinite32(wave) {
		return audio, errors.New("FL2VA: non-finite waveform")
	}
	samples := frames * audioRate / fps
	n := min(ticks*audioHop, samples)
	audio.Format = recipecontract.AudioFormat{SampleRate: audioRate, Channels: audioStreams, Encoding: "pcm-f32le"}
	audio.Samples = make([]float32, samples*audioStreams)
	for i := range n {
		for stream := range audioStreams {
			audio.Samples[i*audioStreams+stream] = min(1, max(-1, wave[stream*ticks*audioHop+i]))
		}
	}
	// A nearest-tick draw can end up to half a tick short. Reflect
	// only this fraction of the last tick with a common stereo fade
	// to zero. No decoded sample is retimed or overwritten.
	for i := n; i < samples; i++ {
		gain := float32(samples-1-i) / float32(samples-n)
		for stream := range audioStreams {
			audio.Samples[i*audioStreams+stream] = audio.Samples[(2*n-1-i)*audioStreams+stream] * gain
		}
	}
	return audio, nil
}

// ComfyUI 892d255e7 comfy/ldm/minimax/audio_vae.py: the DAC encoder widens 64 channels to 2048 over five blocks of
// three dilated residual units and one strided convolution, and AttnProjection reads its 2048-wide ticks through
// eight causal heads down to the 32 latent channels.
const (
	audioEncoderWidth = 64
	audioEncoderTaps  = 7
	audioEncoderLast  = 3 // taps of the convolution after the last block
	audioLatentWidth  = 2048
	audioHeads        = 8
	audioNormEpsilon  = 1e-5 // torch's LayerNorm default
	audioSnakeEpsilon = 1e-9
)

var (
	audioEncoderStrides   = [...]int{2, 4, 4, 5, 5}
	audioEncoderDilations = [...]int{1, 3, 9}
)

// snake1 is the encoder's Snake1d, x + sin^2(alpha x) / alpha with one alpha for each channel and no resampling.
func (d *audioDecoder) snake1(x []float32, name string, channels int) []float32 {
	alpha := d.read(name+".alpha", 1, uint64(channels), 1)
	if d.err != nil {
		return nil
	}
	d.activation = slices.Grow(d.activation[:0], len(x))[:len(x)]
	y := d.activation
	n := len(x) / (channels * d.streams)
	hostmath.ParallelRangeF64(channels*d.streams, n, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			a := alpha[row%channels]
			inverse := 1 / (a + audioSnakeEpsilon)
			for i, v := range x[row*n:][:n] {
				s := float32(math.Sin(float64(v * a)))
				y[row*n+i] = s*s*inverse + v
			}
		}
	})
	return y
}

// down is an encoder block's strided convolution: two strides of taps over zero padding of half a stride, rounded up,
// on each side, which doubles the channels.
func (d *audioDecoder) down(x []float32, name string, in, stride int) []float32 {
	kernel, out, pad := 2*stride, 2*in, (stride+1)/2
	w := d.read(name+".weight", uint64(out), uint64(in), uint64(kernel))
	b := d.read(name+".bias", uint64(out))
	if d.err != nil {
		return nil
	}
	n := len(x) / (d.streams * in)
	m := (n+2*pad-kernel)/stride + 1
	// Each row reads one strided time position. The checkpoint stores
	// channels first, but the sum takes taps first. Transpose the weights
	// once per layer, preserving that order and the initial bias.
	key := name + ".tap_order"
	ordered := d.weights[key]
	if ordered == nil {
		ordered = make([]float32, len(w))
		hostmath.ParallelRangeF64(out, in*kernel, func(lo, hi int) {
			for row := lo; row < hi; row++ {
				for k := range kernel {
					for c := range in {
						ordered[(row*kernel+k)*in+c] = w[(row*in+c)*kernel+k]
					}
				}
			}
		})
		if d.weights != nil {
			d.weights[key] = ordered
		}
	}
	rows := d.streams * m
	// Each adjacent pair of windows overlaps by a full stride. Transpose
	// the signal once, then copy contiguous ranges into each window.
	interleaved := make([]float32, len(x))
	hostmath.ParallelRangeF64(d.streams*n, in, func(lo, hi int) {
		for at := lo; at < hi; at++ {
			base := (at/n)*n*in + at%n
			for c := range in {
				interleaved[at*in+c] = x[base+c*n]
			}
		}
	})
	xRows := make([]float32, rows*in*kernel)
	hostmath.ParallelRangeF64(rows, in*kernel, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			first := (row%m)*stride - pad
			base := row / m * n
			src := interleaved[(base+max(0, first))*in : (base+min(n, first+kernel))*in]
			copy(xRows[(row*kernel+max(0, -first))*in:], src)
		}
	})
	projected := hostmath.LinearF64BiasFirstNew(xRows, ordered, b, rows, kernel*in, out)
	y := make([]float32, rows*out)
	hostmath.ParallelRangeF64(rows, out, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			for c, v := range projected[row*out:][:out] {
				y[(row/m*out+c)*m+row%m] = v
			}
		}
	})
	return y
}

// encoder turns [stream, 1, sample] into [stream, 2048, tick].
func (d *audioDecoder) encoder(wave []float32) []float32 {
	channels := audioEncoderWidth
	x := d.conv(wave, "encoder.block.0", 1, channels, audioEncoderTaps, 1)
	for i, stride := range audioEncoderStrides {
		block := fmt.Sprintf("encoder.block.%d.block.", i+1)
		for j, dilation := range audioEncoderDilations {
			unit := fmt.Sprintf("%s%d.block.", block, j)
			r := d.conv(d.snake1(x, unit+"0", channels), unit+"1", channels, channels, audioEncoderTaps, dilation)
			r = d.conv(d.snake1(r, unit+"2", channels), unit+"3", channels, channels, 1, 1)
			if d.err != nil {
				return nil
			}
			for k := range r {
				r[k] += x[k]
			}
			x = r
		}
		x = d.down(d.snake1(x, fmt.Sprintf("%s%d", block, len(audioEncoderDilations)), channels), fmt.Sprintf("%s%d", block, len(audioEncoderDilations)+1), channels, stride)
		channels *= 2
	}
	last := len(audioEncoderStrides) + 1
	return d.conv(d.snake1(x, fmt.Sprintf("encoder.block.%d", last), channels), fmt.Sprintf("encoder.block.%d", last+1), channels, channels, audioEncoderLast, 1)
}

// posterior is AttnProjection and mean_proj over each stream's ticks: [stream, 2048, tick] in, one row of the 32
// unnormalized latent channels for each stream's tick out. A tick attends to itself and the ticks before it, the
// heads are averaged and their 256 channels pooled in eights.
func (d *audioDecoder) posterior(x []float32, ticks int) []float32 {
	const wide, narrow, head = audioLatentWidth, audioChannels, audioLatentWidth / audioHeads
	rows := d.streams * ticks
	norm := func(x []float32, name string, width int) []float32 {
		weight, bias := d.read(name+".weight", uint64(width)), d.read(name+".bias", uint64(width))
		y := make([]float32, len(x))
		if d.err != nil {
			return y
		}
		hostmath.LayerNormInto(y, x, weight, bias, len(x)/width, width, audioNormEpsilon)
		return y
	}
	linear := func(x []float32, name string, in, out int, shape ...uint64) []float32 {
		weight, bias := d.read(name+".weight", append([]uint64{uint64(out), uint64(in)}, shape...)...), d.read(name+".bias", uint64(out))
		if d.err != nil {
			return make([]float32, len(x)/in*out)
		}
		return hostmath.LinearF64New(x, weight, bias, len(x)/in, in, out)
	}
	tokens := make([]float32, rows*wide)
	for stream := range d.streams {
		for c := range wide {
			for t, v := range x[(stream*wide+c)*ticks:][:ticks] {
				tokens[(stream*ticks+t)*wide+c] = v
			}
		}
	}
	y := linear(norm(tokens, "pre_block.norm3", wide), "pre_block.proj", wide, narrow)
	weight := d.read("pre_block.attn.qkv.weight", 3*wide, wide)
	bias := slices.Concat(d.read("pre_block.attn.q_bias", wide), d.read("pre_block.attn.zero_k_bias", wide), d.read("pre_block.attn.v_bias", wide))
	if d.err != nil {
		return nil
	}
	qkv := hostmath.LinearF64New(norm(tokens, "pre_block.norm1", wide), weight, bias, rows, wide, 3*wide)
	q, k, v, mixed := make([]float32, ticks*wide), make([]float32, ticks*wide), make([]float32, ticks*wide), make([]float32, ticks*wide)
	pooled := make([]float32, rows*narrow)
	scale := float32(1 / math.Sqrt(head))
	for stream := range d.streams {
		for t := range ticks {
			row := qkv[(stream*ticks+t)*3*wide:][:3*wide]
			for i, value := range row[:wide] {
				q[t*wide+i] = value * scale
			}
			copy(k[t*wide:], row[wide:2*wide])
			copy(v[t*wide:], row[2*wide:])
		}
		hostmath.CausalAttention(mixed, q, k, v, ticks, audioHeads, audioHeads, head)
		for t := range ticks {
			for i, value := range mixed[t*wide:][:wide] {
				pooled[(stream*ticks+t)*narrow+i%head*narrow/head] += value / (audioHeads * head / narrow)
			}
		}
	}
	for i, value := range linear(pooled, "pre_block.attn.proj", narrow, narrow) {
		y[i] += value
	}
	hidden := norm(norm(y, "pre_block.norm2", narrow), "pre_block.mlp.norm", narrow)
	gate, pass := linear(hidden, "pre_block.mlp.w0", narrow, 2*narrow), linear(hidden, "pre_block.mlp.w1", narrow, 2*narrow)
	hostmath.GELUTanhInPlace(gate)
	for i := range gate {
		gate[i] *= pass[i]
	}
	for i, value := range linear(gate, "pre_block.mlp.w2", 2*narrow, narrow) {
		y[i] += value
	}
	return linear(y, "mean_proj", narrow, narrow, 1)
}

// EncodeRef2VAAudio turns one reference waveform into the latent the Ref2VA transformer pins and its shape, planar
// [32, stereo, tick], with the audio VAE at path. It follows ComfyUI's audio_vae.encode: a mono reference feeds both streams,
// channels past the second are dropped, samples short of a whole tick are cut evenly from both ends, and the posterior
// mean is normalized with nothing drawn. ComfyUI resamples other rates; this refuses them.
func EncodeRef2VAAudio(ctx context.Context, path string, audio media.DecodedAudio) (_ []float32, _ []int, err error) {
	channels := int(audio.Format.Channels)
	if audio.Format.SampleRate != audioRate || channels == 0 || len(audio.Samples)%channels != 0 || !checked.AllFinite32(audio.Samples) {
		return nil, nil, fmt.Errorf("Ref2VA: expected a finite %d Hz reference waveform", audioRate)
	}
	samples := len(audio.Samples) / channels
	ticks := samples / audioHop
	if ticks == 0 {
		return nil, nil, errors.New("Ref2VA: the reference waveform is shorter than one audio tick")
	}
	streams := min(channels, audioStreams)
	wave := make([]float32, streams*ticks*audioHop)
	for stream := range streams {
		for i := range ticks * audioHop {
			wave[stream*ticks*audioHop+i] = audio.Samples[(samples%audioHop/2+i)*channels+stream]
		}
	}
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, nil, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	d := audioDecoder{ctx: ctx, source: source, streams: streams}
	latent, err := d.encode(d.encoder(wave), ticks)
	if err != nil {
		return nil, nil, err
	}
	return latent, []int{audioChannels, audioStreams, ticks}, nil
}

// encode returns the last keep ticks of the normalized posterior mode,
// planar [channel,stream,tick]. Earlier ticks condition the encoder only.
func (d *audioDecoder) encode(features []float32, keep int) ([]float32, error) {
	if d.err != nil {
		return nil, d.err
	}
	ticks := len(features) / (d.streams * audioLatentWidth)
	mean, std := d.read("latents_mean", audioChannels), d.read("latents_std", audioChannels)
	if err := errors.Join(d.err, media.ValidateChannelMoments(mean, std, audioChannels)); err != nil {
		return nil, err
	}
	z := d.posterior(features, ticks)
	if d.err != nil {
		return nil, d.err
	}
	latent := make([]float32, audioChannels*audioStreams*keep)
	// Both ears use identical weights and never mix. Duplicate mono here,
	// after the expensive convolutions and attention.
	for stream := range audioStreams {
		input := min(stream, d.streams-1)
		for i := range keep {
			row := (input+1)*ticks - keep + i
			for c := range audioChannels {
				latent[(c*audioStreams+stream)*keep+i] = (z[row*audioChannels+c] - mean[c]) / std[c]
			}
		}
	}
	if !checked.AllFinite32(latent) {
		return nil, errors.New("Ref2VA: nonfinite reference audio latent")
	}
	return latent, nil
}

// performanceGrid rounds once from sample count to displayed frames and then up to the
// decoder grid. The original recording remains the only clock. The AAC encoder supports
// 7350 through 96000 Hz.
func performanceGrid(source media.DecodedAudio) (visible, padded int, err error) {
	rate, channels := int(source.Format.SampleRate), int(source.Format.Channels)
	if rate < 7350 || rate > 96000 || channels < 1 || channels > audioStreams || len(source.Samples) == 0 || len(source.Samples)%channels != 0 || !checked.AllFinite32(source.Samples) {
		return 0, 0, errors.New("Ref2VA: expected a finite, nonempty mono or stereo performance at 7350 to 96000 Hz")
	}
	visible, padded = performanceFrames(len(source.Samples)/channels, rate)
	return visible, padded, nil
}

func performanceFrames(samples, rate int) (visible, padded int) {
	visible = 1 + (samples*refFPS-1)/rate
	return visible, fl2vaOverlap + (visible-fl2vaOverlap+fl2vaKeep-1)/fl2vaKeep*fl2vaKeep
}

// encodePerformance fits the recording to the clip's 40 Hz clock. Resample channels independently
// and pad at the end so the encoder never shifts the start. Delivery uses the untouched samples.
func encodePerformance(ctx context.Context, root string, source media.DecodedAudio, frames int) ([]float32, error) {
	_, padded, err := performanceGrid(source)
	if err != nil {
		return nil, err
	}
	if frames != padded {
		return nil, errors.New("Ref2VA: use the smallest frame grid covering the performance")
	}
	rate, channels := int(source.Format.SampleRate), int(source.Format.Channels)
	count := len(source.Samples) / channels
	work := source
	work.Format.SampleRate = audioRate
	work.Samples = make([]float32, channels*audioHop*audioTicks(frames, refFPS))
	mono := make([]float32, count)
	for ch := range channels {
		for i := range count {
			mono[i] = source.Samples[i*channels+ch]
		}
		converted, err := media.ResampleTo(ctx, mono, rate, audioRate)
		if err != nil {
			return nil, err
		}
		for i, x := range converted[:min(len(converted), len(work.Samples)/channels)] {
			work.Samples[i*channels+ch] = x
		}
	}
	latent, _, err := EncodeRef2VAAudio(ctx, FL2VAAudioPath(root), work)
	return latent, err
}
