package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/artifact"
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

// audioDecoder reads one layer at a time for both streams. Its activations
// are [stream, channel, time] so no padding can mix the two channels.
type audioDecoder struct {
	ctx                context.Context
	source             *safetensors.Source
	err                error
	columns, projected []float32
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
	var values []float32
	values, d.err = safetensors.ReadF32(t)
	return values
}

// conv unfolds a symmetrically zero-padded, dilated convolution into the
// same [input channel, tap] order as the checkpoint's output rows.
func (d *audioDecoder) conv(x []float32, name string, in, out, kernel, dilation int) []float32 {
	w := d.read(name+".weight", uint64(out), uint64(in), uint64(kernel))
	var b []float32
	if out != 1 { // BigVGAN's final mono projection has no bias.
		b = d.read(name+".bias", uint64(out))
	}
	if d.err != nil {
		return nil
	}
	n := len(x) / (audioStreams * in)
	width := in * kernel
	d.columns = slices.Grow(d.columns[:0], audioStreams*n*width)[:audioStreams*n*width]
	d.projected = slices.Grow(d.projected[:0], audioStreams*n*out)[:audioStreams*n*out]
	for stream := range audioStreams {
		for t := range n {
			row := d.columns[(stream*n+t)*width:][:width]
			for c := range in {
				channel := x[(stream*in+c)*n:][:n]
				for k := range kernel {
					i := t + (k-kernel/2)*dilation
					var value float32
					if i >= 0 && i < n {
						value = channel[i]
					}
					row[c*kernel+k] = value
				}
			}
		}
	}
	hostmath.LinearBias(d.projected, d.columns, w, b, audioStreams*n, width, out)
	y := make([]float32, len(d.projected))
	for stream := range audioStreams {
		for t := range n {
			for c, value := range d.projected[(stream*n+t)*out:][:out] {
				y[(stream*out+c)*n+t] = value
			}
		}
	}
	return y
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
	y := make([]float32, len(x))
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
func decodeAudio(ctx context.Context, path string, expected artifact.ID, latent []float32, frames, fps int) (audio media.DecodedAudio, err error) {
	ticks := audioTicks(frames, fps)
	if ticks <= 0 || len(latent) != ticks*audioChannels*audioStreams || !checked.AllFinite32(latent) {
		return audio, errors.New("FL2VA: expected finite stereo audio latents on the video clock")
	}
	if err := context.Cause(ctx); err != nil {
		return audio, err
	}
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return audio, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	shards, err := source.ShardDigests()
	if err != nil {
		return audio, err
	}
	if len(shards) != 1 || shards[0].Digest != expected.Digest() {
		return audio, errors.New("FL2VA: audio VAE differs from bound weights")
	}
	d := audioDecoder{ctx: ctx, source: source}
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
	n := min(ticks*audioHop, frames*audioRate/fps)
	audio.Format = recipecontract.AudioFormat{SampleRate: audioRate, Channels: audioStreams, Encoding: "pcm-f32le"}
	audio.Samples = make([]float32, n*audioStreams)
	for i := range n {
		for stream := range audioStreams {
			audio.Samples[i*audioStreams+stream] = min(1, max(-1, wave[stream*ticks*audioHop+i]))
		}
	}
	return audio, nil
}
