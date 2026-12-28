package mediacapability

import (
	"context"
	"fmt"
	"math"
	"slices"

	"overgo/internal/audiodsp"
	"overgo/internal/checked"
	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipecontract"
)

// VocalEstimate is one offline evaluation. Bands are [frame, band, hidden],
// Mask is [frame, frequency, channel, real/imaginary] and Samples is the
// aligned mono candidate for a supplied Studio Stem or speaker guide.
type VocalEstimate struct {
	Bands, Mask, Samples []float32
}

type separator struct {
	modelrecipe.VocalProfile
	weights map[string][]float32
}

// SeparateVocal runs the pinned forward pass, with no chunk padding, fades
// or level adjustment. The input and the delivered recording stay untouched.
// Architecture reference: modeling_bs_roformer.py in the pinned release,
// SHA-256 b4b21031aaffaf84ed9d2342cf139fddfd187ef4bc8a8d82fc46f6d359108b12.
func SeparateVocal(ctx context.Context, dir string, mix media.DecodedAudio) (VocalEstimate, error) {
	const rate = modelrecipe.VocalRate
	if err := ctx.Err(); err != nil {
		return VocalEstimate{}, err
	}
	if mix.Format.SampleRate != rate || mix.Format.Channels != 2 || len(mix.Samples)%2 != 0 || len(mix.Samples) == 0 || len(mix.Samples)/2 > modelrecipe.VocalWindow || !checked.AllFinite32(mix.Samples) {
		return VocalEstimate{}, fmt.Errorf("vocal guide: need finite stereo audio at %d Hz up to %d samples per channel", rate, modelrecipe.VocalWindow)
	}
	p, weights, err := modelrecipe.ReadVocalModel(ctx, dir)
	if err != nil {
		return VocalEstimate{}, err
	}
	m := separator{p, weights}
	n := len(mix.Samples) / p.Channels
	frames := n/p.Hop + 1
	stride := (p.FFT/2 + 1) * p.Channels * 2
	// The frontend observer supplies the linear spectrum before the mel
	// transform. A single unused feature keeps the filter bank minimal.
	frontend, err := audiodsp.NewFrontend(audiodsp.FrontendConfig{
		SampleRate: rate, FFTLength: p.FFT, FrameSpan: p.FFT,
		Geometry: recipecontract.AudioFrameGeometry{WindowSamples: uint64(p.Window), HopSamples: uint64(p.Hop), FeatureBins: 1},
		Window:   "periodic-hann", Padding: "reflect", PadLeft: p.FFT / 2, PadRight: p.FFT / 2,
		Mel: audiodsp.MelConfig{Scale: "htk", MaxFrequency: rate / 2},
		Log: audiodsp.LogConfig{Base: "natural", GuardMode: "add", Guard: 1, Scale: 1},
	}, math.MaxInt)
	if err != nil {
		return VocalEstimate{}, err
	}
	spectrum := make([]float32, frames*stride)
	var workspace audiodsp.Workspace
	var channels [2][]float32
	for c := range channels {
		channels[c] = make([]float32, n)
		for i := range n {
			channels[c][i] = mix.Samples[i*p.Channels+c]
		}
		_, _, err := frontend.Process(ctx, [][]float32{channels[c]}, rate, &workspace, audiodsp.ProcessOptions{Observe: func(f audiodsp.FrameTrace) error {
			for k, re := range f.Real {
				j := f.Frame*stride + (k*p.Channels+c)*2
				spectrum[j], spectrum[j+1] = float32(re), float32(f.Imaginary[k])
			}
			return nil
		}})
		if err != nil {
			return VocalEstimate{}, err
		}
	}
	out := VocalEstimate{Bands: m.split(spectrum, frames, stride)}
	out.Mask, err = m.mask(ctx, out.Bands, frames, stride)
	if err != nil {
		return VocalEstimate{}, err
	}
	out.Samples = make([]float32, n)
	for c, x := range channels {
		voice, err := frontend.ReconstructEdited(ctx, [][]float32{x}, rate, &workspace, func(frame int, bins []complex128) error {
			for k := range bins {
				j := frame*stride + (k*p.Channels+c)*2
				bins[k] *= complex(float64(out.Mask[j]), float64(out.Mask[j+1]))
			}
			return nil
		})
		if err != nil {
			return VocalEstimate{}, err
		}
		for i, v := range voice {
			out.Samples[i] += v / float32(p.Channels)
		}
	}
	return out, nil
}

func (m separator) split(spectrum []float32, frames, stride int) []float32 {
	features := make([]float32, frames*len(m.Bands)*m.Width)
	rows := make([]float32, frames*slices.Max(m.Bands)*m.Channels*2)
	start := 0
	for b, bins := range m.Bands {
		d := bins * m.Channels * 2
		key := fmt.Sprintf("model.band_split.to_features.%d.", b)
		for t := range frames {
			i := t*stride + start
			copy(rows[t*d:], spectrum[i:i+d])
		}
		hostmath.RMSNormInto(rows, rows, m.weights[key+"0.weight"], frames, d, m.Epsilon)
		hostmath.LinearF64BiasFirstStrided(features, rows, m.weights[key+"1.weight"], m.weights[key+"1.bias"], frames, d, m.Width, len(m.Bands)*m.Width, b*m.Width)
		start += d
	}
	return features
}

// Only the lower-right register square is learned. The remaining extra
// rows and columns start at zero, participate in attention and get no RoPE.
func (m separator) mask(ctx context.Context, features []float32, frames, stride int) ([]float32, error) {
	w, r, d := m.weights, m.Registers, m.Width
	times, freqs := frames+r, len(m.Bands)+r
	rows := times * freqs
	x, y := make([]float32, rows*d), make([]float32, rows*d)
	for t := range frames {
		copy(x[t*freqs*d:], features[t*len(m.Bands)*d:(t+1)*len(m.Bands)*d])
	}
	for t := range r {
		copy(x[((t+frames)*freqs+len(m.Bands))*d:], w["model.register_tokens"][t*r*d:(t+1)*r*d])
	}
	inv := make([]float64, len(w["model.rotary_emb.inv_freq"]))
	for i, v := range w["model.rotary_emb.inv_freq"] {
		inv[i] = float64(v)
	}
	norm := make([]float32, len(x))
	gate, up := make([]float32, rows*m.Hidden), make([]float32, rows*m.Hidden)
	for layer := range m.Depth {
		for axis, seq := range []int{times, freqs} {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			// Transpose [sequence, batch, width] for each axis.
			batches := rows / seq
			for i := range rows {
				j := (i%batches)*seq + i/batches
				copy(y[j*d:], x[i*d:(i+1)*d])
			}
			x, y = y, x
			key := fmt.Sprintf("model.layers.%d.%d.layers.0.", layer, axis)
			hostmath.RMSNormInto(norm, x, w[key+"input_layernorm.weight"], rows, d, m.Epsilon)
			m.attention(y, norm, gate, up, inv, key+"self_attn.", batches, seq)
			for i := range x {
				x[i] += y[i]
			}
			hostmath.RMSNormInto(norm, x, w[key+"post_attention_layernorm.weight"], rows, d, m.Epsilon)
			hostmath.Linear(gate, norm, w[key+"mlp.gate_proj.weight"], rows, d, m.Hidden)
			hostmath.Linear(up, norm, w[key+"mlp.up_proj.weight"], rows, d, m.Hidden)
			hostmath.GELUErfInPlace(gate)
			for i := range gate {
				gate[i] *= up[i]
			}
			hostmath.Linear(y, gate, w[key+"mlp.down_proj.weight"], rows, m.Hidden, d)
			for i := range x {
				x[i] += y[i]
			}
		}
	}
	mask := make([]float32, frames*stride)
	start := 0
	for b, bins := range m.Bands {
		width := bins * m.Channels * 2
		for t := range frames {
			i := (t*freqs + b) * d
			copy(norm[t*d:], x[i:i+d])
		}
		hostmath.RMSNormInto(norm, norm, w["model.final_norm.weight"], frames, d, m.Epsilon)
		key := fmt.Sprintf("mask_estimators.%d.to_freq_mlps.%d.", m.Stems-1, b)
		hostmath.LinearF64BiasFirstStrided(mask, norm, w[key+"weight"], w[key+"bias"], frames, d, width, stride, start)
		start += width
	}
	return mask, ctx.Err()
}

func (m separator) attention(dst, x, qkv, attn []float32, inv []float64, key string, batches, seq int) {
	d, head := m.Width, m.Width/m.Heads
	kv, rows := head*m.KVHeads, batches*seq
	// Reuse the two larger MLP slabs for all attention projections.
	q, k, v := qkv[:rows*d], qkv[rows*d:rows*(d+kv)], qkv[rows*(d+kv):rows*(d+2*kv)]
	hostmath.Linear(q, x, m.weights[key+"q_proj.weight"], rows, d, d)
	hostmath.Linear(k, x, m.weights[key+"k_proj.weight"], rows, d, kv)
	hostmath.Linear(v, x, m.weights[key+"v_proj.weight"], rows, d, kv)
	hostmath.ParallelRangeF64(batches, 2*seq*seq*d, func(first, last int) {
		for batch := first; batch < last; batch++ {
			start, end := batch*seq, (batch+1)*seq
			for pos := range seq - m.Registers {
				i := start + pos
				for _, row := range [][]float32{q[i*d : (i+1)*d], k[i*kv : (i+1)*kv]} {
					for len(row) > 0 {
						hostmath.ApplyRotaryHalf(row[:head], inv, pos)
						row = row[head:]
					}
				}
			}
			hostmath.ScaledMaskedBidirectionalAttention(attn[start*d:end*d], q[start*d:end*d], k[start*kv:end*kv], v[start*kv:end*kv], seq, seq, m.Heads, m.KVHeads, head, 1/math.Sqrt(float64(head)), nil)
		}
	})
	hostmath.Linear(dst, attn, m.weights[key+"o_proj.weight"], rows, d, d)
}
