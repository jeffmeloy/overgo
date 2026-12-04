package latentimage

import (
	"context"
	"errors"
	"fmt"
	"math"

	"overgo/internal/checked"
	"overgo/internal/graphruntime"
	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// Denoiser: a compiled, weight-resident Krea2 transformer (host test oracle).
type Denoiser struct {
	T           TransformerSpec
	Eps         float64
	Timestep    media.SinusoidalProgram
	store       map[string][]float32
	WeightBytes int64
}

func (d *Denoiser) w(name string) []float32 { return d.store[name] }

func dense(x []float64, weight, bias []float32, rows, inDim, outDim int) []float64 {
	return hostmath.LinearFloat64(x, weight, bias, rows, inDim, outDim)
}

func rmsNormZeroCentered(x []float64, weight []float32, rows, d int, eps float64) []float64 {
	out := append([]float64(nil), x...)
	hostmath.ZeroCenteredRMSNormF64InPlace(out, weight, rows, d, eps)
	return out
}

func geluTanh(v float64) float64 {
	return 0.5 * v * (1.0 + math.Tanh(0.7978845608028654*(v+0.044715*v*v*v)))
}

func siluF64(v float64) float64 { return v / (1.0 + math.Exp(-v)) }

func sigmoidF64(v float64) float64 { return 1.0 / (1.0 + math.Exp(-v)) }

func axisRotaryGridTableF64(textRows, gridHeight, gridWidth, headWidth int, spans [3]int, base float64) (cosine, sine []float64) {
	rows := textRows + gridHeight*gridWidth
	cosine = make([]float64, rows*headWidth)
	sine = make([]float64, rows*headWidth)
	for row := range rows {
		var position [3]float64
		if row >= textRows {
			gridIndex := row - textRows
			position = [3]float64{0, float64(gridIndex / gridWidth), float64(gridIndex % gridWidth)}
		}
		offset := 0
		for axis, span := range spans {
			for pair := range span / 2 {
				frequency := math.Pow(base, -float64(2*pair)/float64(span))
				angle := position[axis] * frequency
				cosValue, sinValue := math.Cos(angle), math.Sin(angle)
				first := row*headWidth + offset + 2*pair
				cosine[first], cosine[first+1] = cosValue, cosValue
				sine[first], sine[first+1] = sinValue, sinValue
			}
			offset += span
		}
	}
	return cosine, sine
}

func applyRotaryInterleavedF64(vector, cosine, sine []float64) {
	for pair := range len(vector) / 2 {
		first, second := 2*pair, 2*pair+1
		x0, x1 := vector[first], vector[second]
		vector[first] = x0*cosine[first] - x1*sine[first]
		vector[second] = x1*cosine[second] + x0*sine[second]
	}
}

func groupedBidirectionalAttentionF64(q, k, v []float64, rows, heads, kvHeads, headWidth int) []float64 {
	group := heads / kvHeads
	scale := 1 / math.Sqrt(float64(headWidth))
	output := make([]float64, rows*heads*headWidth)
	hostmath.ParallelRangeF64(heads, rows*rows*headWidth, func(startHead, endHead int) {
		scores := make([]float64, rows)
		for head := startHead; head < endHead; head++ {
			keyHead := head / group
			for query := range rows {
				queryVector := q[(query*heads+head)*headWidth : (query*heads+head+1)*headWidth]
				maximum := math.Inf(-1)
				for key := range rows {
					keyVector := k[(key*kvHeads+keyHead)*headWidth : (key*kvHeads+keyHead+1)*headWidth]
					var dot float64
					for dimension := range headWidth {
						dot += queryVector[dimension] * keyVector[dimension]
					}
					scores[key] = dot * scale
					maximum = max(maximum, scores[key])
				}
				var total float64
				for key := range scores {
					scores[key] = math.Exp(scores[key] - maximum)
					total += scores[key]
				}
				destination := output[(query*heads+head)*headWidth : (query*heads+head+1)*headWidth]
				for key := range rows {
					probability := scores[key] / total
					valueVector := v[(key*kvHeads+keyHead)*headWidth : (key*kvHeads+keyHead+1)*headWidth]
					for dimension := range headWidth {
						destination[dimension] += probability * valueVector[dimension]
					}
				}
			}
		}
	})
	return output
}

func (d *Denoiser) ropeTable(textSeq, gh, gw int) (cos, sin []float64) {
	return axisRotaryGridTableF64(textSeq, gh, gw, d.T.HeadDim, d.T.RopeAxes, d.T.RopeTheta)
}

func (d *Denoiser) headRMSAndRope(arr []float64, normW []float32, seq, heads, headDim int, cos, sin []float64) {
	hostmath.ZeroCenteredRMSNormF64InPlace(arr, normW, seq*heads, headDim, d.Eps)
	for r := range seq {
		for hh := range heads {
			base := (r*heads + hh) * headDim
			vec := arr[base : base+headDim]
			if cos != nil {
				applyRotaryInterleavedF64(vec, cos[r*headDim:(r+1)*headDim], sin[r*headDim:(r+1)*headDim])
			}
		}
	}
}

func (d *Denoiser) attention(prefix string, x []float64, seq, dim, heads, kvHeads, headDim int, cos, sin []float64) []float64 {
	qDim := heads * headDim
	kvDim := kvHeads * headDim
	q := dense(x, d.w(prefix+"to_q.weight"), nil, seq, dim, qDim)
	k := dense(x, d.w(prefix+"to_k.weight"), nil, seq, dim, kvDim)
	v := dense(x, d.w(prefix+"to_v.weight"), nil, seq, dim, kvDim)
	gate := dense(x, d.w(prefix+"to_gate.weight"), nil, seq, dim, dim)
	d.headRMSAndRope(q, d.w(prefix+"norm_q.weight"), seq, heads, headDim, cos, sin)
	d.headRMSAndRope(k, d.w(prefix+"norm_k.weight"), seq, kvHeads, headDim, cos, sin)

	attnOut := groupedBidirectionalAttentionF64(q, k, v, seq, heads, kvHeads, headDim)
	for idx := range attnOut {
		attnOut[idx] *= sigmoidF64(gate[idx])
	}
	return dense(attnOut, d.w(prefix+"to_out.0.weight"), nil, seq, dim, dim)
}

func (d *Denoiser) swiGLU(prefix string, x []float64, seq, dim, inter int) []float64 {
	g := dense(x, d.w(prefix+"gate.weight"), nil, seq, dim, inter)
	u := dense(x, d.w(prefix+"up.weight"), nil, seq, dim, inter)
	for i := range g {
		g[i] = siluF64(g[i]) * u[i]
	}
	return dense(g, d.w(prefix+"down.weight"), nil, seq, inter, dim)
}

func (d *Denoiser) fusionBlock(prefix string, h []float64, seq, dim int) []float64 {
	n1 := rmsNormZeroCentered(h, d.w(prefix+"norm1.weight"), seq, dim, d.Eps)
	attn := d.attention(prefix+"attn.", n1, seq, dim, d.T.TextHeads, d.T.TextKVHeads, d.T.HeadDim, nil, nil)
	for i := range h {
		h[i] += attn[i]
	}
	n2 := rmsNormZeroCentered(h, d.w(prefix+"norm2.weight"), seq, dim, d.Eps)
	ff := d.swiGLU(prefix+"ff.", n2, seq, dim, d.T.TextIntermediate)
	for i := range h {
		h[i] += ff[i]
	}
	return h
}

func (d *Denoiser) textConditioning(encoderHidden []float64, textSeq int) ([]float64, error) {
	L := d.T.TextLayers
	th := d.T.TextHidden
	if len(encoderHidden) != textSeq*L*th {
		return nil, fmt.Errorf("denoiser: encoder hidden len=%d want %d ([%d,%d,%d])", len(encoderHidden), textSeq*L*th, textSeq, L, th)
	}
	hs := append([]float64(nil), encoderHidden...)
	for tok := range textSeq {
		seqSlice := hs[tok*L*th : (tok+1)*L*th]
		for b := 0; b < d.T.LayerwiseTextBlocks; b++ {
			p := fmt.Sprintf("text_fusion.layerwise_blocks.%d.", b)
			d.fusionBlock(p, seqSlice, L, th)
		}
	}
	proj := d.w("text_fusion.projector.weight")
	fused := make([]float64, textSeq*th)
	for tok := range textSeq {
		for c := range th {
			var acc float64
			for l := range L {
				acc += float64(proj[l]) * hs[(tok*L+l)*th+c]
			}
			fused[tok*th+c] = acc
		}
	}
	for b := 0; b < d.T.RefinerTextBlocks; b++ {
		p := fmt.Sprintf("text_fusion.refiner_blocks.%d.", b)
		d.fusionBlock(p, fused, textSeq, th)
	}
	normed := rmsNormZeroCentered(fused, d.w("txt_in.norm.weight"), textSeq, th, d.Eps)
	l1 := dense(normed, d.w("txt_in.linear_1.weight"), d.w("txt_in.linear_1.bias"), textSeq, th, d.T.Hidden)
	for i := range l1 {
		l1[i] = geluTanh(l1[i])
	}
	return dense(l1, d.w("txt_in.linear_2.weight"), d.w("txt_in.linear_2.bias"), textSeq, d.T.Hidden, d.T.Hidden), nil
}

func (d *Denoiser) timestepConditioning(sigma float64) (temb, tembMod []float64, err error) {
	dim := d.T.TimestepEmbed
	emb, err := d.Timestep.Encode64(sigma)
	if err != nil {
		return nil, nil, err
	}
	rows, err := checked.Rows(emb, dim)
	if err != nil {
		return nil, nil, err
	}
	l1 := dense(emb, d.w("time_embed.linear_1.weight"), d.w("time_embed.linear_1.bias"), rows, dim, d.T.Hidden)
	for i := range l1 {
		l1[i] = geluTanh(l1[i])
	}
	temb = dense(l1, d.w("time_embed.linear_2.weight"), d.w("time_embed.linear_2.bias"), rows, d.T.Hidden, d.T.Hidden)
	modIn := make([]float64, d.T.Hidden)
	for i := range temb {
		modIn[i] = geluTanh(temb[i])
	}
	modulationWeight := d.w("time_mod_proj.weight")
	modulationWidth, err := checked.Rows(modulationWeight, d.T.Hidden)
	if err != nil {
		return nil, nil, err
	}
	tembMod = dense(modIn, modulationWeight, d.w("time_mod_proj.bias"), rows, d.T.Hidden, modulationWidth)
	return temb, tembMod, nil
}

func (d *Denoiser) Forward(latentPatches, encoderHidden []float64, sigma float64, textSeq, gh, gw int) ([]float64, error) {
	h := d.T.Hidden
	imgSeq, imageOK := checked.MulInt(gh, gw)
	wantLatent, latentOK := checked.MulInt(imgSeq, d.T.InChannels)
	if !imageOK || !latentOK || len(latentPatches) != wantLatent {
		return nil, fmt.Errorf("denoiser: latent patches len=%d want %d ([%d,%d])", len(latentPatches), wantLatent, imgSeq, d.T.InChannels)
	}
	if !checked.PositiveInts(textSeq) {
		return nil, fmt.Errorf("denoiser: textSeq must be positive, got %d", textSeq)
	}
	temb, tembMod, err := d.timestepConditioning(sigma)
	if err != nil {
		return nil, err
	}
	txt, err := d.textConditioning(encoderHidden, textSeq)
	if err != nil {
		return nil, err
	}
	img := dense(latentPatches, d.w("img_in.weight"), d.w("img_in.bias"), imgSeq, d.T.InChannels, h)

	seq := textSeq + imgSeq
	hidden := make([]float64, seq*h)
	copy(hidden[:textSeq*h], txt)
	copy(hidden[textSeq*h:], img)

	cos, sin := d.ropeTable(textSeq, gh, gw)

	for layer := 0; layer < d.T.Layers; layer++ {
		prefix := fmt.Sprintf("transformer_blocks.%d.", layer)
		table := d.w(prefix + "scale_shift_table")
		mod := make([]float64, 6*h)
		for i := range 6 * h {
			mod[i] = tembMod[i] + float64(table[i])
		}
		preScale, preShift, preGate := mod[0:h], mod[h:2*h], mod[2*h:3*h]
		postScale, postShift, postGate := mod[3*h:4*h], mod[4*h:5*h], mod[5*h:6*h]

		n1 := rmsNormZeroCentered(hidden, d.w(prefix+"norm1.weight"), seq, h, d.Eps)
		for r := range seq {
			for c := range h {
				n1[r*h+c] = (1.0+preScale[c])*n1[r*h+c] + preShift[c]
			}
		}
		attn := d.attention(prefix+"attn.", n1, seq, h, d.T.Heads, d.T.KVHeads, d.T.HeadDim, cos, sin)
		for r := range seq {
			for c := range h {
				hidden[r*h+c] += preGate[c] * attn[r*h+c]
			}
		}
		n2 := rmsNormZeroCentered(hidden, d.w(prefix+"norm2.weight"), seq, h, d.Eps)
		for r := range seq {
			for c := range h {
				n2[r*h+c] = (1.0+postScale[c])*n2[r*h+c] + postShift[c]
			}
		}
		ff := d.swiGLU(prefix+"ff.", n2, seq, h, d.T.Intermediate)
		for r := range seq {
			for c := range h {
				hidden[r*h+c] += postGate[c] * ff[r*h+c]
			}
		}
	}

	imgHidden := hidden[textSeq*h:]
	table := d.w("final_layer.scale_shift_table")
	scale := make([]float64, h)
	shift := make([]float64, h)
	for c := range h {
		scale[c] = temb[c] + float64(table[c])
		shift[c] = temb[c] + float64(table[h+c])
	}
	fn := rmsNormZeroCentered(imgHidden, d.w("final_layer.norm.weight"), imgSeq, h, d.Eps)
	for r := range imgSeq {
		for c := range h {
			fn[r*h+c] = (1.0+scale[c])*fn[r*h+c] + shift[c]
		}
	}
	return dense(fn, d.w("final_layer.linear.weight"), d.w("final_layer.linear.bias"), imgSeq, h, d.T.InChannels), nil
}

func (p *DenoiserProgram) Forward(run graphruntime.Runner, d *Denoiser, latentPatches, encoderHidden []float64, sigma float64) (ForwardResult, error) {
	feeds, err := p.hostFeeds(d, latentPatches, encoderHidden, sigma)
	if err != nil {
		return ForwardResult{}, err
	}
	outputs := append(append([]*tensor.Tensor(nil), p.BlockOutputs...), p.Velocity)
	results, err := run(outputs, feeds)
	if err != nil {
		return ForwardResult{}, fmt.Errorf("denoiser forward: %w", err)
	}
	full := results[p.Velocity].Data
	fullWant, fullOK := checked.MulInt(p.Seq, p.T.InChannels)
	velocityStart, startOK := checked.MulInt(p.TextSeq, p.T.InChannels)
	if !fullOK || !startOK || len(full) != fullWant {
		return ForwardResult{}, fmt.Errorf("denoiser forward: velocity len=%d want %d", len(full), fullWant)
	}
	res := ForwardResult{
		Velocity:    append([]float32(nil), full[velocityStart:]...),
		BlockHidden: make([][]float32, len(p.BlockOutputs)),
	}
	for i, node := range p.BlockOutputs {
		res.BlockHidden[i] = results[node].Data
	}
	return res, nil
}

func (p *DenoiserProgram) hostFeeds(
	d *Denoiser,
	latentPatches, encoderHidden []float64,
	sigma float64,
) (map[*tensor.Tensor]reference.Value, error) {
	if p.MatmulType != dtype.F32 {
		return nil, fmt.Errorf("denoiser forward: host-feed path needs F32 weights, program compiled %s", p.MatmulType)
	}
	latentWant, latentOK := checked.MulInt(p.ImgSeq, p.T.InChannels)
	if !latentOK || len(latentPatches) != latentWant {
		return nil, fmt.Errorf("denoiser forward: latent patches len=%d want %d", len(latentPatches), latentWant)
	}
	temb, tembMod, err := d.timestepConditioning(sigma)
	if err != nil {
		return nil, err
	}
	txt, err := d.textConditioning(encoderHidden, p.TextSeq)
	if err != nil {
		return nil, err
	}
	feeds := make(map[*tensor.Tensor]reference.Value, len(p.weightInputs)+6)
	if err := addHostWeights(feeds, p.weightInputs, func(name string) ([]float32, error) {
		return d.w(name), nil
	}); err != nil {
		return nil, fmt.Errorf("denoiser forward: %w", err)
	}
	feeds[p.InLatent] = reference.Value{Shape: p.InLatent.Shape, Data: dtype.Float64SliceToFloat32(latentPatches)}
	feeds[p.InText] = reference.Value{Shape: p.InText.Shape, Data: dtype.Float64SliceToFloat32(txt)}
	feeds[p.InTemb] = reference.Value{Shape: p.InTemb.Shape, Data: dtype.Float64SliceToFloat32(temb)}
	feeds[p.InTembMod] = reference.Value{Shape: p.InTembMod.Shape, Data: dtype.Float64SliceToFloat32(tembMod)}
	feeds[p.InDelta] = reference.Value{Shape: p.InDelta.Shape, Data: make([]float32, tensor.SingletonExtent)}
	for _, row := range p.staticRows() {
		feeds[row.node] = reference.Value{Shape: row.node.Shape, Data: row.data}
	}
	return feeds, nil
}

func (p *ResidentImagePipeline) Latent(ctx context.Context) ([]float32, error) {
	if p == nil {
		return nil, errors.New("resident image pipeline: unavailable")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.latent == nil {
		return nil, errors.New("resident image pipeline: latent is unavailable")
	}
	value, err := p.latent.outputs.CopyToHost(ctx, p.latent.node)
	if err != nil {
		return nil, fmt.Errorf("resident image pipeline: download latent: %w", err)
	}
	return value.Data, nil
}

func (p *ResidentImagePipeline) ResidentBytes() uint64 {
	if p == nil {
		return uint64(tensor.FirstOffset)
	}
	return p.residentBytes
}
