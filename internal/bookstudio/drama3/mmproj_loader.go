package drama3

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"overgo/internal/gguf"
	"overgo/internal/quant"
)

// CodebookMTPConfig holds dimensions derived from a Drama 3 mmproj GGUF.
type CodebookMTPConfig struct {
	Dim              int
	FFNDim           int
	NumLayers        int // 13 total (4 shared + 9 per-codebook MTP)
	SharedLayers     int // 4
	NumHeads         int // 16
	NumKVHeads       int // 2
	HeadDim          int // 256
	RotDim           int // 64 (25% rotary)
	VocabSize        int // 4096
	NormEps          float32
	RopeBase         float64
	ZeroCenteredNorm bool
}

// MTPBlock holds dequantized weights for one Codebook-MTP Qwen3 causal layer.
type MTPBlock struct {
	Embd       []float32 // [vocab, dim]
	ENorm      []float32 // [dim]
	HNorm      []float32 // [dim]
	EHProj     []float32 // [dim, 2*dim]
	LN1        []float32 // [dim]
	AttnQ      []float32 // [heads*headDim, dim]
	AttnGate   []float32 // [heads*headDim, dim]
	AttnK      []float32 // [kvHeads*headDim, dim]
	AttnV      []float32 // [kvHeads*headDim, dim]
	AttnQNorm  []float32 // [headDim]
	AttnKNorm  []float32 // [headDim]
	AttnOut    []float32 // [dim, heads*headDim]
	LN2        []float32 // [dim]
	FFNGate    []float32 // [ffnDim, dim]
	FFNUp      []float32 // [ffnDim, dim]
	FFNDown    []float32 // [dim, ffnDim]
	OutNorm    []float32 // [dim]
}

// CodebookMTPDecoder runs Drama 3's 13-layer causal Codebook-MTP audio decoder tower
// (4 shared enrichment layers + 9 per-codebook layers) to predict acoustic codebooks 1..9.
type CodebookMTPDecoder struct {
	Cfg    CodebookMTPConfig
	Blocks []MTPBlock
	Heads  []float32 // [9 * vocab * dim] from a.gen.code.head.weight
}

// CodebookMTPState holds the causal KV cache across generated audio frames.
type CodebookMTPState struct {
	dec    *CodebookMTPDecoder
	kCache [][][]float32 // [layer][pos][kvHeads*headDim]
	vCache [][][]float32 // [layer][pos][kvHeads*headDim]
	pos    int
}

// NewState initializes an empty causal KV cache for a fresh utterance/scene.
func (d *CodebookMTPDecoder) NewState() *CodebookMTPState {
	n := len(d.Blocks)
	return &CodebookMTPState{
		dec:    d,
		kCache: make([][][]float32, n),
		vCache: make([][][]float32, n),
	}
}

// Step advances the causal Codebook-MTP tower by one audio frame (~46.4 ms @ 21.53 Hz),
// taking the backbone's hidden state h0 [dim] and sampled semantic code q0 in [0, vocab),
// and returning all 10 codebooks [q0, q1, ..., q9] via greedy argmax (or caller sampling).
func (s *CodebookMTPState) Step(backboneHidden []float32, semanticCode int) ([NumCodebooks]int, error) {
	var codes [NumCodebooks]int
	cfg := s.dec.Cfg
	if len(backboneHidden) != cfg.Dim {
		return codes, fmt.Errorf("drama3: backbone hidden len=%d want %d", len(backboneHidden), cfg.Dim)
	}
	if semanticCode < 0 || semanticCode >= cfg.VocabSize {
		return codes, fmt.Errorf("drama3: semantic code %d out of range [0,%d)", semanticCode, cfg.VocabSize)
	}
	codes[0] = semanticCode

	h := make([]float32, cfg.Dim)
	copy(h, backboneHidden)
	prevCode := semanticCode
	sharedCount := cfg.SharedLayers
	if sharedCount > len(s.dec.Blocks) {
		sharedCount = len(s.dec.Blocks)
	}

	for l := 0; l < len(s.dec.Blocks); l++ {
		blk := &s.dec.Blocks[l]
		hNext := s.forwardLayer(l, blk, h, prevCode)
		h = hNext
		if l >= sharedCount {
			bookIdx := l - sharedCount // 0..8 -> predicts codebook 1..9
			if bookIdx < NumCodebooks-1 {
				normed := make([]float32, cfg.Dim)
				RMSNormVec(normed, h, blk.OutNorm, cfg.NormEps, cfg.ZeroCenteredNorm)
				headSlice := dHeadSlice(s.dec.Heads, bookIdx, cfg.VocabSize, cfg.Dim)
				logits := MatVec(headSlice, cfg.VocabSize, cfg.Dim, normed)
				best := argmaxF32(logits)
				codes[bookIdx+1] = best
				prevCode = best
			}
		}
	}
	s.pos++
	return codes, nil
}

func dHeadSlice(heads []float32, bookIdx, vocab, dim int) []float32 {
	stride := vocab * dim
	return heads[bookIdx*stride : (bookIdx+1)*stride]
}

func (s *CodebookMTPState) forwardLayer(layer int, blk *MTPBlock, hPrev []float32, prevCode int) []float32 {
	cfg := s.dec.Cfg
	dim := cfg.Dim

	// 1. Fuse normalized code embedding and previous hidden state via eh_proj [dim, 2*dim].
	emb := blk.Embd[prevCode*dim : (prevCode+1)*dim]
	eNorm := make([]float32, dim)
	hNorm := make([]float32, dim)
	RMSNormVec(eNorm, emb, blk.ENorm, cfg.NormEps, cfg.ZeroCenteredNorm)
	RMSNormVec(hNorm, hPrev, blk.HNorm, cfg.NormEps, cfg.ZeroCenteredNorm)
	concat := make([]float32, 2*dim)
	copy(concat[:dim], eNorm)
	copy(concat[dim:], hNorm)
	x := MatVec(blk.EHProj, dim, 2*dim, concat)

	// 2. Causal GQA self-attention with Q/K norm, RoPE, and sigmoid output gate.
	xn := make([]float32, dim)
	RMSNormVec(xn, x, blk.LN1, cfg.NormEps, cfg.ZeroCenteredNorm)

	qDim := cfg.NumHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	q := MatVec(blk.AttnQ, qDim, dim, xn)
	gate := MatVec(blk.AttnGate, qDim, dim, xn)
	k := MatVec(blk.AttnK, kvDim, dim, xn)
	v := MatVec(blk.AttnV, kvDim, dim, xn)

	for hd := 0; hd < cfg.NumHeads; hd++ {
		sl := q[hd*cfg.HeadDim : (hd+1)*cfg.HeadDim]
		RMSNormVec(sl, sl, blk.AttnQNorm, cfg.NormEps, cfg.ZeroCenteredNorm)
	}
	for hd := 0; hd < cfg.NumKVHeads; hd++ {
		sl := k[hd*cfg.HeadDim : (hd+1)*cfg.HeadDim]
		RMSNormVec(sl, sl, blk.AttnKNorm, cfg.NormEps, cfg.ZeroCenteredNorm)
	}
	ApplyRoPEInPlace(q, cfg.NumHeads, cfg.HeadDim, cfg.RotDim, s.pos, cfg.RopeBase, true)
	ApplyRoPEInPlace(k, cfg.NumKVHeads, cfg.HeadDim, cfg.RotDim, s.pos, cfg.RopeBase, true)

	s.kCache[layer] = append(s.kCache[layer], k)
	s.vCache[layer] = append(s.vCache[layer], v)

	attnOut := make([]float32, qDim)
	groupSize := cfg.NumHeads / cfg.NumKVHeads
	scale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	seqLen := len(s.kCache[layer])
	scores := make([]float32, seqLen)

	for hd := 0; hd < cfg.NumHeads; hd++ {
		kvh := hd / groupSize
		qVec := q[hd*cfg.HeadDim : (hd+1)*cfg.HeadDim]
		maxScore := float32(-math.MaxFloat32)
		for p := 0; p < seqLen; p++ {
			kVec := s.kCache[layer][p][kvh*cfg.HeadDim : (kvh+1)*cfg.HeadDim]
			var dot float32
			for i := 0; i < cfg.HeadDim; i++ {
				dot += qVec[i] * kVec[i]
			}
			sc := dot * scale
			scores[p] = sc
			if sc > maxScore {
				maxScore = sc
			}
		}
		var sumExp float64
		for p := 0; p < seqLen; p++ {
			e := math.Exp(float64(scores[p] - maxScore))
			scores[p] = float32(e)
			sumExp += e
		}
		invSum := float32(1.0 / sumExp)
		dst := attnOut[hd*cfg.HeadDim : (hd+1)*cfg.HeadDim]
		for p := 0; p < seqLen; p++ {
			w := scores[p] * invSum
			vVec := s.vCache[layer][p][kvh*cfg.HeadDim : (kvh+1)*cfg.HeadDim]
			for i := 0; i < cfg.HeadDim; i++ {
				dst[i] += w * vVec[i]
			}
		}
	}
	// Apply sigmoid attention output gate.
	for i := 0; i < qDim; i++ {
		attnOut[i] *= sigmoidF32(gate[i])
	}
	proj := MatVec(blk.AttnOut, dim, qDim, attnOut)
	for i := 0; i < dim; i++ {
		x[i] += proj[i]
	}

	// 3. SwiGLU FFN.
	RMSNormVec(xn, x, blk.LN2, cfg.NormEps, cfg.ZeroCenteredNorm)
	fg := MatVec(blk.FFNGate, cfg.FFNDim, dim, xn)
	fu := MatVec(blk.FFNUp, cfg.FFNDim, dim, xn)
	for i := 0; i < cfg.FFNDim; i++ {
		fg[i] = siluF32(fg[i]) * fu[i]
	}
	fd := MatVec(blk.FFNDown, dim, cfg.FFNDim, fg)
	for i := 0; i < dim; i++ {
		x[i] += fd[i]
	}
	return x
}

// DACPreTfmBlock holds one LayerScale transformer block from a.gen.wav.tfm.blk.*.
type DACPreTfmBlock struct {
	LN1, LS1                     []float32
	AttnQ, AttnK, AttnV, AttnOut []float32
	LN2, LS2                     []float32
	FFNGate, FFNUp, FFNDown      []float32
}

// DACUpBlock holds one 2x ConvNeXt upsampler block from a.gen.wav.up.blk.*.
type DACUpBlock struct {
	ConvW, ConvB     []float32 // ConvTranspose1d [cIn, cOut, k=2] stride=2
	ConvKernel       int
	DWConvW, DWConvB []float32 // depthwise Conv1d [c, 1, k=7]
	DWKernel         int
	NormW, NormB     []float32
	PW1W, PW1B       []float32 // [ffn, c]
	PW2W, PW2B       []float32 // [c, ffn]
	FFNDim           int
	Gamma            []float32
}

// DACResUnit holds one dilated residual block inside a.gen.wav.dac.blk.*.res.*.
type DACResUnit struct {
	Act1Alpha, Act1Beta []float32
	Conv1W, Conv1B      []float32
	Conv1Kernel         int
	Dilation            int
	Act2Alpha, Act2Beta []float32
	Conv2W, Conv2B      []float32
	Conv2Kernel         int
}

// DACStage holds one upsampling stage (SnakeBeta + ConvTranspose1d + 3 dilated ResUnits).
type DACStage struct {
	SnakeAlpha, SnakeBeta []float32
	ConvW, ConvB          []float32
	InChannels            int
	OutChannels           int
	Kernel                int
	Stride                int
	ResUnits              []DACResUnit
}

// DACVocoder runs Drama 3's ModifiedDAC 44.1 kHz neural audio decoder from [T][10] codebooks.
type DACVocoder struct {
	Dim            int // 1024
	FirstVocab     int // 4096
	RestVocab      int // 1024
	FirstCodebook  []float32
	RestCodebooks  []float32
	PreTfmHeads    int
	PreTfmFFNDim   int
	PreTfmBlocks   []DACPreTfmBlock
	UpBlocks       []DACUpBlock
	EntryW, EntryB []float32
	EntryOutCh     int
	EntryKernel    int
	Stages         []DACStage
	PostAlpha      []float32
	PostBeta       []float32
	PostW, PostB   []float32
	PostKernel     int
	LogScaleSnake  bool
}

// DecodeFramesToPCM converts a sequence of 10-codebook frames [T][10] into 44.1 kHz mono PCM [-1, 1].
func (v *DACVocoder) DecodeFramesToPCM(codes [][NumCodebooks]int) ([]float32, error) {
	if len(codes) == 0 {
		return nil, nil
	}
	// 1. Sum 10 RVQ codebooks -> [T, dim]
	seq, err := RVQSumFrames(v.FirstCodebook, v.FirstVocab, v.RestCodebooks, v.RestVocab, NumCodebooks-1, v.Dim, codes)
	if err != nil {
		return nil, err
	}
	T := len(codes)

	// 2. Causal pre-transformer over frames [T, dim]
	if len(v.PreTfmBlocks) > 0 {
		seq = v.runPreTransformer(seq, T)
	}

	// Transpose [T, dim] -> channel-major [dim, T] for 1D convolutions.
	x := make([]float32, v.Dim*T)
	for t := 0; t < T; t++ {
		for c := 0; c < v.Dim; c++ {
			x[c*T+t] = seq[t*v.Dim+c]
		}
	}
	ch, length := v.Dim, T

	// 3. ConvNeXt 2x upsample stages (a.gen.wav.up.blk.*)
	for _, up := range v.UpBlocks {
		x = CausalConvTranspose1d(x, ch, length, up.ConvW, up.ConvB, ch, up.ConvKernel, up.ConvKernel)
		length *= up.ConvKernel
		// ConvNeXt residual block
		res := CausalConv1d(x, ch, length, up.DWConvW, up.DWConvB, ch, up.DWKernel, 1, 1, ch)
		tmp := make([]float32, ch)
		normed := make([]float32, ch)
		for t := 0; t < length; t++ {
			for c := 0; c < ch; c++ {
				tmp[c] = res[c*length+t]
			}
			LayerNormVec(normed, tmp, up.NormW, up.NormB, 1e-6)
			h := MatVec(up.PW1W, up.FFNDim, ch, normed)
			for i := range h {
				if len(up.PW1B) > i {
					h[i] += up.PW1B[i]
				}
				h[i] = geluF32(h[i])
			}
			outVec := MatVec(up.PW2W, ch, up.FFNDim, h)
			for c := 0; c < ch; c++ {
				val := outVec[c]
				if len(up.PW2B) > c {
					val += up.PW2B[c]
				}
				if len(up.Gamma) > c {
					val *= up.Gamma[c]
				}
				x[c*length+t] += val
			}
		}
	}

	// 4. ModifiedDAC entry conv -> 4 upsampling stages -> post snake + conv + tanh
	x = CausalConv1d(x, ch, length, v.EntryW, v.EntryB, v.EntryOutCh, v.EntryKernel, 1, 1, 1)
	ch = v.EntryOutCh

	for _, st := range v.Stages {
		if err := SnakeBeta1dInPlace(x, st.SnakeAlpha, st.SnakeBeta, ch, length, v.LogScaleSnake); err != nil {
			return nil, err
		}
		x = CausalConvTranspose1d(x, ch, length, st.ConvW, st.ConvB, st.OutChannels, st.Kernel, st.Stride)
		ch = st.OutChannels
		length *= st.Stride

		for _, ru := range st.ResUnits {
			h := make([]float32, len(x))
			copy(h, x)
			if err := SnakeBeta1dInPlace(h, ru.Act1Alpha, ru.Act1Beta, ch, length, v.LogScaleSnake); err != nil {
				return nil, err
			}
			h = CausalConv1d(h, ch, length, ru.Conv1W, ru.Conv1B, ch, ru.Conv1Kernel, 1, ru.Dilation, 1)
			if err := SnakeBeta1dInPlace(h, ru.Act2Alpha, ru.Act2Beta, ch, length, v.LogScaleSnake); err != nil {
				return nil, err
			}
			h = CausalConv1d(h, ch, length, ru.Conv2W, ru.Conv2B, ch, ru.Conv2Kernel, 1, 1, 1)
			for i := range x {
				x[i] += h[i]
			}
		}
	}

	if err := SnakeBeta1dInPlace(x, v.PostAlpha, v.PostBeta, ch, length, v.LogScaleSnake); err != nil {
		return nil, err
	}
	pcm := CausalConv1d(x, ch, length, v.PostW, v.PostB, 1, v.PostKernel, 1, 1, 1)
	for i := range pcm {
		pcm[i] = float32(math.Tanh(float64(pcm[i])))
	}
	return pcm, nil
}

func (v *DACVocoder) runPreTransformer(seq []float32, T int) []float32 {
	dim := v.Dim
	heads := v.PreTfmHeads
	if heads <= 0 {
		heads = 16
	}
	headDim := dim / heads
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	cur := make([]float32, len(seq))
	copy(cur, seq)
	xn := make([]float32, dim)

	for _, blk := range v.PreTfmBlocks {
		qs := make([][]float32, T)
		ks := make([][]float32, T)
		vs := make([][]float32, T)
		for t := 0; t < T; t++ {
			RMSNormVec(xn, cur[t*dim:(t+1)*dim], blk.LN1, 1e-5, false)
			qs[t] = MatVec(blk.AttnQ, dim, dim, xn)
			ks[t] = MatVec(blk.AttnK, dim, dim, xn)
			vs[t] = MatVec(blk.AttnV, dim, dim, xn)
			ApplyRoPEInPlace(qs[t], heads, headDim, headDim, t, 10000.0, false)
			ApplyRoPEInPlace(ks[t], heads, headDim, headDim, t, 10000.0, false)
		}
		for t := 0; t < T; t++ {
			attnOut := make([]float32, dim)
			scores := make([]float32, t+1)
			for h := 0; h < heads; h++ {
				qVec := qs[t][h*headDim : (h+1)*headDim]
				maxS := float32(-math.MaxFloat32)
				for p := 0; p <= t; p++ {
					kVec := ks[p][h*headDim : (h+1)*headDim]
					var dot float32
					for i := 0; i < headDim; i++ {
						dot += qVec[i] * kVec[i]
					}
					sc := dot * scale
					scores[p] = sc
					if sc > maxS {
						maxS = sc
					}
				}
				var sumE float64
				for p := 0; p <= t; p++ {
					e := math.Exp(float64(scores[p] - maxS))
					scores[p] = float32(e)
					sumE += e
				}
				inv := float32(1.0 / sumE)
				dst := attnOut[h*headDim : (h+1)*headDim]
				for p := 0; p <= t; p++ {
					w := scores[p] * inv
					vVec := vs[p][h*headDim : (h+1)*headDim]
					for i := 0; i < headDim; i++ {
						dst[i] += w * vVec[i]
					}
				}
			}
			proj := MatVec(blk.AttnOut, dim, dim, attnOut)
			for i := 0; i < dim; i++ {
				cur[t*dim+i] += proj[i] * blk.LS1[i]
			}
			RMSNormVec(xn, cur[t*dim:(t+1)*dim], blk.LN2, 1e-5, false)
			fg := MatVec(blk.FFNGate, v.PreTfmFFNDim, dim, xn)
			fu := MatVec(blk.FFNUp, v.PreTfmFFNDim, dim, xn)
			for i := 0; i < v.PreTfmFFNDim; i++ {
				fg[i] = siluF32(fg[i]) * fu[i]
			}
			fd := MatVec(blk.FFNDown, dim, v.PreTfmFFNDim, fg)
			for i := 0; i < dim; i++ {
				cur[t*dim+i] += fd[i] * blk.LS2[i]
			}
		}
	}
	return cur
}

// MMProjBundle holds both the Codebook-MTP decoder and ModifiedDAC vocoder loaded
// directly from a LattifAI/Drama-3-GGUF mmproj file using Overgo's native gguf + quant packages.
type MMProjBundle struct {
	CodebookMTP *CodebookMTPDecoder
	Vocoder     *DACVocoder
}

// LoadMMProj loads and dequantizes the Drama 3 Codebook-MTP tower and/or ModifiedDAC vocoder
// from mmprojPath. Set loadMTP / loadVocoder independently to minimize RAM on constrained systems.
func LoadMMProj(mmprojPath string, loadMTP, loadVocoder bool) (*MMProjBundle, error) {
	f, err := gguf.Open(mmprojPath)
	if err != nil {
		return nil, fmt.Errorf("drama3: open mmproj: %w", err)
	}
	defer f.Close()

	readF32 := func(name string) ([]float32, gguf.TensorInfo, error) {
		ti, ok := f.Tensor(name)
		if !ok {
			return nil, ti, fmt.Errorf("drama3: missing tensor %q", name)
		}
		raw := make([]byte, ti.Size)
		if err := f.ReadTensorData(ti, raw); err != nil {
			return nil, ti, fmt.Errorf("drama3: read %q: %w", name, err)
		}
		elems := uint64(1)
		for _, d := range ti.Extents() {
			elems *= d
		}
		vals, err := quant.Dequantize(ti.Type, raw, elems)
		if err != nil {
			return nil, ti, fmt.Errorf("drama3: dequantize %q (%v): %w", name, ti.Type, err)
		}
		return vals, ti, nil
	}

	bundle := &MMProjBundle{}

	if loadMTP {
		nLayers := int(metaUint32(f, "clip.gen.audio.block_count"))
		if nLayers == 0 {
			nLayers = countIndexedPrefix(f, "a.gen.code.blk.")
		}
		heads, headInfo, err := readF32("a.gen.code.head.weight")
		if err != nil {
			return nil, err
		}
		dim := int(headInfo.Shape[0])
		vocab := int(headInfo.Shape[1])
		numHeads := int(metaUint32(f, "clip.gen.audio.attention.head_count"))
		numKV := int(metaUint32(f, "clip.gen.audio.attention.head_count_kv"))
		ffnDim := int(metaUint32(f, "clip.gen.audio.feed_forward_length"))
		if numHeads == 0 {
			numHeads = 16
		}
		if numKV == 0 {
			numKV = 2
		}

		blocks := make([]MTPBlock, nLayers)
		headDim := 0
		for l := 0; l < nLayers; l++ {
			p := fmt.Sprintf("a.gen.code.blk.%d.", l)
			var blk MTPBlock
			var ti gguf.TensorInfo
			if blk.Embd, _, err = readF32(p + "embd.weight"); err != nil {
				return nil, err
			}
			if blk.ENorm, _, err = readF32(p + "enorm.weight"); err != nil {
				return nil, err
			}
			if blk.HNorm, _, err = readF32(p + "hnorm.weight"); err != nil {
				return nil, err
			}
			if blk.EHProj, _, err = readF32(p + "eh_proj.weight"); err != nil {
				return nil, err
			}
			if blk.LN1, _, err = readF32(p + "ln1.weight"); err != nil {
				return nil, err
			}
			if blk.AttnQ, ti, err = readF32(p + "attn_q.weight"); err != nil {
				return nil, err
			}
			if headDim == 0 && ti.Dimensions >= 2 {
				headDim = int(ti.Shape[1]) / numHeads
			}
			if blk.AttnGate, _, err = readF32(p + "attn_gate.weight"); err != nil {
				return nil, err
			}
			if blk.AttnK, _, err = readF32(p + "attn_k.weight"); err != nil {
				return nil, err
			}
			if blk.AttnV, _, err = readF32(p + "attn_v.weight"); err != nil {
				return nil, err
			}
			if blk.AttnQNorm, _, err = readF32(p + "attn_q_norm.weight"); err != nil {
				return nil, err
			}
			if blk.AttnKNorm, _, err = readF32(p + "attn_k_norm.weight"); err != nil {
				return nil, err
			}
			if blk.AttnOut, _, err = readF32(p + "attn_out.weight"); err != nil {
				return nil, err
			}
			if blk.LN2, _, err = readF32(p + "ln2.weight"); err != nil {
				return nil, err
			}
			if blk.FFNGate, ti, err = readF32(p + "ffn_gate.weight"); err != nil {
				return nil, err
			}
			if ffnDim == 0 && ti.Dimensions >= 2 {
				ffnDim = int(ti.Shape[1])
			}
			if blk.FFNUp, _, err = readF32(p + "ffn_up.weight"); err != nil {
				return nil, err
			}
			if blk.FFNDown, _, err = readF32(p + "ffn_down.weight"); err != nil {
				return nil, err
			}
			if blk.OutNorm, _, err = readF32(p + "out_norm.weight"); err != nil {
				return nil, err
			}
			blocks[l] = blk
		}
		sharedLayers := nLayers - (NumCodebooks - 1)
		if sharedLayers < 0 {
			sharedLayers = 0
		}
		bundle.CodebookMTP = &CodebookMTPDecoder{
			Cfg: CodebookMTPConfig{
				Dim:              dim,
				FFNDim:           ffnDim,
				NumLayers:        nLayers,
				SharedLayers:     sharedLayers,
				NumHeads:         numHeads,
				NumKVHeads:       numKV,
				HeadDim:          headDim,
				RotDim:           maxInt(2, headDim/4),
				VocabSize:        vocab,
				NormEps:          1e-6,
				RopeBase:         10000000.0,
				ZeroCenteredNorm: true,
			},
			Blocks: blocks,
			Heads:  heads,
		}
	}

	if loadVocoder {
		firstCB, firstInfo, err := readF32("a.gen.wav.quant.first.codebook.weight")
		if err != nil {
			return nil, err
		}
		restCB, restInfo, err := readF32("a.gen.wav.quant.rest.codebook.weight")
		if err != nil {
			return nil, err
		}
		voc := &DACVocoder{
			Dim:           int(firstInfo.Shape[0]),
			FirstVocab:    int(firstInfo.Shape[1]),
			RestVocab:     int(restInfo.Shape[1]),
			FirstCodebook: firstCB,
			RestCodebooks: restCB,
			PreTfmHeads:   16,
			LogScaleSnake: true,
		}
		if voc.Dim < 16 {
			voc.PreTfmHeads = 1
		}

		// Pre-transformer blocks (a.gen.wav.tfm.blk.*)
		nTfm := countIndexedPrefix(f, "a.gen.wav.tfm.blk.")
		for i := 0; i < nTfm; i++ {
			p := fmt.Sprintf("a.gen.wav.tfm.blk.%d.", i)
			var b DACPreTfmBlock
			var ti gguf.TensorInfo
			if b.LN1, _, err = readF32(p + "ln1.weight"); err != nil {
				return nil, err
			}
			if b.LS1, _, err = readF32(p + "ls1.weight"); err != nil {
				return nil, err
			}
			if b.AttnQ, _, err = readF32(p + "attn_q.weight"); err != nil {
				return nil, err
			}
			if b.AttnK, _, err = readF32(p + "attn_k.weight"); err != nil {
				return nil, err
			}
			if b.AttnV, _, err = readF32(p + "attn_v.weight"); err != nil {
				return nil, err
			}
			if b.AttnOut, _, err = readF32(p + "attn_out.weight"); err != nil {
				return nil, err
			}
			if b.LN2, _, err = readF32(p + "ln2.weight"); err != nil {
				return nil, err
			}
			if b.LS2, _, err = readF32(p + "ls2.weight"); err != nil {
				return nil, err
			}
			if b.FFNGate, ti, err = readF32(p + "ffn_gate.weight"); err != nil {
				return nil, err
			}
			if voc.PreTfmFFNDim == 0 && ti.Dimensions >= 2 {
				voc.PreTfmFFNDim = int(ti.Shape[1])
			}
			if b.FFNUp, _, err = readF32(p + "ffn_up.weight"); err != nil {
				return nil, err
			}
			if b.FFNDown, _, err = readF32(p + "ffn_down.weight"); err != nil {
				return nil, err
			}
			voc.PreTfmBlocks = append(voc.PreTfmBlocks, b)
		}

		// ConvNeXt 2x upsamplers (a.gen.wav.up.blk.*)
		nUp := countIndexedPrefix(f, "a.gen.wav.up.blk.")
		for i := 0; i < nUp; i++ {
			p := fmt.Sprintf("a.gen.wav.up.blk.%d.", i)
			var u DACUpBlock
			var ti gguf.TensorInfo
			if u.ConvW, ti, err = readF32(p + "conv.weight"); err != nil {
				return nil, err
			}
			u.ConvKernel = int(ti.Shape[0])
			if u.ConvB, _, err = readF32(p + "conv.bias"); err != nil {
				return nil, err
			}
			if u.DWConvW, ti, err = readF32(p + "dwconv.weight"); err != nil {
				return nil, err
			}
			u.DWKernel = int(ti.Shape[0])
			if u.DWConvB, _, err = readF32(p + "dwconv.bias"); err != nil {
				return nil, err
			}
			if u.NormW, _, err = readF32(p + "norm.weight"); err != nil {
				return nil, err
			}
			if u.NormB, _, err = readF32(p + "norm.bias"); err != nil {
				return nil, err
			}
			if u.PW1W, ti, err = readF32(p + "pw1.weight"); err != nil {
				return nil, err
			}
			u.FFNDim = int(ti.Shape[1])
			if u.PW1B, _, err = readF32(p + "pw1.bias"); err != nil {
				return nil, err
			}
			if u.PW2W, _, err = readF32(p + "pw2.weight"); err != nil {
				return nil, err
			}
			if u.PW2B, _, err = readF32(p + "pw2.bias"); err != nil {
				return nil, err
			}
			if u.Gamma, _, err = readF32(p + "gamma"); err != nil {
				return nil, err
			}
			voc.UpBlocks = append(voc.UpBlocks, u)
		}

		// DAC entry conv
		entryW, entryInfo, err := readF32("a.gen.wav.dac.entry.weight")
		if err != nil {
			return nil, err
		}
		entryB, _, err := readF32("a.gen.wav.dac.entry.bias")
		if err != nil {
			return nil, err
		}
		voc.EntryW = entryW
		voc.EntryB = entryB
		voc.EntryKernel = int(entryInfo.Shape[0])
		voc.EntryOutCh = int(entryInfo.Shape[2])

		// DAC stages (a.gen.wav.dac.blk.*)
		nStages := countIndexedPrefix(f, "a.gen.wav.dac.blk.")
		dilations := []int{1, 3, 9}
		for i := 0; i < nStages; i++ {
			p := fmt.Sprintf("a.gen.wav.dac.blk.%d.", i)
			var st DACStage
			var ti gguf.TensorInfo
			if st.SnakeAlpha, _, err = readF32(p + "snake.alpha"); err != nil {
				return nil, err
			}
			if st.SnakeBeta, _, err = readF32(p + "snake.beta"); err != nil {
				return nil, err
			}
			if st.ConvW, ti, err = readF32(p + "conv.weight"); err != nil {
				return nil, err
			}
			st.Kernel = int(ti.Shape[0])
			st.OutChannels = int(ti.Shape[1])
			st.InChannels = int(ti.Shape[2])
			st.Stride = maxInt(1, st.Kernel/2)
			if st.ConvB, _, err = readF32(p + "conv.bias"); err != nil {
				return nil, err
			}
			nRes := countIndexedPrefix(f, p+"res.")
			for r := 0; r < nRes; r++ {
				rp := fmt.Sprintf("%sres.%d.", p, r)
				var ru DACResUnit
				if ru.Act1Alpha, _, err = readF32(rp + "act1.alpha"); err != nil {
					return nil, err
				}
				if ru.Act1Beta, _, err = readF32(rp + "act1.beta"); err != nil {
					return nil, err
				}
				if ru.Conv1W, ti, err = readF32(rp + "conv1.weight"); err != nil {
					return nil, err
				}
				ru.Conv1Kernel = int(ti.Shape[0])
				if ru.Conv1B, _, err = readF32(rp + "conv1.bias"); err != nil {
					return nil, err
				}
				if ru.Act2Alpha, _, err = readF32(rp + "act2.alpha"); err != nil {
					return nil, err
				}
				if ru.Act2Beta, _, err = readF32(rp + "act2.beta"); err != nil {
					return nil, err
				}
				if ru.Conv2W, ti, err = readF32(rp + "conv2.weight"); err != nil {
					return nil, err
				}
				ru.Conv2Kernel = int(ti.Shape[0])
				if ru.Conv2B, _, err = readF32(rp + "conv2.bias"); err != nil {
					return nil, err
				}
				ru.Dilation = dilations[r%len(dilations)]
				st.ResUnits = append(st.ResUnits, ru)
			}
			voc.Stages = append(voc.Stages, st)
		}

		// DAC post snake + final conv
		if voc.PostAlpha, _, err = readF32("a.gen.wav.dac.post_snake.alpha"); err != nil {
			return nil, err
		}
		if voc.PostBeta, _, err = readF32("a.gen.wav.dac.post_snake.beta"); err != nil {
			return nil, err
		}
		postW, postInfo, err := readF32("a.gen.wav.dac.post_conv.weight")
		if err != nil {
			return nil, err
		}
		postB, _, err := readF32("a.gen.wav.dac.post_conv.bias")
		if err != nil {
			return nil, err
		}
		voc.PostW = postW
		voc.PostB = postB
		voc.PostKernel = int(postInfo.Shape[0])
		bundle.Vocoder = voc
	}

	return bundle, nil
}

func countIndexedPrefix(f *gguf.File, prefix string) int {
	seen := map[int]bool{}
	for _, t := range f.Tensors {
		rest, ok := strings.CutPrefix(t.Name, prefix)
		if !ok {
			continue
		}
		dot := strings.IndexByte(rest, '.')
		if dot <= 0 {
			continue
		}
		if idx, err := strconv.Atoi(rest[:dot]); err == nil && idx >= 0 {
			seen[idx] = true
		}
	}
	if len(seen) == 0 {
		return 0
	}
	keys := make([]int, 0, len(seen))
	for k := range seen {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	return keys[len(keys)-1] + 1
}

func sigmoidF32(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}

func siluF32(x float32) float32 {
	return x * sigmoidF32(x)
}

func geluF32(x float32) float32 {
	v := float64(x)
	return float32(0.5 * v * (1.0 + math.Erf(v/math.Sqrt2)))
}

func argmaxF32(v []float32) int {
	bestIdx := 0
	bestVal := v[0]
	for i := 1; i < len(v); i++ {
		if v[i] > bestVal {
			bestVal = v[i]
			bestIdx = i
		}
	}
	return bestIdx
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
