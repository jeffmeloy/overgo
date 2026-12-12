package drama3

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"
)

// Snake1dInPlace applies the periodic Snake activation:
//
//	y[c, t] = x[c, t] + (1 / alpha[c]) * sin^2(alpha[c] * x[c, t])
//
// Layout: x is channel-major [channels * length], alpha is [channels].
func Snake1dInPlace(x, alpha []float32, channels, length int) error {
	if channels <= 0 || length < 0 {
		return fmt.Errorf("drama3: invalid Snake1d shape [%d, %d]", channels, length)
	}
	if len(alpha) < channels || len(x) < channels*length {
		return fmt.Errorf("drama3: Snake1d buffer too small (x=%d, alpha=%d, need %d/%d)", len(x), len(alpha), channels*length, channels)
	}
	for c := 0; c < channels; c++ {
		a := float64(alpha[c])
		if math.Abs(a) < 1e-9 {
			continue
		}
		invA := 1.0 / a
		base := c * length
		for t := 0; t < length; t++ {
			v := float64(x[base+t])
			s := math.Sin(a * v)
			x[base+t] = float32(v + s*s*invA)
		}
	}
	return nil
}

// SnakeBeta1dInPlace applies ModifiedDAC's parameterized SnakeBeta activation:
//
//	y[c, t] = x[c, t] + (1 / (betaScale + 1e-9)) * sin^2(alphaScale * x[c, t])
//
// When logScale is true (standard BigVGAN/ModifiedDAC parameterization), alphaScale = exp(alpha[c])
// and betaScale = exp(beta[c]). Layout: x is channel-major [channels * length].
func SnakeBeta1dInPlace(x, alpha, beta []float32, channels, length int, logScale bool) error {
	if channels <= 0 || length < 0 {
		return fmt.Errorf("drama3: invalid SnakeBeta1d shape [%d, %d]", channels, length)
	}
	if len(alpha) < channels || len(beta) < channels || len(x) < channels*length {
		return fmt.Errorf("drama3: SnakeBeta1d buffer too small")
	}
	for c := 0; c < channels; c++ {
		a := float64(alpha[c])
		b := float64(beta[c])
		if logScale {
			a = math.Exp(a)
			b = math.Exp(b)
		}
		invB := 1.0 / (b + 1e-9)
		base := c * length
		for t := 0; t < length; t++ {
			v := float64(x[base+t])
			s := math.Sin(a * v)
			x[base+t] = float32(v + s*s*invB)
		}
	}
	return nil
}

// RVQSumFrames decodes Drama 3's 10-codebook sequence [frames][10] into continuous
// acoustic frames [frames * dim] by summing the primary semantic codebook lookup (book 0)
// and the 9 residual acoustic codebook lookups (books 1..9).
//
// Layouts matching mmproj-drama3-*.gguf:
//   - firstCodebook: [firstVocab * dim] row-major (GGUF dims [dim, firstVocab])
//   - restCodebooks: [restBooks * restVocab * dim] row-major (GGUF dims [dim, restVocab, restBooks])
func RVQSumFrames(
	firstCodebook []float32, firstVocab int,
	restCodebooks []float32, restVocab, restBooks, dim int,
	codes [][NumCodebooks]int,
) ([]float32, error) {
	if dim <= 0 || firstVocab <= 0 || restVocab <= 0 || restBooks != NumCodebooks-1 {
		return nil, fmt.Errorf("drama3: invalid RVQ dims (dim=%d firstVocab=%d restVocab=%d restBooks=%d)", dim, firstVocab, restVocab, restBooks)
	}
	if len(firstCodebook) < firstVocab*dim {
		return nil, fmt.Errorf("drama3: firstCodebook len=%d < %d", len(firstCodebook), firstVocab*dim)
	}
	if len(restCodebooks) < restBooks*restVocab*dim {
		return nil, fmt.Errorf("drama3: restCodebooks len=%d < %d", len(restCodebooks), restBooks*restVocab*dim)
	}

	out := make([]float32, len(codes)*dim)
	for t, frame := range codes {
		dst := out[t*dim : (t+1)*dim]
		c0 := frame[0]
		if c0 < 0 || c0 >= firstVocab {
			return nil, fmt.Errorf("drama3: frame %d codebook[0]=%d out of range [0,%d)", t, c0, firstVocab)
		}
		copy(dst, firstCodebook[c0*dim:(c0+1)*dim])

		for b := 0; b < restBooks; b++ {
			ck := frame[b+1]
			if ck < 0 || ck >= restVocab {
				return nil, fmt.Errorf("drama3: frame %d codebook[%d]=%d out of range [0,%d)", t, b+1, ck, restVocab)
			}
			srcOff := (b*restVocab + ck) * dim
			src := restCodebooks[srcOff : srcOff+dim]
			for d := 0; d < dim; d++ {
				dst[d] += src[d]
			}
		}
	}
	return out, nil
}

// DualCodebookFeedback combines the backbone text/control embedding with Drama 3's
// recursive feedback of only codebooks 0 (semantic) and 1 (primary acoustic) into
// the next-step hidden input vector.
func DualCodebookFeedback(textEmb, q0Emb, q1Emb []float32) ([]float32, error) {
	n := len(textEmb)
	if n == 0 || len(q0Emb) != n || len(q1Emb) != n {
		return nil, fmt.Errorf("drama3: mismatched feedback dims text=%d q0=%d q1=%d", len(textEmb), len(q0Emb), len(q1Emb))
	}
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = textEmb[i] + q0Emb[i] + q1Emb[i]
	}
	return out, nil
}

// CausalConv1d runs a 1D causal convolution (left-padded by dilation*(kernel-1)) on channel-major
// input [cIn, length] with GGUF weight layout [cOut, cIn/groups, kernel] (GGUF dims [kernel, cIn/groups, cOut]).
func CausalConv1d(x []float32, cIn, length int, w, bias []float32, cOut, kernel, stride, dilation, groups int) []float32 {
	if stride <= 0 {
		stride = 1
	}
	if dilation <= 0 {
		dilation = 1
	}
	if groups <= 0 {
		groups = 1
	}
	padLeft := dilation * (kernel - 1)
	outLen := (length+padLeft-dilation*(kernel-1)-1)/stride + 1
	if length == 0 {
		return nil
	}
	out := make([]float32, cOut*outLen)
	cInPerG := cIn / groups
	cOutPerG := cOut / groups
	workers := runtime.GOMAXPROCS(0)
	if workers > cOut {
		workers = cOut
	}
	if workers <= 1 || cOut*outLen*cInPerG < 4096 {
		workers = 1
	}
	var wg sync.WaitGroup
	wg.Add(workers)
	for wIdx := 0; wIdx < workers; wIdx++ {
		start := wIdx * cOut / workers
		end := (wIdx + 1) * cOut / workers
		go func(ocStart, ocEnd int) {
			defer wg.Done()
			for oc := ocStart; oc < ocEnd; oc++ {
				g := oc / cOutPerG
				icStart := g * cInPerG
				bVal := float32(0)
				if len(bias) > oc {
					bVal = bias[oc]
				}
				outBase := oc * outLen
				for t := 0; t < outLen; t++ {
					sum := bVal
					tCenter := t*stride - padLeft
					for icLocal := 0; icLocal < cInPerG; icLocal++ {
						inBase := (icStart + icLocal) * length
						wBase := (oc*cInPerG + icLocal) * kernel
						for k := 0; k < kernel; k++ {
							ti := tCenter + k*dilation
							if ti >= 0 && ti < length {
								sum += x[inBase+ti] * w[wBase+k]
							}
						}
					}
					out[outBase+t] = sum
				}
			}
		}(start, end)
	}
	wg.Wait()
	return out
}

// CausalConvTranspose1d runs a 1D causal transposed convolution upsampling [cIn, length]
// by stride to [cOut, length*stride], trimming right-side causal overhang (kernel - stride).
// GGUF weight layout: [cIn, cOut, kernel] (GGUF dims [kernel, cOut, cIn]).
func CausalConvTranspose1d(x []float32, cIn, length int, w, bias []float32, cOut, kernel, stride int) []float32 {
	if length == 0 || stride <= 0 {
		return nil
	}
	outLen := length * stride
	fullLen := (length-1)*stride + kernel
	out := make([]float32, cOut*outLen)
	for oc := 0; oc < cOut; oc++ {
		if len(bias) > oc && bias[oc] != 0 {
			bVal := bias[oc]
			base := oc * outLen
			for t := 0; t < outLen; t++ {
				out[base+t] = bVal
			}
		}
	}
	// Right-trim overhang = fullLen - outLen = kernel - stride (causal alignment).
	_ = fullLen
	workers := runtime.GOMAXPROCS(0)
	if workers > cOut {
		workers = cOut
	}
	if workers <= 1 || cOut*cIn*length < 4096 {
		workers = 1
	}
	var wg sync.WaitGroup
	wg.Add(workers)
	for wIdx := 0; wIdx < workers; wIdx++ {
		start := wIdx * cOut / workers
		end := (wIdx + 1) * cOut / workers
		go func(ocStart, ocEnd int) {
			defer wg.Done()
			for oc := ocStart; oc < ocEnd; oc++ {
				outBase := oc * outLen
				for ic := 0; ic < cIn; ic++ {
					inBase := ic * length
					wBase := (ic*cOut + oc) * kernel
					for t := 0; t < length; t++ {
						xv := x[inBase+t]
						if xv == 0 {
							continue
						}
						tOut0 := t * stride
						for k := 0; k < kernel; k++ {
							to := tOut0 + k
							if to < outLen {
								out[outBase+to] += xv * w[wBase+k]
							}
						}
					}
				}
			}
		}(start, end)
	}
	wg.Wait()
	return out
}

// RMSNormVec applies RMS normalization (with optional zero-centered gamma: 1+w).
func RMSNormVec(dst, src, w []float32, eps float32, zeroCentered bool) {
	var ss float64
	for _, v := range src {
		ss += float64(v) * float64(v)
	}
	inv := float32(1.0 / math.Sqrt(ss/float64(len(src))+float64(eps)))
	for i, v := range src {
		g := w[i]
		if zeroCentered {
			g += 1.0
		}
		dst[i] = v * inv * g
	}
}

// LayerNormVec applies standard LayerNorm over a vector of length len(src).
func LayerNormVec(dst, src, w, b []float32, eps float32) {
	n := float64(len(src))
	var mean float64
	for _, v := range src {
		mean += float64(v)
	}
	mean /= n
	var vr float64
	for _, v := range src {
		d := float64(v) - mean
		vr += d * d
	}
	inv := float32(1.0 / math.Sqrt(vr/n+float64(eps)))
	m32 := float32(mean)
	for i, v := range src {
		val := (v - m32) * inv
		if len(w) > i {
			val *= w[i]
		}
		if len(b) > i {
			val += b[i]
		}
		dst[i] = val
	}
}

// MatVec computes y[outDim] = W[outDim, inDim] * x[inDim] (GGUF dims [inDim, outDim]).
func MatVec(w []float32, outDim, inDim int, x []float32) []float32 {
	out := make([]float32, outDim)
	workers := runtime.GOMAXPROCS(0)
	if workers > outDim {
		workers = outDim
	}
	if workers <= 1 || outDim*inDim < 32768 {
		for r := 0; r < outDim; r++ {
			row := w[r*inDim : (r+1)*inDim]
			var sum float32
			for c := 0; c < inDim; c++ {
				sum += row[c] * x[c]
			}
			out[r] = sum
		}
		return out
	}
	var wg sync.WaitGroup
	wg.Add(workers)
	for wIdx := 0; wIdx < workers; wIdx++ {
		start := wIdx * outDim / workers
		end := (wIdx + 1) * outDim / workers
		go func(rStart, rEnd int) {
			defer wg.Done()
			for r := rStart; r < rEnd; r++ {
				row := w[r*inDim : (r+1)*inDim]
				var sum float32
				for c := 0; c < inDim; c++ {
					sum += row[c] * x[c]
				}
				out[r] = sum
			}
		}(start, end)
	}
	wg.Wait()
	return out
}

// ApplyRoPEInPlace applies rotary positional embedding over the first rotDim dimensions of each head.
func ApplyRoPEInPlace(vec []float32, heads, headDim, rotDim, pos int, base float64, interleaved bool) {
	if rotDim <= 0 || rotDim > headDim {
		rotDim = headDim
	}
	half := rotDim / 2
	for h := 0; h < heads; h++ {
		hBase := h * headDim
		for i := 0; i < half; i++ {
			freq := 1.0 / math.Pow(base, float64(2*i)/float64(rotDim))
			ang := float64(pos) * freq
			cs, sn := float32(math.Cos(ang)), float32(math.Sin(ang))
			if interleaved {
				x0, x1 := vec[hBase+2*i], vec[hBase+2*i+1]
				vec[hBase+2*i] = x0*cs - x1*sn
				vec[hBase+2*i+1] = x0*sn + x1*cs
			} else {
				x0, x1 := vec[hBase+i], vec[hBase+i+half]
				vec[hBase+i] = x0*cs - x1*sn
				vec[hBase+i+half] = x0*sn + x1*cs
			}
		}
	}
}

// EncodeMonoWAV encodes mono float32 PCM samples in [-1, 1] into a standard 16-bit PCM WAV byte slice.
func EncodeMonoWAV(samples []float32, sampleRate int) []byte {
	if sampleRate <= 0 {
		sampleRate = SampleRateHz
	}
	dataBytes := len(samples) * 2
	buf := make([]byte, 44+dataBytes)
	copy(buf[0:4], "RIFF")
	binary.LittleEndian.PutUint32(buf[4:8], uint32(36+dataBytes))
	copy(buf[8:12], "WAVE")
	copy(buf[12:16], "fmt ")
	binary.LittleEndian.PutUint32(buf[16:20], 16)
	binary.LittleEndian.PutUint16(buf[20:22], 1) // PCM
	binary.LittleEndian.PutUint16(buf[22:24], 1) // mono
	binary.LittleEndian.PutUint32(buf[24:28], uint32(sampleRate))
	binary.LittleEndian.PutUint32(buf[28:32], uint32(sampleRate*2))
	binary.LittleEndian.PutUint16(buf[32:34], 2)
	binary.LittleEndian.PutUint16(buf[34:36], 16)
	copy(buf[36:40], "data")
	binary.LittleEndian.PutUint32(buf[40:44], uint32(dataBytes))
	for i, s := range samples {
		if s > 1 {
			s = 1
		} else if s < -1 {
			s = -1
		}
		v := int16(math.Round(float64(s) * 32767.0))
		binary.LittleEndian.PutUint16(buf[44+i*2:], uint16(v))
	}
	return buf
}
