package drama3

import (
	"fmt"
	"math"
)

// Snake1dInPlace applies the periodic Snake activation used throughout ModifiedDAC:
//
//	y[c, t] = x[c, t] + (1 / alpha[c]) * sin^2(alpha[c] * x[c, t])
//
// Layout: x is channel-major [channels * length], alpha is [channels].
// Near-zero alpha values gracefully degrade to identity (lim_{a->0} sin^2(ax)/a = 0).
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
