package attentiontest

import (
	"math"
	"slices"
)

func scales(v []Vector, center Vector) (scale Vector) {
	for i := range v {
		for ch, x := range v[i] {
			d := x - center[ch]
			scale[ch] = max(scale[ch], d, -d)
		}
	}
	for i := range scale {
		scale[i] = max(scale[i], 1e-20) / fp8Max
	}
	return scale
}

// centerOf excludes padding from the last tile, including for the median.
func centerOf(block []Vector, trial int) (center Vector) {
	switch trial {
	case Mean:
		return average(block)
	case Midpoint, Median:
		var channel [Tile]float32
		data := channel[:len(block)]
		for ch := range center {
			for i := range block {
				data[i] = block[i][ch]
			}
			if trial == Midpoint {
				center[ch] = (slices.Min(data) + slices.Max(data)) / 2
			} else {
				slices.Sort(data)
				center[ch] = (data[(len(data)-1)/2] + data[len(data)/2]) / 2
			}
		}
	}
	return center
}

type online struct {
	peak      float64
	mass      float32
	numerator Vector
	device    Vector
}

// adaProduct models the alignment inside each half of an m16n8k32.
// The shared exponent is the largest of the previous partial's exponent
// and the sums of operand exponents, before normalizing products. For
// example 448*448 starts at 2^16, but its normalized sum is in 2^17.
// TestWanScaleCalibrationSeparatesFitAndHeldOutCaptures probes both
// alignments on device. Only the diagnostic uses this hardware model.
func adaProduct(partial *Vector, p []float32, v []Vector) {
	const fraction = 13
	const lowBits = (1 << (23 - fraction)) - 1
	for ch, acc := range partial {
		_, peak := math.Frexp(float64(acc))
		if acc == 0 {
			peak = math.MinInt
		}
		var terms [16]float64
		for j, a := range p {
			b := v[j][ch]
			if a != 0 && b != 0 {
				_, ea := math.Frexp(float64(a))
				_, eb := math.Frexp(float64(b))
				peak = max(peak, ea+eb-1)
				terms[j] = float64(a * b)
			}
		}
		if peak == math.MinInt {
			continue
		}
		unit := math.Ldexp(1, peak-1-fraction)
		sum := math.Trunc(float64(acc) / unit)
		for _, x := range terms[:len(p)] {
			sum += math.Trunc(x / unit)
		}
		partial[ch] = math.Float32frombits(math.Float32bits(float32(sum*unit)) &^ lowBits)
	}
}

// add restores the unrounded tile mass times the center. Adding the center
// once at the end would be wrong when it changes between tiles.
func (o *online) add(logits, exact []float64, codes []Vector, scale, center Vector, s *Sample, incumbent bool) {
	next := max(o.peak, slices.Max(logits))
	if math.IsInf(next, -1) {
		return
	}
	alpha := float32(math.Exp2(float64(float32(o.peak - next))))
	var tileMass float32
	var product, partial Vector
	var probabilities [Tile]float32
	for i, x := range logits {
		p := float32(math.Exp2(float64(float32(x - next))))
		tileMass += p
		prob := fp8(p * fp8Max)
		probabilities[i] = prob
		for ch, code := range codes[i] {
			product[ch] += prob * code
			s.ValueOnly[ch] += exact[i] * float64(code*scale[ch]+center[ch])
		}
	}
	if incumbent {
		for start := 0; start < len(codes); start += 16 {
			end := min(start+16, len(codes))
			adaProduct(&partial, probabilities[start:end], codes[start:end])
		}
	}
	o.peak, o.mass = next, alpha*o.mass+tileMass
	for ch, x := range product {
		o.numerator[ch] = alpha*o.numerator[ch] + scale[ch]*x/fp8Max + tileMass*center[ch]
		if incumbent {
			o.device[ch] = alpha*o.device[ch] + partial[ch]
		}
	}
}

// Replay compares fixed Q/K with five V encodings, then reuses global
// V for the two Q/K probes. No sample changes the quantization groups.
func Replay(q, k, v []Vector, rows []int, masked []bool) ([]Row, []DeviceEstimate) {
	results := make([]Row, len(rows))
	device := make([]DeviceEstimate, len(rows))
	base := make([][]float64, len(rows))
	for i, r := range rows {
		base[i] = distribution(scores(q[r], k, masked, 0, nil))
		for j, p := range base[i] {
			for ch, x := range v[j] {
				results[i][Exact].Output[ch] += p * float64(x)
			}
		}
	}
	keyMean := average(k)
	var logits [][]float64
	global := scales(v, Vector{})
	codes := make([]Vector, Tile)
	for trial := Global; trial < Count; trial++ {
		if trial == Global || trial == RawKey || trial == Rotated {
			anchor := keyMean
			if trial == RawKey {
				anchor = Vector{}
			}
			q8, qs := rounded(q, Vector{}, trial == Rotated)
			k8, ks := rounded(k, anchor, trial == Rotated)
			logits = make([][]float64, len(rows))
			for i, r := range rows {
				logits[i] = scores(q8[r], k8, masked, qs[r/Tile], ks)
				results[i][trial] = compare(distribution(logits[i]), base[i])
			}
		} else {
			for i := range rows {
				s := results[i][Global]
				results[i][trial] = Sample{Variation: s.Variation, TopMass: s.TopMass, Tau: s.Tau, Ranked: s.Ranked}
			}
		}
		states := make([]online, len(rows))
		for i := range states {
			states[i].peak = math.Inf(-1)
		}
		start := 0
		for block := range slices.Chunk(v, Tile) {
			end := start + len(block)
			center := centerOf(block, trial)
			scale := global
			if trial >= Local && trial <= Median {
				scale = scales(block, center)
			}
			for j := range block {
				for ch, x := range block[j] {
					codes[j][ch] = fp8((x - center[ch]) / scale[ch])
				}
			}
			for i := range rows {
				states[i].add(logits[i][start:end], base[i][start:end], codes[:len(block)], scale, center, &results[i][trial], trial == Global)
			}
			start = end
		}
		for i, s := range states {
			if s.mass > 0 {
				for ch, x := range s.numerator {
					results[i][trial].Output[ch] = float64(x / s.mass)
					if trial == Global {
						device[i][ch] = float64(s.device[ch] * global[ch] / (s.mass * fp8Max))
					}
				}
			}
		}
	}
	return results, device
}

// Loss sums squared error against exact attention for both branches
// separately from the classifier-free guidance sensitivity probe.
type Loss struct{ Output, Guided [Count]float64 }

// Add uses the captured order (unconditional then conditional) before squaring.
func (l *Loss) Add(uncond, cond *Row, gain float64) {
	for trial := Global; trial < Count; trial++ {
		for ch := range Width {
			a := uncond[trial].Output[ch] - uncond[Exact].Output[ch]
			b := cond[trial].Output[ch] - cond[Exact].Output[ch]
			guided := a + gain*(b-a)
			l.Output[trial] += a*a + b*b
			l.Guided[trial] += guided * guided
		}
	}
}

// Improves requires a strict output win and no increase in guided error.
func (l Loss) Improves(trial int) bool {
	return l.Output[trial] < l.Output[Global] && l.Guided[trial] <= l.Guided[Global]
}

// Select ranks candidates using only the two fit captures. Each
// workflow has one vote regardless of length or output magnitude.
func Select(first, second Loss) int {
	winner, best := Global, 2.0
	for trial := Local; trial < Count; trial++ {
		if first.Improves(trial) && second.Improves(trial) {
			score := first.Output[trial]/first.Output[Global] + second.Output[trial]/second.Output[Global]
			if score < best {
				winner, best = trial, score
			}
		}
	}
	return winner
}
