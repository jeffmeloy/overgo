// Package attentiontest replays sampled SageAttention rows for kernel and model tests.
package attentiontest

import (
	"math"
	"math/rand/v2"
	"slices"

	"overgo/internal/tensor/dtype"
	"overgo/internal/tensorstats"
)

const (
	// Width counts channels in a head of attention_sage_128_f32.
	Width = 128
	// Tile counts tokens in an online softmax update.
	Tile    = 64
	fp8Max  = 448
	int8Max = 127
)

const (
	// Exact evaluates unquantized attention in F64.
	Exact = iota
	// Global uses the deployed sequence-wide V scale per channel.
	Global
	// Local recomputes that scale on each tile.
	Local
	// Mean centers each tile on its channel means before scaling.
	Mean
	// Midpoint centers each channel between the tile extrema.
	Midpoint
	// Median centers each channel on its tile median.
	Median
	// RawKey omits K smoothing and retains global V scaling.
	RawKey
	// Rotated applies a signed Hadamard transform to Q and centered K.
	Rotated
	// Count includes the unquantized reference and the incumbent.
	Count
)

// Names identifies the reference and each replay in test output.
var Names = [Count]string{"exact", "global", "tile", "mean", "midpoint", "median", "raw-key", "signed-hadamard"}

// Vector holds one head at one token.
type Vector [Width]float32

// Sample reports one sampled query over every visible key.
type Sample struct {
	Output, ValueOnly       [Width]float64
	Variation, TopMass, Tau float64
	Ranked                  bool
}

// Row holds the same query under all the alternatives.
type Row [Count]Sample

// DeviceEstimate is the incumbent with FP22 partials instead of F32
// partials. It is a diagnostic, never an input to candidate ranking.
type DeviceEstimate [Width]float64

func fp8(x float32) float32 {
	return dtype.F8E4M3ToFloat32(dtype.Float32ToF8E4M3(x))
}

// rotate applies the same signed orthonormal transform to both operands.
func rotate(x *Vector, signs *Vector) {
	for i, sign := range signs {
		x[i] *= sign
	}
	for d := 1; d < Width; d *= 2 {
		for start := 0; start < Width; start += 2 * d {
			for j := start; j < start+d; j++ {
				x[j], x[j+d] = x[j]+x[j+d], x[j]-x[j+d]
			}
		}
	}
	for i := range x {
		x[i] /= float32(math.Sqrt(Width))
	}
}

// rounded keeps integer codes and scales separate until after Q.K,
// preserving each token's scale group even for a single sampled query.
func rounded(rows []Vector, center Vector, rotateBoth bool) ([]Vector, []float32) {
	result := slices.Clone(rows)
	var signs Vector
	if rotateBoth {
		draws := rand.New(rand.NewPCG(Width, Tile))
		for i := range signs {
			signs[i] = float32(2*draws.IntN(2) - 1)
		}
	}
	var scales []float32
	for block := range slices.Chunk(result, Tile) {
		var peak float32
		for i := range block {
			for ch := range center {
				block[i][ch] -= center[ch]
			}
			if rotateBoth {
				rotate(&block[i], &signs)
			}
			for _, x := range block[i] {
				peak = max(peak, x, -x)
			}
		}
		scale := max(peak, 1e-20) / int8Max
		scales = append(scales, scale)
		for i := range block {
			for ch, x := range block[i] {
				block[i][ch] = float32(math.RoundToEven(float64(x / scale)))
			}
		}
	}
	return result, scales
}

// average follows sage_block_stats_f32 then sage_channel_stats_f32.
// A single wide sum can move an INT8 code across its rounding boundary.
func average(rows []Vector) (mean Vector) {
	for block := range slices.Chunk(rows, Tile) {
		var sum Vector
		for i := range block {
			for ch, x := range block[i] {
				sum[ch] += x
			}
		}
		for ch, x := range sum {
			mean[ch] += x
		}
	}
	for ch := range mean {
		mean[ch] /= float32(len(rows))
	}
	return mean
}

// KeyError measures the score error due to K alone and the diagonal
// estimate from the same residuals. The latter drops cross-channel terms.
// Charging one residual pass and one profile read per query is optimistic.
type KeyError struct {
	Diagonal [Width]float64
	Measured []float64
}

// Estimate applies a frozen per-channel residual profile to a new query.
func (e KeyError) Estimate(query Vector) float64 {
	var score float64
	for ch, x := range query {
		score += float64(x) * float64(x) * e.Diagonal[ch]
	}
	return score / Width
}

// Sensitivity computes the MACaQ-style query-weighted reconstruction loss.
// The actual dot product remains an offline control.
func Sensitivity(q, k []Vector) KeyError {
	center := average(k)
	quant, scale := rounded(k, center, false)
	e := KeyError{Measured: make([]float64, len(q))}
	for i := range k {
		var residual [Width]float64
		for ch, x := range k[i] {
			r := float64(x) - float64(center[ch]) - float64(quant[i][ch]*scale[i/Tile])
			e.Diagonal[ch] += r * r / float64(len(k))
			residual[ch] = r
		}
		for j := range q {
			var dot float64
			for ch, x := range q[j] {
				dot += float64(x) * residual[ch]
			}
			e.Measured[j] += dot * dot / (Width * float64(len(k)))
		}
	}
	return e
}

// scores stores one row, never the square attention matrix.
func scores(q Vector, k []Vector, masked []bool, queryScale float32, keyScales []float32) []float64 {
	out := make([]float64, len(k))
	for i := range k {
		if masked != nil && masked[i] {
			out[i] = math.Inf(-1)
			continue
		}
		var dot float64
		for ch, x := range q {
			dot += float64(x) * float64(k[i][ch])
		}
		if keyScales == nil {
			out[i] = dot * math.Log2E / math.Sqrt(Width)
		} else {
			// Each INT8 product and their sum fit exactly. Preserve
			// the kernel's F32 scaling order before rounding P to FP8.
			scale := queryScale * keyScales[i/Tile] * (1 / float32(math.Sqrt(Width)))
			out[i] = float64(float32(dot) * scale * math.Log2E)
		}
	}
	return out
}

// distribution normalizes unrounded scores. An empty row has zero mass.
func distribution(logits []float64) []float64 {
	p := make([]float64, len(logits))
	peak := slices.Max(logits)
	if math.IsInf(peak, -1) {
		return p
	}
	var mass float64
	for i, x := range logits {
		p[i] = math.Exp2(x - peak)
		mass += p[i]
	}
	for i := range p {
		p[i] /= mass
	}
	return p
}

// top keeps one tile's worth of tokens, breaking ties by original position.
func top(p []float64) []int {
	ids := make([]int, 0, Tile)
	for i, mass := range p {
		if mass == 0 || len(ids) == Tile && mass <= p[ids[Tile-1]] {
			continue
		}
		if len(ids) == Tile {
			ids = ids[:Tile-1]
		}
		pos, _ := slices.BinarySearchFunc(ids, mass, func(id int, x float64) int {
			if p[id] >= x {
				return -1
			}
			return 1
		})
		ids = slices.Insert(ids, pos, i)
	}
	return ids
}

// compare bounds Kendall's quadratic work by twice the tile width.
// TopMass is the fraction of exact top mass also in the candidate top set.
func compare(p, base []float64) Sample {
	var result Sample
	for i, x := range p {
		result.Variation += math.Abs(x-base[i]) / 2
	}
	a, b := top(base), top(p)
	both := slices.Clone(b)
	var mass float64
	for _, id := range a {
		mass += base[id]
		if slices.Contains(b, id) {
			result.TopMass += base[id]
		} else {
			both = append(both, id)
		}
	}
	if mass > 0 {
		result.TopMass /= mass
	}
	x, y := make([]float64, len(both)), make([]float64, len(both))
	for i, id := range both {
		x[i], y[i] = p[id], base[id]
	}
	rank, ok := tensorstats.KendallTauB(x, y)
	result.Tau, result.Ranked = rank.Tau, ok
	return result
}
