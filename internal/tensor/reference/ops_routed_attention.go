package reference

import (
	"errors"
	"math"
	"slices"

	"overgo/internal/tensor"
)

// routedAttention is a routed attention as tensor.RoutedAttention defines it, in float64: the definition the card's
// kernels are held to. Scores are in bits, as the reference this follows holds them, so its threshold's small constant
// means what it means there.
func routedAttention(shape tensor.Shape, query, key, value Value, attributes tensor.AttentionAttributes) (Value, error) {
	routed := attributes.Routed
	width, heads, tokens := int(query.Shape.Dims[0]), int(query.Shape.Dims[1]), int(query.Shape.Dims[2])
	if query.Shape.Rank != 3 || query.Shape != key.Shape || query.Shape != value.Shape || width <= 0 || heads <= 0 || tokens <= 0 {
		return Value{}, errors.New("invalid routed attention dimensions")
	}
	const block = tensor.RoutedAttentionBlock
	blocks := (tokens + block - 1) / block
	scale := float64(attributes.Scale) * math.Log2E
	at := func(v Value, token, head int) []float32 {
		offset := (token*heads + head) * width
		return v.Data[offset : offset+width]
	}
	output := make([]float32, len(query.Data))
	means, centroids := make([][]float64, blocks), make([][]float64, blocks)
	sums, lengths := make([][]float64, blocks), make([]float64, blocks)
	for head := range heads {
		center, spread := make([]float64, width), make([]float64, width)
		for b := range blocks {
			means[b], centroids[b], sums[b] = make([]float64, width), make([]float64, width), make([]float64, width)
			first, end := b*block, min(tokens, (b+1)*block)
			lengths[b] = float64(end - first)
			for token := first; token < end; token++ {
				q, k, v := at(query, token, head), at(key, token, head), at(value, token, head)
				for c := range width {
					means[b][c] += float64(k[c]) / lengths[b]
					centroids[b][c] += float64(q[c]) / lengths[b]
					sums[b][c] += float64(v[c])
				}
			}
			for c := range width {
				center[c] += means[b][c] / float64(blocks)
			}
		}
		// Centring the keys moves every score of a row by one constant, which a softmax does not see.
		for b := range blocks {
			for c := range width {
				means[b][c] -= center[c]
				spread[c] += means[b][c] * means[b][c] / float64(blocks)
			}
		}
		for qb := range blocks {
			centroid := centroids[qb]
			var variance float64
			for c := range width {
				variance += centroid[c] * centroid[c] * spread[c]
			}
			deviation := math.Sqrt(variance*scale*scale + 1e-6)
			sink := qb >= int(routed.SinkQueryBlocks[0]) && qb < int(routed.SinkQueryBlocks[1])
			exact, pooled := make([]bool, blocks), make([]float64, blocks)
			for kb := range blocks {
				for c := range width {
					pooled[kb] += centroid[c] * means[kb][c] * scale
				}
				exact[kb] = sink || pooled[kb] > float64(routed.Tau)*deviation || kb+1 >= qb && kb <= qb+1 || kb < int(routed.SinkKeyBlocks)
			}
			// The tail every row of the block shares: a term a pooled block, its score, its rows and its summed values.
			var scores, weights []float64
			var terms [][]float64
			for kb := range blocks {
				if !exact[kb] {
					scores, weights, terms = append(scores, pooled[kb]), append(weights, lengths[kb]), append(terms, sums[kb])
				}
			}
			var read []int
			for kb := range blocks {
				for k := kb * block; exact[kb] && k < min(tokens, (kb+1)*block); k++ {
					read = append(read, k)
				}
			}
			for token := qb * block; token < min(tokens, (qb+1)*block); token++ {
				own := make([]float64, len(read))
				for i, k := range read {
					for c, x := range at(key, k, head) {
						own[i] += float64(at(query, token, head)[c]) * (float64(x) - center[c]) * scale
					}
				}
				top := math.Inf(-1)
				if len(own) > 0 {
					top = slices.Max(own)
				}
				if len(scores) > 0 {
					top = max(top, slices.Max(scores))
				}
				var total float64
				out := make([]float64, width)
				for i, k := range read {
					p := math.Exp2(own[i] - top)
					total += p
					for c, x := range at(value, k, head) {
						out[c] += p * float64(x)
					}
				}
				for i, score := range scores {
					p := math.Exp2(score - top)
					total += p * weights[i]
					for c, x := range terms[i] {
						out[c] += p * x
					}
				}
				row := output[(token*heads+head)*width:]
				for c := range width {
					row[c] = float32(out[c] / total)
				}
			}
		}
	}
	return Value{Shape: shape, Data: output}, nil
}
