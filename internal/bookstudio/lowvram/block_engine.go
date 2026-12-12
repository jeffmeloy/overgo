package lowvram

import (
	"context"
	"fmt"
	"math"
)

// QuantizedBlock represents one transformer block stored in compact INT8 weights
// with per-output-row scales plus residual F32 projection math and optional stacked LoRAs.
type QuantizedBlock struct {
	Index    int
	Dim      int
	Weights  []int8    // Dim x Dim row-major quantized weights
	Scales   []float32 // Dim per-row dequant scales
	Adapters []LowRankAdapter
}

// ForwardResidual runs y = x + (dequant(W)*x + sum_k LoRA_k(x)) in place into out.
func (b *QuantizedBlock) ForwardResidual(x, out []float32) error {
	if len(x) != b.Dim || len(out) != b.Dim {
		return fmt.Errorf("block %d dim mismatch: x=%d out=%d want=%d", b.Index, len(x), len(out), b.Dim)
	}
	for r := 0; r < b.Dim; r++ {
		row := b.Weights[r*b.Dim : (r+1)*b.Dim]
		var acc float32
		for c := 0; c < b.Dim; c++ {
			acc += float32(row[c]) * x[c]
		}
		out[r] = x[r] + acc*b.Scales[r]
	}
	if len(b.Adapters) > 0 {
		if err := ApplyLowRankAdd(x, out, b.Adapters); err != nil {
			return err
		}
	}
	return nil
}

// RunStreamedForward executes a full N-block residual stack through BlockStreamer under budgetBytes,
// guaranteeing bit-identical outputs across every VRAM tier (8 GB streamed vs 48 GB resident).
func RunStreamedForward(ctx context.Context, streamer *BlockStreamer[*QuantizedBlock], input []float32) ([]float32, error) {
	cur := append([]float32(nil), input...)
	next := make([]float32, len(input))
	err := streamer.ForEachBlock(ctx, func(idx int, blk *QuantizedBlock) error {
		if err := blk.ForwardResidual(cur, next); err != nil {
			return err
		}
		cur, next = next, cur
		return nil
	})
	if err != nil {
		return nil, err
	}
	return cur, nil
}

// DecodeTiledVolume runs decodeTile across all overlapping spatial+temporal tiles from PlanVAETiles
// and blends them with smooth cosine feathering into a single (frames x height x width x channels) buffer.
func DecodeTiledVolume(
	ctx context.Context,
	width, height, frames, channels int,
	tiles []TileWindow,
	decodeTile func(ctx context.Context, tw TileWindow) ([]float32, error),
) ([]float32, error) {
	totalVox := frames * height * width
	accum := make([]float32, totalVox*channels)
	weightSum := make([]float32, totalVox)

	for _, tw := range tiles {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		tileOut, err := decodeTile(ctx, tw)
		if err != nil {
			return nil, fmt.Errorf("decode tile (%d,%d,%d): %w", tw.TStart, tw.Y, tw.X, err)
		}
		wantLen := tw.TFrames * tw.H * tw.W * channels
		if len(tileOut) != wantLen {
			return nil, fmt.Errorf("tile len=%d, want %d", len(tileOut), wantLen)
		}
		hasLeftX := tw.X > 0
		hasRightX := tw.X+tw.W < width
		hasTopY := tw.Y > 0
		hasBotY := tw.Y+tw.H < height
		hasPrevT := tw.TStart > 0
		hasNextT := tw.TStart+tw.TFrames < frames

		for lt := 0; lt < tw.TFrames; lt++ {
			wt := FeatherWeight1D(lt, tw.TFrames, tw.OverlapT, hasPrevT, hasNextT)
			gt := tw.TStart + lt
			for ly := 0; ly < tw.H; ly++ {
				wy := FeatherWeight1D(ly, tw.H, tw.OverlapY, hasTopY, hasBotY)
				gy := tw.Y + ly
				wty := wt * wy
				for lx := 0; lx < tw.W; lx++ {
					wx := FeatherWeight1D(lx, tw.W, tw.OverlapX, hasLeftX, hasRightX)
					w := wty * wx
					gx := tw.X + lx

					gVox := (gt*height+gy)*width + gx
					lBase := ((lt*tw.H+ly)*tw.W + lx) * channels
					gBase := gVox * channels
					weightSum[gVox] += w
					for c := 0; c < channels; c++ {
						accum[gBase+c] += tileOut[lBase+c] * w
					}
				}
			}
		}
	}

	for v := 0; v < totalVox; v++ {
		w := weightSum[v]
		if w == 0 || math.IsNaN(float64(w)) {
			continue
		}
		inv := 1.0 / w
		base := v * channels
		for c := 0; c < channels; c++ {
			accum[base+c] *= inv
		}
	}
	return accum, nil
}
