package latentvideo

import (
	"errors"

	"overgo/internal/checked"
)

// KeyframeTiles blends the first 24 planar channels of each encoded tile.
// MiniMaxH3VideoVAE::encode at 532d2c15 discards log variance before
// runtime/tiling.cpp merges the tiles. The second half of the canvas
// remains available for the full-frame Philox draw in h3Keyframe.
func (FL2VAProfile) KeyframeTiles(w, h, tile int, run func(x, y int) ([]float32, error)) ([]float32, error) {
	const channels = 2 * fl2vaChannels
	if _, ok := checked.ProductInt(w, h, channels, 4); !ok || min(w, h, tile) < 2 || run == nil {
		return nil, errors.New("FL2VA: invalid keyframe tile geometry")
	}
	tw, th := min(w, tile), min(h, tile)
	if w == tw && h == th {
		return run(0, 0)
	}
	xs, ys := fl2vaAxis(w, tw), fl2vaAxis(h, th)
	moments := make([]float32, channels*w*h)
	for _, y := range ys {
		for _, x := range xs {
			data, err := run(x.start, y.start)
			if err != nil {
				return nil, err
			}
			if err := checked.Length(data, channels, tw, th); err != nil {
				return nil, err
			}
			// The encoder merges in latent cells. Sample the decoder's
			// smootherstep at each cell's left and top edge.
			for c := range fl2vaChannels {
				for j := range th {
					wy := y.weight[j*fl2vaStride]
					src := (c*th + j) * tw
					dst := (c*h+y.start+j)*w + x.start
					for i := range tw {
						moments[dst+i] += x.weight[i*fl2vaStride] * wy * data[src+i]
					}
				}
			}
		}
	}
	return moments, nil
}
