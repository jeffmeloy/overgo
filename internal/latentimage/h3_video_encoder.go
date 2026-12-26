package latentimage

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/safetensors"
)

// H3Ref2VAVideo encodes planar unit RGB [3,frames,height,width] with the
// video VAE on the host. The result is the normalized posterior mean and
// its [24,time,height/16,width/16] shape. Pictures use H3Ref2VAPictures.
func H3Ref2VAVideo(ctx context.Context, path string, pixels []float32, frames, height, width int) ([]float32, []int, error) {
	return h3Ref2VAVideo(ctx, path, pixels, frames, height, width, false)
}

// H3Ref2VAVideoDevice runs H3Ref2VAVideo's causal encoder on CUDA. The
// checkpoint, chunk boundaries, tile blending and output layout are shared.
func H3Ref2VAVideoDevice(ctx context.Context, path string, pixels []float32, frames, height, width int) ([]float32, []int, error) {
	return h3Ref2VAVideo(ctx, path, pixels, frames, height, width, true)
}

func h3Ref2VAVideo(ctx context.Context, path string, pixels []float32, frames, height, width int, device bool) (_ []float32, _ []int, err error) {
	if err := context.Cause(ctx); err != nil {
		return nil, nil, err
	}
	h, w, err := media.PatchGrid(height, width, h3VAEStride)
	if err != nil || min(w, h, frames) < 2 || media.ValidatePlanarVideo(pixels, 3, frames, height, width) != nil {
		return nil, nil, errors.New("H3 VAE: expected multiple RGB frames with sides divisible by 16 and at least 32")
	}
	for _, x := range pixels {
		if !(x >= 0 && x <= 1) {
			return nil, nil, errors.New("H3 VAE: expected finite RGB values in [0,1]")
		}
	}
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, nil, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	e := h3VideoEncoder{ctx: ctx, source: source, weights: make(map[string][]float32)}
	mean, std := e.read("latents_mean", h3VAEChannels), e.read("latents_std", h3VAEChannels)
	if err := errors.Join(e.err, media.ValidateChannelMoments(mean, std, h3VAEChannels)); err != nil {
		return nil, nil, err
	}
	var latent []float32
	if device {
		latent, err = e.deviceChunks(path, pixels, frames, h, w)
	} else {
		latent, err = h3VideoChunks(pixels, frames, h, w, e.encode)
	}
	if err != nil {
		return nil, nil, err
	}
	positions := len(latent) / h3VAEChannels
	if err := media.NormalizePlanarChannelsInto(latent, latent, mean, std, h3VAEChannels, positions); err != nil {
		return nil, nil, err
	}
	if !checked.AllFinite32(latent) {
		return nil, nil, errors.New("H3 VAE: nonfinite video latent")
	}
	if err := context.Cause(ctx); err != nil {
		return nil, nil, err
	}
	return latent, []int{h3VAEChannels, positions / (w * h), h, w}, nil
}

// ComfyUI 892d255e7, MiniMaxH3VideoVAE.encode_temporal. Each independent
// 17-frame chunk makes five tokens. Dropping three from the concatenation
// leaves only two in the last chunk. Causality lets us stop that chunk at
// pixel frame four, repeating its last available frame if needed.
func h3VideoChunks(pixels []float32, frames, h, w int, encode func(h3Volume) ([]float32, error)) ([]float32, error) {
	chunks := 1 + (frames-1)/h3RunFrames
	tokens := (chunks-1)*h3RunLatents + h3HeadLatents
	latent := make([]float32, h3VAEChannels*tokens*h*w)
	tw, th := min(w, h3VAETile)*h3VAEStride, min(h, h3VAETile)*h3VAEStride
	width, height := w*h3VAEStride, h*h3VAEStride
	// Both encoders finish reading the tile before the next crop begins.
	var crop []float32
	for chunk := range chunks {
		n, keep := h3RunFrames, h3RunLatents
		if chunk == chunks-1 {
			n, keep = h3HeadFrames, h3HeadLatents
		}
		if chunk == 0 {
			crop = make([]float32, 3*n*th*tw)
		}
		tile := h3Volume{crop[:3*n*th*tw], 3, n, th, tw}
		z, err := h3BlendTiles(w, h, h3VAETile, 1, h3VAEChannels*keep, func(x, y int) ([]float32, error) {
			for c := range 3 {
				for t := range n {
					frame := min(chunk*h3RunFrames+t, frames-1)
					for j := range th {
						src := ((c*frames+frame)*height+y*h3VAEStride+j)*width + x*h3VAEStride
						dst := ((c*n+t)*th + j) * tw
						for i, v := range pixels[src : src+tw] {
							// ComfyUI enters the VAE at [-1,1]. Keep the F32
							// rounding on both sides of _normalize_pixels.
							signed := float32(2*v - 1)
							unit := (signed + 1) * 0.5
							tile.data[dst+i] = (unit - h3VAEImageMean[c]) / h3VAEImageStd[c]
						}
					}
				}
			}
			return encode(tile)
		})
		if err != nil {
			return nil, err
		}
		if err := media.CopyPlanarFrames(latent, tokens, chunk*h3RunLatents, z, keep, 0, h3VAEChannels, keep, w*h); err != nil {
			return nil, err
		}
	}
	return latent, nil
}

type h3Volume struct {
	data       []float32
	c, t, h, w int
}

// Keep only the encoder tensors, promoted once for all chunks and tiles.
type h3VideoEncoder struct {
	ctx     context.Context
	source  *safetensors.Source
	weights map[string][]float32
	err     error
}

func (e *h3VideoEncoder) read(name string, shape ...uint64) []float32 {
	if e.err != nil {
		return nil
	}
	if e.err = context.Cause(e.ctx); e.err != nil {
		return nil
	}
	if w := e.weights[name]; w != nil {
		return w
	}
	e.weights[name], e.err = e.weight(name, shape)
	return e.weights[name]
}

func (e *h3VideoEncoder) weight(name string, shape []uint64) ([]float32, error) {
	t := e.source.Tensors[name]
	if t.DType != "F16" || !slices.Equal(t.Shape, shape) {
		return nil, fmt.Errorf("H3 VAE: expected %s F16%v, got %s%v", name, shape, t.DType, t.Shape)
	}
	return safetensors.ReadF32(t)
}

func (e *h3VideoEncoder) encode(input h3Volume) ([]float32, error) {
	z := h3EncoderLayers(input, e.norm, e.conv, func(x, y h3Volume) h3Volume {
		if e.err != nil {
			return h3Volume{}
		}
		for i, v := range y.data {
			x.data[i] += v
		}
		return x
	})
	if e.err != nil {
		return nil, e.err
	}
	return z.data[:len(z.data)/2], nil
}

// Group statistics are local to a single frame, even at a temporal stride.
func (e *h3VideoEncoder) norm(name string, x h3Volume) h3Volume {
	weight, bias := e.read(name+".weight", uint64(x.c)), e.read(name+".bias", uint64(x.c))
	if e.err != nil {
		return h3Volume{}
	}
	plane, channels := x.h*x.w, x.c/h3EncoderGroups
	y := x
	y.data = make([]float32, len(x.data))
	hostmath.ParallelRangeF64(h3EncoderGroups*x.t, channels*plane, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			base := row / x.t * channels
			var sum, squares float64
			for c := base; c < base+channels; c++ {
				at := (c*x.t + row%x.t) * plane
				for _, v := range x.data[at : at+plane] {
					sum += float64(v)
					squares += float64(v) * float64(v)
				}
			}
			n := float64(plane * channels)
			mean := sum / n
			inv := 1 / math.Sqrt(max(0, squares/n-mean*mean)+h3EncoderEps)
			for c := base; c < base+channels; c++ {
				at := (c*x.t + row%x.t) * plane
				for i, v := range x.data[at : at+plane] {
					z := float32((float64(v)-mean)*inv)*weight[c] + bias[c]
					y.data[at+i] = float32(hostmath.SiLU(float64(z)))
				}
			}
		}
	})
	return y
}

func (e *h3VideoEncoder) conv(name string, x h3Volume, out uint64, kernel, spatial, temporal int) h3Volume {
	k := uint64(kernel)
	weight := e.read(name+".weight", out, uint64(x.c), k, k, k)
	bias := e.read(name+".bias", out)
	if e.err != nil {
		return h3Volume{}
	}
	y := h3Volume{c: int(out), t: (x.t-1)/temporal + 1, h: x.h / spatial, w: x.w / spatial}
	y.data = make([]float32, y.c*y.t*y.h*y.w)
	if kernel > 1 {
		rows := h3ReflectRows(x.w, x.h, spatial)
		padded := make([]float32, x.c*x.t*len(rows))
		for p := range x.c * x.t {
			src := x.data[p*x.h*x.w:]
			for i, j := range rows {
				padded[p*len(rows)+i] = src[j]
			}
		}
		x.data, x.h, x.w = padded, x.h+3-spatial, x.w+3-spatial
	}
	e.err = hostmath.CausalConv3DInto(y.data, x.data, nil, weight, bias, 0, hostmath.Conv3DShape{
		CIn: x.c, COut: y.c, InT: x.t, InH: x.h, InW: x.w, KT: kernel, KH: kernel, KW: kernel,
		PadT: kernel / 2, StrideT: temporal, StrideH: spatial, StrideW: spatial,
	})
	return y
}
