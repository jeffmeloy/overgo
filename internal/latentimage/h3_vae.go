package latentimage

import (
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"math"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/quant"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/torchrng"
)

// MiniMaxH3ImageVAE in ComfyUI's comfy/ldm/minimax/vae.py uses these
// channel statistics even when the FP16 checkpoint omits the buffers.
const (
	h3VAEChannels = h3Channels
	h3VAEStride   = h3Stride
	h3VAETile     = 256 / h3VAEStride
)

var (
	h3VAEImageMean = [3]float32{0.485, 0.456, 0.406}
	h3VAEImageStd  = [3]float32{0.229, 0.224, 0.225}
	h3VAEMean      = [h3VAEChannels]float32{
		0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
		-0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
		-0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
		-0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
		-0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
		-0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
	}
	h3VAEStd = [h3VAEChannels]float32{
		1.2223774194717407, 1.2767263650894165, 1.68317747116088865, 1.7549455165863037,
		1.5636216402053833, 2.194143533706665, 0.96531379222869875, 1.05698859691619875,
		0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
		0.7996809482574463, 0.44988900423049925, 0.7197399735450745, 0.69362932443618775,
		2.961095094680786, 2.7694199085235595, 3.0496184825897215, 2.1088054180145265,
		3.276226282119751, 3.1627357006073, 2.28168129920959475, 2.6127843856811525,
	}
)

// H3VAEOptions selects the codec for a still. BudgetBytes limits device
// allocations for each direction in addition to the active driver budget.
// Zero uses the available device memory. Only the decoder has attention.
type H3VAEOptions struct {
	Tiled, FlashAttention bool
	BudgetBytes           uint64
}

// decode returns planar unit RGB before PNG clipping and quantization.
func (codec H3VAEOptions) decode(ctx context.Context, path string, latent []float32, width, height int) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	h, w, err := media.PatchGrid(height, width, h3VAEStride)
	_, fits := checked.ProductInt(width, height, 3, 4)
	if err != nil {
		return nil, err
	}
	if !fits || checked.Length(latent, h3VAEChannels, h, w) != nil || !checked.AllFinite32(latent) {
		return nil, fmt.Errorf("H3 VAE: invalid latent of length %d for %dx%d", len(latent), width, height)
	}
	frames, err := codec.run(ctx, path, w, h, false, nil, 1, func(dst []float32, _, x, y, tw, th int) {
		for j := range th {
			for i := range tw {
				for c := range h3VAEChannels {
					v := latent[(c*h+y+j)*w+x+i]
					dst[(j*tw+i)*h3VAEChannels+c] = v*h3VAEStd[c] + h3VAEMean[c]
				}
			}
		}
	})
	if err != nil {
		return nil, err
	}
	pixels := frames[0]
	for i, v := range pixels {
		c := i / (height * width)
		pixels[i] = v*h3VAEImageStd[c] + h3VAEImageMean[c]
	}
	return pixels, nil
}

func h3Encode(ctx context.Context, path string, picture image.Image, codec H3VAEOptions) ([]float32, error) {
	moments, err := codec.moments(ctx, path, []image.Image{picture}, nil)
	if err != nil {
		return nil, err
	}
	return h3Posterior(moments[0], false)
}

// h3KeyframeTiler stitches the video VAE's means in latent coordinates.
type h3KeyframeTiler interface {
	KeyframeTiles(w, h, tile int, run func(x, y int) ([]float32, error)) ([]float32, error)
}

// moments encodes equal-sized pictures independently on one resident VAE.
func (codec H3VAEOptions) moments(ctx context.Context, path string, pictures []image.Image, video h3KeyframeTiler) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(pictures) == 0 {
		return nil, nil
	}
	for _, pic := range pictures {
		if pic == nil || pic.Bounds().Size() != pictures[0].Bounds().Size() {
			return nil, errors.New("H3 VAE: missing picture or inconsistent extent")
		}
	}
	bounds := pictures[0].Bounds()
	h, w, err := media.PatchGrid(bounds.Dy(), bounds.Dx(), h3VAEStride)
	_, fits := checked.ProductInt(w, h, 2*h3VAEChannels, 4)
	// The last 3x3 convolution reflects one pixel on each side.
	if err != nil {
		return nil, err
	}
	if !fits || min(w, h) < 2 {
		return nil, fmt.Errorf("H3 VAE: invalid encoder extent %v", bounds)
	}
	return codec.run(ctx, path, w, h, true, video, len(pictures), func(dst []float32, frame, x, y, tw, th int) {
		tw, th = tw*h3VAEStride, th*h3VAEStride
		picture := pictures[frame]
		origin := picture.Bounds().Min.Add(image.Pt(x*h3VAEStride, y*h3VAEStride))
		for j := range th {
			for i := range tw {
				pixel := color.NRGBAModel.Convert(picture.At(origin.X+i, origin.Y+j)).(color.NRGBA)
				for c, v := range [3]uint8{pixel.R, pixel.G, pixel.B} {
					dst[(j*tw+i)*3+c] = (media.U8ToUnitF32(v) - h3VAEImageMean[c]) / h3VAEImageStd[c]
				}
			}
		}
	})
}

// h3Posterior draws once over the stitched planar distribution in CHW order.
func h3Posterior(moments []float32, half bool) ([]float32, error) {
	n := len(moments) / 2
	latents, err := torchrng.CPUNormal(42, n)
	if err != nil {
		return nil, err
	}
	for i, noise := range latents {
		logvar := min(max(moments[n+i], -30), 20)
		std := float32(math.Exp(float64(logvar) * 0.5))
		if half {
			// Realita pipeline.py samples in F32, then stores the
			// reference as F16 before normalizing its channels.
			latents[i] = quant.Float16ToFloat32(quant.Float32ToFloat16(moments[i] + float32(std*noise)))
		} else {
			latents[i] = float32(math.FMA(float64(std), float64(noise), float64(moments[i])))
		}
	}
	if !checked.AllFinite32(latents) {
		return nil, errors.New("H3 VAE: nonfinite posterior")
	}
	return latents, media.NormalizePlanarChannelsInto(latents, latents, h3VAEMean[:], h3VAEStd[:], h3VAEChannels, n/h3VAEChannels)
}

func (codec H3VAEOptions) run(ctx context.Context, path string, w, h int, encode bool, video h3KeyframeTiler, frames int, fill func([]float32, int, int, int, int, int)) (_ [][]float32, err error) {
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	worker, err := device.New(0)
	if err != nil {
		return nil, err
	}
	runtime, err := executor.NewWithWorker(worker)
	if err != nil {
		return nil, errors.Join(err, worker.Close())
	}
	session := graphruntime.NewResidentSessionOn(worker, runtime)
	defer func() { err = errors.Join(err, session.Close()) }()
	p, program, side, err := codec.prepare(ctx, session, runtime, w, h, encode)
	if err != nil {
		return nil, err
	}
	var buf weightBuffer
	for _, node := range p.weights {
		err = session.Bind(ctx, program, path, node.Name, node, func() ([]byte, error) {
			return h3VAEWeight(source, node, &buf)
		})
		if err != nil {
			return nil, fmt.Errorf("H3 VAE: %s: %w", node.Name, err)
		}
	}
	data := make([]float32, p.input.Shape.Dims[0]*p.input.Shape.Dims[1])
	feeds := map[*tensor.Tensor]reference.Value{p.input: {Shape: p.input.Shape, Data: data}}
	result := make([][]float32, frames)
	for frame := range result {
		run := func(x, y int) ([]float32, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			fill(data, frame, x, y, min(w, side), min(h, side))
			output, err := session.Execute(ctx, program, feeds)
			if err != nil {
				return nil, err
			}
			tile := output[p.output].Data
			if !checked.AllFinite32(tile) {
				return nil, fmt.Errorf("H3 VAE: nonfinite tile at %d,%d", x, y)
			}
			if encode {
				return tile, nil
			}
			return media.UnpackPlanar(tile, 3, min(h, side), min(w, side), h3VAEStride, media.PatchChannelsFirst)
		}
		if video != nil {
			result[frame], err = video.KeyframeTiles(w, h, side, run)
		} else {
			result[frame], err = h3VAETiles(w, h, side, encode, run)
		}
		if err != nil {
			return nil, err
		}
	}
	return result, nil
}

// h3TileStarts distributes excess overlap in whole latent cells, starting
// with the first seam, so the final tile ends exactly on the far edge.
func h3TileStarts(length, side int) []int {
	// Keep at least a quarter-tile overlap in whole latent cells.
	step := side * 3 / 4
	starts := []int{0}
	remaining := length - side
	for gaps := (remaining + step - 1) / step; gaps > 0; gaps-- {
		delta := remaining / gaps
		starts = append(starts, starts[len(starts)-1]+delta)
		remaining -= delta
	}
	return starts
}

// h3VAETiles blends vertically then horizontally. Encoding reads both
// neighbors' original moments. Decoding reads the blended preceding row
// and the already blended left tile, including where both seams cross.
func h3VAETiles(w, h, side int, encode bool, run func(x, y int) ([]float32, error)) ([]float32, error) {
	scale, channels := h3VAEStride, 3
	if encode {
		scale, channels = 1, 2*h3VAEChannels
	}
	return h3BlendTiles(w, h, side, scale, channels, run)
}

// Each planar slice blends independently, including time slices of a clip.
func h3BlendTiles(w, h, side, scale, channels int, run func(x, y int) ([]float32, error)) ([]float32, error) {
	if max(w, h) <= side {
		return run(0, 0)
	}
	encode := scale == 1
	xs, ys := h3TileStarts(w, side), h3TileStarts(h, side)
	tw, th := min(w, side)*scale, min(h, side)*scale
	width, height := w*scale, h*scale
	canvas := make([]float32, channels*width*height)
	row := make([]float32, channels*width*th)
	raw := make([][]float32, len(xs))
	for iy, y := range ys {
		top := 0
		if iy > 0 {
			top = th - (y-ys[iy-1])*scale
		}
		for ix, x := range xs {
			tile, err := run(x, y)
			if err != nil {
				return nil, err
			}
			left := 0
			if ix > 0 {
				left = tw - (x-xs[ix-1])*scale
			}
			for c := range channels {
				for j := range th {
					for i := range tw {
						k := (c*th+j)*tw + i
						pos := (c*th+j)*width + x*scale + i
						v := tile[k]
						if j < top {
							a := canvas[(c*height+y*scale+j)*width+x*scale+i]
							if encode {
								a = raw[ix][k+(th-top)*tw]
							}
							t := float32(j) / float32(top)
							v = a*(1-t) + v*t
						}
						if i < left {
							a := row[pos]
							if encode {
								a = raw[ix-1][k+tw-left]
							}
							t := float32(i) / float32(left)
							v = a*(1-t) + v*t
						}
						row[pos] = v
					}
				}
			}
			if encode {
				raw[ix] = tile
			}
		}
		for c := range channels {
			dst := (c*height + y*scale) * width
			copy(canvas[dst:], row[c*th*width:(c+1)*th*width])
		}
	}
	return canvas, nil
}
