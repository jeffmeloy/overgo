package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"path/filepath"
	"slices"

	"overgo/internal/corepool"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// The two trained paths in 5932d053 are independent. The 2x path enters
// through its own adapter and never loads the 4x stem or auxiliary heads.
const (
	vsrBaseWidth   = 2048
	vsrMidWidth    = 1024
	vsrFinalWidth  = 512
	vsrPixelWidth  = 256
	vsrLatentScale = 0.910344004631042
	// Torch normalize clamps the length at 1e-12. L2Norm takes a squared epsilon.
	vsrNormFloor = 1e-12
)

type vsrGraph struct {
	session       *graphruntime.ResidentSession
	program       *graphruntime.ResidentProgram
	input, output *tensor.Tensor
	weights       tensor.WeightBindings
	shapes        map[string][]uint64
}

// vsrLayers builds the shared BF16 convolution and normalization nodes.
// Patches use replicated time padding (past only in the causal codec) and
// zero spatial padding. The final input row represents the spatial border.
type vsrLayers struct {
	*tensor.Builder
	weights    tensor.WeightInputs
	graph      *vsrGraph
	size       image.Point
	frames     int
	patchLimit int
	cond       *tensor.Tensor
	causal     bool
}

func newVSRLayers(size image.Point, frames int, causal bool) *vsrLayers {
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeBF16TensorCore)
	p := &vsrGraph{shapes: make(map[string][]uint64)}
	return &vsrLayers{Builder: b, weights: tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.BF16}, graph: p, patchLimit: math.MaxInt32, size: size, frames: frames, causal: causal}
}

func (b *vsrLayers) patches(depth, side, dt, ds int) []uint32 {
	size, frames := b.size, b.frames
	area := size.X * size.Y
	pad := depth / 2
	if b.causal {
		pad = depth - 1
	}
	rows := make([]uint32, 0, ((frames+dt-1)/dt)*(area/ds/ds)*depth*side*side)
	for t := 0; t < frames; t += dt {
		for y := 0; y < size.Y; y += ds {
			for x := 0; x < size.X; x += ds {
				for k := range depth {
					z := min(frames-1, max(0, t+k-pad))
					for j := y - side/2; j <= y+side/2; j++ {
						for i := x - side/2; i <= x+side/2; i++ {
							row := area * frames
							if i >= 0 && j >= 0 && i < size.X && j < size.Y {
								row = (z*size.Y+j)*size.X + i
							}
							rows = append(rows, uint32(row))
						}
					}
				}
			}
		}
	}
	return rows
}

func (b *vsrLayers) conv(name string, x *tensor.Tensor, out uint64, depth, side int) *tensor.Tensor {
	return b.strided(name, x, out, depth, side, 1, 1)
}

func (b *vsrLayers) strided(name string, x *tensor.Tensor, out uint64, depth, side, dt, ds int) *tensor.Tensor {
	in := x.Shape.Dims[0]
	taps := depth * side * side
	width := in * uint64(taps)
	b.graph.shapes[name+".weight"] = []uint64{out, in, uint64(depth), uint64(side), uint64(side)}
	w := b.weights.Input(name+".weight", width, out)
	bias := b.weights.Input(name+".bias", out)
	project := func(x *tensor.Tensor) *tensor.Tensor { return b.BF16Round(b.Add(b.MulMat(w, x), bias)) }
	if taps == 1 {
		return project(x)
	}
	zero := b.Scale(b.FlatSlice(x, 0, in, 1), 0)
	x = b.Concat(x, zero, 1)
	rows := b.patches(depth, side, dt, ds)
	// Keep expanded patches in the executor's signed 32-bit indexing
	// range, even on full-resolution pixel planes.
	batch := max(1, b.patchLimit/int(width)) * taps
	var result *tensor.Tensor
	for len(rows) > 0 {
		n := min(len(rows), batch)
		chunk := project(b.Reshape(b.GetRows(x, rows[:n]), width, uint64(n/taps)))
		if result == nil {
			result = chunk
		} else {
			result = b.Concat(result, chunk, 1)
		}
		rows = rows[n:]
	}
	return result
}

func (b *vsrLayers) rms(name string, x *tensor.Tensor) *tensor.Tensor {
	width := x.Shape.Dims[0]
	b.graph.shapes[name] = []uint64{width, 1, 1, 1}
	y := b.BF16Round(b.L2Norm(x, vsrNormFloor*vsrNormFloor))
	y = b.BF16Round(b.Scale(y, float32(math.Sqrt(float64(width)))))
	return b.BF16Round(b.Multiply(y, b.weights.Input(name, width)))
}

func vsrNearest(size image.Point, frames int) []uint32 {
	rows := make([]uint32, 0, size.X*size.Y*frames*4)
	for t := range frames {
		for y := range size.Y * 2 {
			for x := range size.X * 2 {
				rows = append(rows, uint32((t*size.Y+y/2)*size.X+x/2))
			}
		}
	}
	return rows
}

func (b *vsrLayers) activate(name string, x *tensor.Tensor) *tensor.Tensor {
	gamma := ".norm.gamma"
	if b.causal {
		gamma = ".norm_layer.gamma"
		if b.cond == nil {
			gamma = ".gamma"
		}
	}
	y := b.rms(name+gamma, x)
	if b.cond != nil {
		width := x.Shape.Dims[0]
		y = b.BF16Round(b.Multiply(y, b.conv(name+".conv_y", b.cond, width, 1, 1)))
		y = b.BF16Round(b.Add(y, b.conv(name+".conv_b", b.cond, width, 1, 1)))
	}
	return b.BF16Round(b.SiLU(y))
}

func (b *vsrLayers) spatial(name string, x *tensor.Tensor, expand bool) *tensor.Tensor {
	width := x.Shape.Dims[0]
	if expand {
		rows := vsrNearest(b.size, b.frames)
		x, b.cond = b.GetRows(x, rows), b.GetRows(b.cond, rows)
		b.size = b.size.Mul(2)
	}
	y := b.conv(name+".spatial_conv", x, width, 1, 3)
	return b.conv(name+".linear", b.BF16Round(b.Add(x, y)), width, 1, 1)
}

func compileVSRBank(size image.Point, frames, factor int) (*vsrGraph, error) {
	b := newVSRLayers(size, frames, false)
	p := b.graph
	p.input = b.Input("latent", dtype.F32, tensor.MustShape(vsrChannels, uint64(size.X*size.Y*frames)))
	b.cond = p.input
	round := b.BF16Round
	conv := b.conv
	norm := b.activate
	blocks := func(name string, x *tensor.Tensor, count int, width uint64) *tensor.Tensor {
		for index := range count {
			base := fmt.Sprintf("%s.%d.", name, index)
			y := conv(base+"conv1", norm(base+"norm1", x), width, 3, 3)
			y = conv(base+"conv2", norm(base+"norm2", y), width, 3, 3)
			if x.Shape.Dims[0] != width {
				x = conv(base+"shortcut", x, width, 1, 1)
			}
			x = round(b.Add(x, y))
		}
		return x
	}
	spatial := b.spatial
	var x *tensor.Tensor
	prefix, up, post := "_models.1.", "upsample_2", "post_blocks"
	if factor == 2 {
		x = conv("_models.0.mid_input_proj.0", b.cond, vsrBaseWidth, 3, 3)
		prefix, up, post = "_models.0.x2_branch.", "upsample", "blocks"
		x = blocks(prefix+"adapter", x, 2, vsrBaseWidth)
		x = spatial(prefix+"finisher", x, false)
	} else {
		x = conv(prefix+"input_proj.0", b.cond, vsrBaseWidth, 3, 3)
		x = blocks(prefix+"pre_blocks", x, 5, vsrBaseWidth)
		x = spatial(prefix+"upsample_1", x, true)
	}
	x = blocks(prefix+"mid_blocks", x, 3, vsrMidWidth)
	x = spatial(prefix+up, x, true)
	x = blocks(prefix+post, x, 3, vsrFinalWidth)
	p.output = conv(prefix+"output_proj.conv", norm(prefix+"output_proj.norm", x), vsrChannels, 3, 3)
	return p, b.Err()
}

// Torch stores [out,in,time,height,width]. A gathered row has contiguous
// channels. Transpose the two inner axes once at upload, keeping BF16 bits.
func (p *vsrGraph) bind(ctx context.Context, root, component string) (err error) {
	path := filepath.Join(root, component, "diffusion_pytorch_model.safetensors")
	src, err := safetensors.OpenFile(dataroot.ReadPath(path))
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, src.Close()) }()
	var raw, packed []uint16
	for _, node := range p.weights {
		t := src.Tensors[node.Name]
		shape := p.shapes[node.Name]
		if shape == nil {
			shape = []uint64{node.Shape.Dims[0]}
		}
		if t.DType != "BF16" || !slices.Equal(t.Shape, shape) {
			return fmt.Errorf("video SR weight %s is %s %v, want BF16 %v", node.Name, t.DType, t.Shape, shape)
		}
		err = p.session.Bind(ctx, p.program, path, node.Name, node, func() ([]byte, error) {
			if node.Type == dtype.F32 {
				values, err := safetensors.ReadF32(t)
				return driver.Bytes(values), err
			}
			n := int(t.Elements())
			if cap(raw) < n {
				raw = make([]uint16, n)
			}
			raw = raw[:n]
			if err := t.ReadPayload(driver.Bytes(raw), 0); err != nil {
				return nil, err
			}
			out, in := int(shape[0]), int(shape[1])
			taps := n / out / in
			if taps == 1 {
				return driver.Bytes(raw), nil
			}
			if cap(packed) < n {
				packed = make([]uint16, n)
			}
			packed = packed[:n]
			corepool.Cores.Split(out, min(out, corepool.Cores.Size()), func(first, last int) {
				for j := first; j < last; j++ {
					start := j * in * taps
					for i := range in {
						for k := range taps {
							packed[start+k*in+i] = raw[start+i*taps+k]
						}
					}
				}
			})
			return driver.Bytes(packed), nil
		})
		if err != nil {
			return fmt.Errorf("video SR weight %s: %w", node.Name, err)
		}
	}
	return nil
}

// VSRUpscaler retains the selected branch between windows, including the
// shared 2x branch for 9/4. A shape change releases the old device program
// before loading its successor. A caller owns it for one job.
type VSRUpscaler struct{ vsrStage }

type vsrStage struct {
	graph  *vsrGraph
	key    vsrKey
	shared *graphruntime.ResidentSession
}

type vsrKey struct {
	root           string
	size           image.Point
	frames, factor int
}

func (s *vsrStage) Close() error {
	if s.graph == nil {
		return nil
	}
	p := s.graph
	s.graph = nil
	if s.shared != nil {
		return s.shared.Release(p.program)
	}
	return p.session.Close()
}

func (s *vsrStage) prepare(ctx context.Context, key vsrKey, component string, build func() (*vsrGraph, error)) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if s.graph != nil && s.key == key {
		return nil
	}
	if err := s.Close(); err != nil {
		return err
	}
	p, err := build()
	if err != nil {
		return err
	}
	p.session = s.shared
	if p.session == nil {
		p.session, err = graphruntime.NewResidentSession(0)
		if err != nil {
			return err
		}
	}
	s.graph, s.key = p, key
	p.program, err = p.session.Compile(ctx, "video SR "+component, []*tensor.Tensor{p.input}, p.output)
	if err == nil {
		err = p.bind(ctx, key.root, component)
	}
	if err != nil {
		return errors.Join(err, s.Close())
	}
	return nil
}

func (s *vsrStage) run(ctx context.Context, data []float32) ([]float32, error) {
	p := s.graph
	values, err := p.session.Execute(ctx, p.program, map[*tensor.Tensor]reference.Value{p.input: {Shape: p.input.Shape, Data: data}})
	if err != nil {
		return nil, err
	}
	return values[p.output].Data, nil
}

// Upscale slices the unscaled channel-first K-VAE posterior mean at the
// same origins used for the blend. Emit receives one channels-last tile
// at a time in the order in which the denoiser draws its noise.
func (u *VSRUpscaler) Upscale(ctx context.Context, root string, shape media.MP4Shape, scale float64, mean []float32, emit func([]float32) error) error {
	plan, err := planVSR(shape, scale)
	if err != nil {
		return err
	}
	grid := plan.input.Div(vsrSnap)
	frames := 1 + (shape.Frames-1)/vsrTemporal
	plane := grid.X * grid.Y
	if len(mean)%(plane*vsrChannels) != 0 || len(mean)/(plane*vsrChannels) != frames {
		return errors.New("video SR requires a posterior mean matching its input grid")
	}
	size := plan.tile.Div(plan.factor * vsrSnap)
	if err := u.prepare(ctx, vsrKey{root, size, frames, plan.factor}, "latent_upscaler", func() (*vsrGraph, error) { return compileVSRBank(size, frames, plan.factor) }); err != nil {
		return err
	}

	x := make([]float32, frames*size.X*size.Y*vsrChannels)
	for _, at := range plan.origins {
		if err := ctx.Err(); err != nil {
			return err
		}
		start := at.Div(vsrSnap)
		for t := range frames {
			for y := range size.Y {
				for c := range vsrChannels {
					src := mean[(c*frames+t)*plane+(start.Y+y)*grid.X+start.X:][:size.X]
					row := x[((t*size.Y+y)*size.X)*vsrChannels:]
					for i, v := range src {
						row[i*vsrChannels+c] = dtype.RoundBF16(v * vsrLatentScale)
					}
				}
			}
		}
		values, err := u.run(ctx, x)
		if err != nil {
			return err
		}
		if err := emit(values); err != nil {
			return err
		}
	}
	return nil
}
