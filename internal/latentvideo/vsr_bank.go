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
	vsrLatentScale = 0.910344004631042
	// Torch normalize clamps the length at 1e-12. L2Norm takes a squared epsilon.
	vsrNormFloor = 1e-12
)

type vsrBank struct {
	session       *graphruntime.ResidentSession
	program       *graphruntime.ResidentProgram
	input, output *tensor.Tensor
	weights       tensor.WeightBindings
	shapes        map[string][]uint64
}

// Rows of a spatiotemporal convolution, with a final all-zero row for
// spatial padding. Only the temporal coordinate replicates edge frames.
// One im2col and one BF16 projection include every temporal tap.
func vsrPatches(size image.Point, frames, depth int) []uint32 {
	area := size.X * size.Y
	rows := make([]uint32, 0, frames*area*depth*9)
	for t := range frames {
		for y := range size.Y {
			for x := range size.X {
				for k := range depth {
					z := min(frames-1, max(0, t+k-depth/2))
					for j := y - 1; j <= y+1; j++ {
						for i := x - 1; i <= x+1; i++ {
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

func compileVSRBank(size image.Point, frames, factor int) (*vsrBank, error) {
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeBF16TensorCore)
	p := &vsrBank{shapes: make(map[string][]uint64)}
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.BF16}
	p.input = b.Input("latent", dtype.F32, tensor.MustShape(vsrChannels, uint64(size.X*size.Y*frames)))
	cond := p.input
	round := b.BF16Round
	conv := func(name string, x *tensor.Tensor, out uint64, depth, side int) *tensor.Tensor {
		in, count := x.Shape.Dims[0], x.Shape.Dims[1]
		width := in * uint64(depth*side*side)
		if side != 1 {
			zero := b.Scale(b.FlatSlice(x, 0, in, 1), 0)
			x = b.Reshape(b.GetRows(b.Concat(x, zero, 1), vsrPatches(size, frames, depth)), width, count)
		}
		p.shapes[name+".weight"] = []uint64{out, in, uint64(depth), uint64(side), uint64(side)}
		w := bind.Input(name+".weight", width, out)
		return round(b.Add(b.MulMat(w, x), bind.Input(name+".bias", out)))
	}
	norm := func(name string, x *tensor.Tensor) *tensor.Tensor {
		width := x.Shape.Dims[0]
		p.shapes[name+".norm.gamma"] = []uint64{width, 1, 1, 1}
		y := round(b.L2Norm(x, vsrNormFloor*vsrNormFloor))
		y = round(b.Scale(y, float32(math.Sqrt(float64(width)))))
		y = round(b.Multiply(y, bind.Input(name+".norm.gamma", width)))
		y = round(b.Multiply(y, conv(name+".conv_y", cond, width, 1, 1)))
		y = round(b.Add(y, conv(name+".conv_b", cond, width, 1, 1)))
		return round(b.SiLU(y))
	}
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
	spatial := func(name string, x *tensor.Tensor, expand bool) *tensor.Tensor {
		width := x.Shape.Dims[0]
		if expand {
			rows := vsrNearest(size, frames)
			x, cond = b.GetRows(x, rows), b.GetRows(cond, rows)
			size = size.Mul(2)
		}
		y := conv(name+".spatial_conv", x, width, 1, 3)
		return conv(name+".linear", round(b.Add(x, y)), width, 1, 1)
	}
	var x *tensor.Tensor
	prefix, up, post := "_models.1.", "upsample_2", "post_blocks"
	if factor == 2 {
		x = conv("_models.0.mid_input_proj.0", cond, vsrBaseWidth, 3, 3)
		prefix, up, post = "_models.0.x2_branch.", "upsample", "blocks"
		x = blocks(prefix+"adapter", x, 2, vsrBaseWidth)
		x = spatial(prefix+"finisher", x, false)
	} else {
		x = conv(prefix+"input_proj.0", cond, vsrBaseWidth, 3, 3)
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
func (p *vsrBank) bind(ctx context.Context, root string) (err error) {
	path := filepath.Join(root, "latent_upscaler", "diffusion_pytorch_model.safetensors")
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
type VSRUpscaler struct {
	bank           *vsrBank
	root           string
	size           image.Point
	frames, factor int
}

func (u *VSRUpscaler) Close() error {
	if u.bank == nil {
		return nil
	}
	bank := u.bank
	u.bank = nil
	return bank.session.Close()
}

func (u *VSRUpscaler) prepare(ctx context.Context, root string, size image.Point, frames, factor int) error {
	if u.bank != nil && u.root == root && u.size == size && u.frames == frames && u.factor == factor {
		return nil
	}
	if err := u.Close(); err != nil {
		return err
	}
	p, err := compileVSRBank(size, frames, factor)
	if err != nil {
		return err
	}
	p.session, err = graphruntime.NewResidentSession(0)
	if err != nil {
		return err
	}
	p.program, err = p.session.Compile(ctx, "video SR latent upscaler", []*tensor.Tensor{p.input}, p.output)
	if err == nil {
		err = p.bind(ctx, root)
	}
	if err != nil {
		return errors.Join(err, p.session.Close())
	}
	*u = VSRUpscaler{bank: p, root: root, size: size, frames: frames, factor: factor}
	return nil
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
	if err := u.prepare(ctx, root, size, frames, plan.factor); err != nil {
		return err
	}
	p := u.bank
	x := make([]float32, frames*size.X*size.Y*vsrChannels)
	feeds := map[*tensor.Tensor]reference.Value{p.input: {Shape: p.input.Shape, Data: x}}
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
		values, err := p.session.Execute(ctx, p.program, feeds)
		if err != nil {
			return err
		}
		if err := emit(values[p.output].Data); err != nil {
			return err
		}
	}
	return nil
}
