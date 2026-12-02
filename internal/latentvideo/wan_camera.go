package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/graphruntime"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

type wanCameraMoveSpec struct {
	name  string
	angle [3]float64
	trans [3]float64
}

// wanCameraMoveSpecs is the single shared definition of ComfyUI's nine
// WanCameraEmbedding moves (comfy_extras/nodes_camera_trajectory.py).
var wanCameraMoveSpecs = []wanCameraMoveSpec{
	{name: "Static", angle: [3]float64{0, 0, 0}, trans: [3]float64{0, 0, 0}},
	{name: "Pan Up", angle: [3]float64{0, 0, 0}, trans: [3]float64{0, -1, 0}},
	{name: "Pan Down", angle: [3]float64{0, 0, 0}, trans: [3]float64{0, 1, 0}},
	{name: "Pan Left", angle: [3]float64{0, 0, 0}, trans: [3]float64{-1, 0, 0}},
	{name: "Pan Right", angle: [3]float64{0, 0, 0}, trans: [3]float64{1, 0, 0}},
	{name: "Zoom In", angle: [3]float64{0, 0, 0}, trans: [3]float64{0, 0, 2}},
	{name: "Zoom Out", angle: [3]float64{0, 0, 0}, trans: [3]float64{0, 0, -2}},
	{name: "Anti Clockwise (ACW)", angle: [3]float64{0, 0, -1}, trans: [3]float64{0, 0, 0}},
	{name: "ClockWise (CW)", angle: [3]float64{0, 0, 1}, trans: [3]float64{0, 0, 0}},
}

// WanCameraMoves returns the ordered list of named camera moves supported by
// WanCameraEmbedding and the camera workbench controls.
func WanCameraMoves() []string {
	out := make([]string, len(wanCameraMoveSpecs))
	for i, spec := range wanCameraMoveSpecs {
		out[i] = spec.name
	}
	return out
}

func lookupWanCameraMove(move string) (wanCameraMoveSpec, error) {
	for _, spec := range wanCameraMoveSpecs {
		if spec.name == move {
			return spec, nil
		}
	}
	return wanCameraMoveSpec{}, fmt.Errorf("wan camera: unknown camera move %q (want one of %v)", move, WanCameraMoves())
}

// WanCameraEmbedding computes ComfyUI's Plücker ray camera embedding tensor of
// shape [24, (length-1)/4+1, height, width] for one named move and speed
// (fx=fy=cx=cy=0.5, reference pose aspect 1280x720).
func WanCameraEmbedding(pose string, width, height, length int, speed float64) ([]float32, error) {
	spec, err := lookupWanCameraMove(pose)
	if err != nil {
		return nil, err
	}
	if !checked.PositiveInts(width, height, length) {
		return nil, fmt.Errorf("wan camera: invalid geometry %dx%dx%d", width, height, length)
	}
	if (length-1)%4 != 0 {
		return nil, fmt.Errorf("wan camera: frame length %d must be 4*k+1", length)
	}
	if math.IsNaN(speed) || math.IsInf(speed, 0) || speed < 0 {
		return nil, fmt.Errorf("wan camera: invalid speed %v", speed)
	}

	const (
		baseTNorm        = 1.5
		baseAngle        = math.Pi / 3.0
		origPoseWidth    = 1280.0
		origPoseHeight   = 720.0
		defaultIntrinsic = 0.5
	)

	// Per-frame camera-to-world rotation (3x3) and translation (3) in float32,
	// matching ComfyUI's get_camera_motion + get_relative_pose (frame 0 is I).
	rot := make([][9]float32, length)
	trans := make([][3]float32, length)
	n := float64(length)
	for i := range length {
		frac := float64(i) / n
		ax := frac * speed * baseAngle * spec.angle[0]
		ay := frac * speed * baseAngle * spec.angle[1]
		az := frac * speed * baseAngle * spec.angle[2]
		cx, sx := math.Cos(ax), math.Sin(ax)
		cy, sy := math.Cos(ay), math.Sin(ay)
		cz, sz := math.Cos(az), math.Sin(az)
		// R = Rz * (Ry * Rx)
		ryx00, ryx01, ryx02 := cy, sy*sx, sy*cx
		ryx10, ryx11, ryx12 := 0.0, cx, -sx
		ryx20, ryx21, ryx22 := -sy, cy*sx, cy*cx
		rot[i] = [9]float32{
			float32(cz*ryx00 - sz*ryx10), float32(cz*ryx01 - sz*ryx11), float32(cz*ryx02 - sz*ryx12),
			float32(sz*ryx00 + cz*ryx10), float32(sz*ryx01 + cz*ryx11), float32(sz*ryx02 + cz*ryx12),
			float32(ryx20), float32(ryx21), float32(ryx22),
		}
		trans[i] = [3]float32{
			float32(frac * speed * baseTNorm * spec.trans[0]),
			float32(frac * speed * baseTNorm * spec.trans[1]),
			float32(frac * speed * baseTNorm * spec.trans[2]),
		}
	}

	// Adjust intrinsics for aspect ratio relative to 1280x720.
	fx, fy := defaultIntrinsic, defaultIntrinsic
	sampleRatio := float64(width) / float64(height)
	poseRatio := origPoseWidth / origPoseHeight
	if poseRatio > sampleRatio {
		fx = (float64(height) * poseRatio) * fx / float64(width)
	} else {
		fy = (float64(width) / poseRatio) * fy / float64(height)
	}
	fxPx := float32(fx * float64(width))
	fyPx := float32(fy * float64(height))
	cxPx := float32(defaultIntrinsic * float64(width))
	cyPx := float32(defaultIntrinsic * float64(height))

	// Precompute unit camera-space ray directions [H*W*3].
	hw := height * width
	unitDirs := make([]float32, hw*3)
	for y := range height {
		dy := (float32(y) + 0.5 - cyPx) / fyPx
		rowOff := y * width * 3
		for x := range width {
			dx := (float32(x) + 0.5 - cxPx) / fxPx
			norm := float32(math.Sqrt(float64(dx*dx + dy*dy + 1)))
			off := rowOff + x*3
			unitDirs[off] = dx / norm
			unitDirs[off+1] = dy / norm
			unitDirs[off+2] = 1 / norm
		}
	}

	// Fold frames into [24, tLat, H, W]: channel = c*4 + sub (c in 0..5, sub in 0..3),
	// with temporal frame 0 repeated 4 times before frames 1..length-1.
	tLat := (length-1)/4 + 1
	plane := tLat * hw
	out := make([]float32, 24*plane)
	for t := range tLat {
		for sub := range 4 {
			src := 0
			if idx := 4*t + sub; idx >= 4 {
				src = idx - 3
			}
			r := rot[src]
			ox, oy, oz := trans[src][0], trans[src][1], trans[src][2]
			base0 := ((0*4+sub)*tLat + t) * hw
			base1 := ((1*4+sub)*tLat + t) * hw
			base2 := ((2*4+sub)*tLat + t) * hw
			base3 := ((3*4+sub)*tLat + t) * hw
			base4 := ((4*4+sub)*tLat + t) * hw
			base5 := ((5*4+sub)*tLat + t) * hw
			for p := range hw {
				ux, uy, uz := unitDirs[p*3], unitDirs[p*3+1], unitDirs[p*3+2]
				rx := ux*r[0] + uy*r[1] + uz*r[2]
				ry := ux*r[3] + uy*r[4] + uz*r[5]
				rz := ux*r[6] + uy*r[7] + uz*r[8]
				out[base0+p] = oy*rz - oz*ry
				out[base1+p] = oz*rx - ox*rz
				out[base2+p] = ox*ry - oy*rx
				out[base3+p] = rx
				out[base4+p] = ry
				out[base5+p] = rz
			}
		}
	}
	return out, nil
}

type wanCamAdapterProgram struct {
	resident *graphruntime.ResidentProgram
	input    *tensor.Tensor
	output   *tensor.Tensor
}

// WanCamAdapter runs Wan 2.1 Fun Camera's control_adapter (PixelUnshuffle(8) ->
// Conv2d(k=2,s=2) -> ResBlock(Conv2d 3x3 -> ReLU -> Conv2d 3x3)) on GPU,
// producing the additive [Seq * Dim] token bias added to patch_embedding output.
type WanCamAdapter struct {
	dim, inDim int
	convW      []float32
	convB      []float32
	res1W      []float32
	res1B      []float32
	res2W      []float32
	res2B      []float32

	mu       sync.Mutex
	session  *graphruntime.ResidentSession
	programs map[[2]int]*wanCamAdapterProgram
}

// LoadWanCamAdapter reads control_adapter weights from a Wan 2.1 Fun Camera
// safetensors checkpoint.
func LoadWanCamAdapter(checkpointPath string) (*WanCamAdapter, error) {
	src, err := openDenoiserSource(checkpointPath)
	if err != nil {
		return nil, fmt.Errorf("wan camera adapter: open %s: %w", checkpointPath, err)
	}
	defer src.Close()
	load := func(name string, dst *[]float32) ([]uint64, error) {
		info, ok := src.Tensors[name]
		if !ok {
			return nil, fmt.Errorf("wan camera adapter: missing tensor %s", name)
		}
		vals, err := safetensors.ReadF32(info)
		if err != nil {
			return nil, fmt.Errorf("wan camera adapter: read %s: %w", name, err)
		}
		*dst = vals
		return slices.Clone(info.Shape), nil
	}
	adapter := &WanCamAdapter{programs: map[[2]int]*wanCamAdapterProgram{}}
	convShape, err := load("control_adapter.conv.weight", &adapter.convW)
	if err != nil {
		return nil, err
	}
	if len(convShape) != 4 || convShape[2] != 2 || convShape[3] != 2 {
		return nil, fmt.Errorf("wan camera adapter: unexpected conv.weight shape %v", convShape)
	}
	adapter.dim, adapter.inDim = int(convShape[0]), int(convShape[1])
	if adapter.inDim%64 != 0 {
		return nil, fmt.Errorf("wan camera adapter: conv in_channels %d not divisible by 64", adapter.inDim)
	}
	for _, item := range []struct {
		name string
		dst  *[]float32
	}{
		{"control_adapter.conv.bias", &adapter.convB},
		{"control_adapter.residual_blocks.0.conv1.weight", &adapter.res1W},
		{"control_adapter.residual_blocks.0.conv1.bias", &adapter.res1B},
		{"control_adapter.residual_blocks.0.conv2.weight", &adapter.res2W},
		{"control_adapter.residual_blocks.0.conv2.bias", &adapter.res2B},
	} {
		if _, err := load(item.name, item.dst); err != nil {
			return nil, err
		}
	}
	return adapter, nil
}

func (a *WanCamAdapter) programFor(ctx context.Context, h8, w8 int) (*wanCamAdapterProgram, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	key := [2]int{h8, w8}
	if prog, ok := a.programs[key]; ok {
		return prog, nil
	}
	if a.session == nil {
		var err error
		a.session, err = graphruntime.NewResidentSession(device.DefaultOrdinal())
		if err != nil {
			return nil, fmt.Errorf("wan camera adapter: open device session: %w", err)
		}
	}
	d, inC := uint64(a.dim), uint64(a.inDim)
	b := tensor.NewBuilder()
	input := b.Input("cam_unshuffled", dtype.F32, tensor.MustShape(inC, uint64(w8), uint64(h8)))
	convWNode := b.Input("conv.weight", dtype.F32, tensor.MustShape(2, 2, inC, d))
	convBNode := b.Input("conv.bias", dtype.F32, tensor.MustShape(d))
	res1WNode := b.Input("res1.weight", dtype.F32, tensor.MustShape(3, 3, d, d))
	res1BNode := b.Input("res1.bias", dtype.F32, tensor.MustShape(d))
	res2WNode := b.Input("res2.weight", dtype.F32, tensor.MustShape(3, 3, d, d))
	res2BNode := b.Input("res2.bias", dtype.F32, tensor.MustShape(d))

	xConv := b.Conv2D(input, convWNode, convBNode, 2, 2, 0, 0, 0, 0, false)
	h1 := b.ReLU(b.Conv2D(xConv, res1WNode, res1BNode, 1, 1, 1, 1, 1, 1, false))
	h2 := b.Conv2D(h1, res2WNode, res2BNode, 1, 1, 1, 1, 1, 1, false)
	output := b.Add(xConv, h2)
	if err := b.Err(); err != nil {
		return nil, fmt.Errorf("wan camera adapter: build graph: %w", err)
	}
	label := fmt.Sprintf("wan camera adapter %dx%d", w8, h8)
	resident, err := a.session.Compile(ctx, label, nil, output)
	if err != nil {
		return nil, fmt.Errorf("wan camera adapter: compile: %w", err)
	}
	for _, bind := range []struct {
		node *tensor.Tensor
		data []float32
	}{
		{convWNode, a.convW}, {convBNode, a.convB},
		{res1WNode, a.res1W}, {res1BNode, a.res1B},
		{res2WNode, a.res2W}, {res2BNode, a.res2B},
	} {
		if err := a.session.BindF32(ctx, resident, label, bind.node, bind.data); err != nil {
			return nil, errors.Join(fmt.Errorf("wan camera adapter: bind %s: %w", bind.node.Name, err), a.session.Release(context.WithoutCancel(ctx), resident))
		}
	}
	prog := &wanCamAdapterProgram{resident: resident, input: input, output: output}
	a.programs[key] = prog
	return prog, nil
}

// Project runs PixelUnshuffle(8) and control_adapter over cameraEmb of shape
// [24, tLat, height, width], returning the token-major [tLat*(height/16)*(width/16)*dim]
// additive bias for patch_embedding output.
func (a *WanCamAdapter) Project(ctx context.Context, cameraEmb []float32, tLat, height, width int) ([]float32, error) {
	if a == nil {
		return nil, errors.New("wan camera adapter: nil adapter")
	}
	if !checked.PositiveInts(tLat, height, width) || height%16 != 0 || width%16 != 0 {
		return nil, fmt.Errorf("wan camera adapter: invalid shape t=%d %dx%d", tLat, width, height)
	}
	camC := a.inDim / 64
	if len(cameraEmb) != camC*tLat*height*width {
		return nil, fmt.Errorf("wan camera adapter: embedding has %d elements, want %d", len(cameraEmb), camC*tLat*height*width)
	}
	h8, w8 := height/8, width/8
	gridH, gridW := height/16, width/16
	prog, err := a.programFor(ctx, h8, w8)
	if err != nil {
		return nil, err
	}
	frameTokens := gridH * gridW * a.dim
	out := make([]float32, tLat*frameTokens)
	inBuf := make([]float32, h8*w8*a.inDim)
	hw := height * width
	for t := range tLat {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		// PixelUnshuffle(8): [camC, H, W] -> HWC [H/8, W/8, camC*64]
		for y := range h8 {
			for x := range w8 {
				dstBase := (y*w8 + x) * a.inDim
				for c := range camC {
					chBase := (c*tLat + t) * hw
					cDst := dstBase + c*64
					for dy := range 8 {
						srcRow := chBase + (y*8+dy)*width + x*8
						copy(inBuf[cDst+dy*8:cDst+dy*8+8], cameraEmb[srcRow:srcRow+8])
					}
				}
			}
		}
		res, err := a.session.Execute(ctx, prog.resident, map[*tensor.Tensor]reference.Value{
			prog.input: {Shape: prog.input.Shape, Data: inBuf},
		})
		if err != nil {
			return nil, fmt.Errorf("wan camera adapter: frame %d: %w", t, err)
		}
		copy(out[t*frameTokens:(t+1)*frameTokens], res[prog.output].Data)
	}
	return out, nil
}

// Close releases all compiled GPU programs and the device session.
func (a *WanCamAdapter) Close(ctx context.Context) error {
	if a == nil {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.session == nil {
		return nil
	}
	progs := make([]*graphruntime.ResidentProgram, 0, len(a.programs))
	for _, p := range a.programs {
		progs = append(progs, p.resident)
	}
	clear(a.programs)
	releaseErr := a.session.Release(context.WithoutCancel(ctx), progs...)
	closeErr := a.session.Close(context.WithoutCancel(ctx))
	a.session = nil
	return errors.Join(releaseErr, closeErr)
}
