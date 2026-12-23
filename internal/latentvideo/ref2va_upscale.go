package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/corepool"
	"overgo/internal/cuda/cudnn"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/safetensors"
)

// MiniMaxH3LatentUpscaler, ComfyUI 892d255e7. All activations are
// channel-first [C,T,H,W]. The temporal extent never changes.
const (
	refWidth          = 512
	refGroups         = 32
	refUpscalerDigest = "043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2"
)

type refUpscaler struct {
	ctx                   context.Context
	model                 *safetensors.Source
	state                 *device.State
	library               *cudnn.Library
	frames, height, width int
	err                   error
}

func (u *refUpscaler) read(name string) []float32 {
	if u.err == nil {
		u.err = u.ctx.Err()
	}
	if u.err != nil {
		return nil
	}
	var data []float32
	data, u.err = safetensors.ReadF32(u.model.Tensors[name])
	return data
}

// The pinned model fixes the shapes. Keep a single filter live at a time.
func (u *refUpscaler) conv(x []float32, name string) []float32 {
	w, b := u.read(name+".weight"), u.read(name+".bias")
	if u.err != nil {
		return nil
	}
	shape := u.model.Tensors[name+".weight"].Shape
	kernel := int(shape[2])
	pad := kernel / 2
	spec := cudnn.Shape{Frames: u.frames, Height: u.height, Width: u.width, In: int(shape[1]), Out: int(shape[0]), Kernel: [3]int{kernel, kernel, kernel}, Stride: [3]int{1, 1, 1}, Pad: [3]int{pad, pad, pad}}
	n := u.frames * u.height * u.width
	out := make([]float32, n*spec.Out)
	u.err = u.convolve(spec, x, w, out)
	if u.err != nil {
		return nil
	}
	splitChannels(spec.Out, func(c int) {
		row := out[c*n:][:n]
		for i := range row {
			row[i] += b[c]
		}
	})
	return out
}

func (u *refUpscaler) convolve(shape cudnn.Shape, x, w, out []float32) (err error) {
	if err := checked.Length(x, shape.In, shape.Frames, shape.Height, shape.Width); err != nil {
		return err
	}
	plan, err := u.library.Plan(shape, cudnn.DataF32, cudnn.DataF32)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, u.library.Release(plan)) }()
	d := u.state.Driver
	var ptr [4]driver.DevicePtr
	for i, n := range []uint64{uint64(len(driver.Bytes(x))), uint64(len(driver.Bytes(w))), uint64(len(driver.Bytes(out))), plan.Workspace} {
		if n == 0 {
			continue
		}
		ptr[i], err = d.MemAlloc(n)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, d.MemFree(ptr[i])) }()
	}
	if err = d.MemcpyHtoD(ptr[0], driver.Bytes(x)); err != nil {
		return err
	}
	if err = d.MemcpyHtoD(ptr[1], driver.Bytes(w)); err != nil {
		return err
	}
	if err = u.library.Forward(plan, ptr[0], ptr[1], ptr[3], ptr[2]); err != nil {
		return err
	}
	if err = d.StreamSynchronize(u.state.Stream); err != nil {
		return err
	}
	return d.MemcpyDtoH(driver.Bytes(out), ptr[2])
}

func splitChannels(n int, apply func(int)) {
	corepool.Cores.Split(n, min(n, corepool.Cores.Size()), func(start, end int) {
		for i := start; i < end; i++ {
			apply(i)
		}
	})
}

func (u *refUpscaler) linear(x []float32, name string) []float32 {
	weight, bias := u.read(name+".weight"), u.read(name+".bias")
	if u.err != nil {
		return nil
	}
	y := make([]float32, len(bias))
	hostmath.LinearBias(y, x, weight, bias, 1, len(x), len(bias))
	return y
}

func (u *refUpscaler) activate(x []float32, name string, mod []float32) []float32 {
	w, b := u.read(name+".weight"), u.read(name+".bias")
	if u.err != nil {
		return nil
	}
	n := len(x) / refWidth
	const group = refWidth / refGroups
	out := make([]float32, len(x))
	splitChannels(refGroups, func(g int) {
		span := x[g*group*n:][:group*n]
		var sum, sq float64
		for _, v := range span {
			sum += float64(v)
			sq += float64(v) * float64(v)
		}
		mean := sum / float64(len(span))
		inv := float32(1 / math.Sqrt(max(0, sq/float64(len(span))-mean*mean)+1e-5))
		for c := g * group; c < (g+1)*group; c++ {
			scale, bias := w[c], b[c]
			if mod != nil {
				scale *= 1 + mod[c]
				bias = bias*(1+mod[c]) + mod[c+refWidth]
			}
			row := out[c*n:][:n]
			for i, v := range x[c*n:][:n] {
				row[i] = (v-float32(mean))*inv*scale + bias
			}
			hostmath.SiLUInPlace(row)
		}
	})
	return out
}

func (u *refUpscaler) temporal(x []float32, name string) []float32 {
	weight, bias := u.read(name+".dwconv.weight"), u.read(name+".dwconv.bias")
	if u.err != nil {
		return nil
	}
	out := make([]float32, len(x))
	area := u.width * u.height
	plane := area * u.frames
	splitChannels(refWidth, func(c int) {
		y := out[c*plane:][:plane]
		source := x[c*plane:][:plane]
		for i := range y {
			y[i] = bias[c]
		}
		for k, w := range weight[c*5:][:5] {
			offset := (k - 2) * area
			for i := max(0, -offset); i < min(plane, plane-offset); i++ {
				y[i] += w * source[i+offset]
			}
		}
	})
	return u.conv(out, name+".pwconv")
}

func (u *refUpscaler) blocks(x, embedding []float32, bank string) []float32 {
	// Each pair of residual blocks has a depthwise temporal block between them.
	for i := 0; ; i++ {
		if u.err != nil {
			return nil
		}
		name := fmt.Sprintf("%s_blocks.%d", bank, i)
		var y []float32
		if _, ok := u.model.Tensors[name+".dwconv.weight"]; ok {
			y = u.temporal(u.activate(x, name+".norm", nil), name)
		} else if _, ok := u.model.Tensors[name+".in_layers.2.weight"]; ok {
			mod := u.linear(embedding, name+".emb_layers.1")
			h := u.conv(u.activate(x, name+".in_layers.0", nil), name+".in_layers.2")
			y = u.conv(u.activate(h, name+".out_norm", mod), name+".out_layers.2")
		} else {
			return x
		}
		if u.err != nil {
			return nil
		}
		for j, v := range y {
			x[j] += v
		}
	}
}

func (u *refUpscaler) run(video []float32, h, w int) ([]float32, error) {
	// The upscaler was trained with a second normalization of the VAE latent.
	for i := range video {
		c := i / (len(video) / fl2vaChannels)
		video[i] = (video[i] - fl2vaVAEMean[c]) / fl2vaVAEStd[c]
	}
	scale := (float64(h)/float64(u.height) + float64(w)/float64(u.width)) / 2
	emb := u.linear([]float32{float32(scale - 1)}, "embed.0")
	hostmath.SiLUInPlace(emb)
	emb = u.linear(emb, "embed.2")
	hostmath.SiLUInPlace(emb)
	x := u.blocks(u.conv(video, "conv_in"), emb, "in")
	if u.err != nil {
		return nil, u.err
	}
	// Trilinear interpolation with unchanged time is bilinear in each plane.
	resized := make([]float32, refWidth*u.frames*h*w)
	area := u.height * u.width
	for i := range refWidth * u.frames {
		if err := u.ctx.Err(); err != nil {
			return nil, err
		}
		pixels, err := media.BilinearLikeComfyUI(x[i*area:][:area], u.height, u.width, 1, h, w)
		if err != nil {
			return nil, err
		}
		copy(resized[i*h*w:], pixels)
	}
	u.height, u.width = h, w
	y := u.blocks(resized, emb, "out")
	out := u.conv(u.activate(y, "norm_out", nil), "conv_out")
	if u.err != nil {
		return nil, u.err
	}
	for i := range out {
		c := i / (len(out) / fl2vaChannels)
		out[i] = out[i]*fl2vaVAEStd[c] + fl2vaVAEMean[c]
	}
	if !checked.AllFinite32(out) {
		return nil, errors.New("Ref2VA: nonfinite upscale")
	}
	return out, nil
}

// UpscaleRef2VA takes one unmasked AV carrier into the refinement grid.
// Audio is copied verbatim. The model and input files are never modified.
func UpscaleRef2VA(ctx context.Context, path, input, output string, width, height int) (err error) {
	if _, err := os.Lstat(output); err == nil {
		return fmt.Errorf("%s: %w", output, os.ErrExist)
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	clip, err := safetensors.OpenFile(input)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, clip.Close()) }()
	if _, ok := clip.Tensors["noise_mask"]; ok {
		return errors.New("Ref2VA latent upscale would discard the motion noise_mask")
	}
	v, a := clip.Tensors["video"], clip.Tensors["audio"]
	if len(a.Shape) != 4 || !slices.Equal(a.Shape[:3], []uint64{1, audioChannels, audioStreams}) || a.Shape[3] == 0 || a.DType != "F32" {
		return errors.New("Ref2VA: expected F32 stereo audio [1,32,2,T]")
	}
	if len(clip.Tensors) != 2 || len(v.Shape) != 5 || v.DType != "F32" || v.Shape[0] != 1 || v.Shape[1] != fl2vaChannels || v.Shape[2] == 0 || v.Shape[3] == 0 || v.Shape[4] == 0 {
		return errors.New("Ref2VA: expected F32 video [1,24,T,H,W] and audio")
	}
	if width <= 0 || height <= 0 || width%32 != 0 || height%32 != 0 || width > 4096 || height > 4096 {
		return errors.New("Ref2VA: invalid output canvas")
	}
	h, w := height/fl2vaStride, width/fl2vaStride
	if uint64(h) < v.Shape[3] || uint64(w) < v.Shape[4] || v.Shape[2] > math.MaxInt32/uint64(h*w*refWidth) || a.Shape[3] > math.MaxInt32/(audioChannels*audioStreams) {
		return errors.New("Ref2VA: incompatible upscale geometry")
	}
	video, err := safetensors.ReadF32(v)
	if err != nil {
		return err
	}
	audio, err := safetensors.ReadF32(a)
	if err != nil {
		return err
	}
	if !checked.AllFinite32(video) || !checked.AllFinite32(audio) {
		return errors.New("Ref2VA: nonfinite input")
	}
	metadata := clip.Metadata[v.Shard]
	frames := int(v.Shape[2])
	if uint64(h) != v.Shape[3] || uint64(w) != v.Shape[4] {
		video, err = resizeRef2VA(ctx, path, video, frames, int(v.Shape[3]), int(v.Shape[4]), h, w)
		if err != nil {
			return err
		}
		metadata = map[string]string{"upscaler": refUpscalerDigest}
	}
	dir, err := os.MkdirTemp(filepath.Dir(output), ".upscale-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	tmp := filepath.Join(dir, "clip.safetensors")
	if err := safetensors.Save(tmp, map[string][]float32{"video": video, "audio": audio}, map[string][]int{"video": {1, fl2vaChannels, frames, h, w}, "audio": {1, audioChannels, audioStreams, int(a.Shape[3])}}, metadata); err != nil {
		return err
	}
	return os.Link(tmp, output)
}

func resizeRef2VA(ctx context.Context, path string, video []float32, frames, height, width, h, w int) (result []float32, err error) {
	model, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, model.Close()) }()
	shards, err := model.ShardDigests()
	if err != nil {
		return nil, err
	}
	if len(shards) != 1 || fmt.Sprintf("%x", shards[0].Digest) != refUpscalerDigest {
		return nil, errors.New("Ref2VA: expected MiniMax H3 latent upscaler 3D conv v1 fp16")
	}
	worker, err := device.New(0)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, worker.Close()) }()
	err = worker.Do(ctx, func(state *device.State) (err error) {
		lib, err := cudnn.Open(state.Stream)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, lib.Close()) }()
		u := refUpscaler{ctx: ctx, model: model, state: state, library: lib, frames: frames, height: height, width: width}
		result, err = u.run(video, h, w)
		return err
	})
	return result, err
}
