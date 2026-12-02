package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"image"

	"overgo/internal/checked"
	"overgo/internal/media"
)

// WanConditioningMode selects one of the three official Wan 2.1 Fun
// conditioning layouts.
type WanConditioningMode string

const (
	// WanConditioningInP encodes a start picture and optional end picture on a
	// neutral grey canvas with a 4-channel frame mask (in_dim=36: 16 noise + 4
	// inverted mask + 16 latent).
	WanConditioningInP WanConditioningMode = "inp"
	// WanConditioningControl encodes a control clip into channels 0..15 and an
	// optional start picture into channels 16..31 with no mask (in_dim=48: 16
	// noise + 32 latent).
	WanConditioningControl WanConditioningMode = "control"
	// WanConditioningCamera encodes a start picture into channels 0..15 of a
	// zero-normalized latent beside its 4-channel frame mask; WAN21.concat_cond
	// passes the 16 latent channels without the mask into in_dim=32.
	WanConditioningCamera WanConditioningMode = "camera"
)

// WanVideoEncoder encodes a validated planar signed [-1, 1] video into a
// normalized [16, F_lat, H/8, W/8] latent (implemented by both CPU
// EncodeSourceVideo and GPU vaeEncoderCUDASession.Encode).
type WanVideoEncoder func(ctx context.Context, plan sourceCodecPlan, source []float32) ([]float32, error)

// WanConditioningInput carries optional visual conditioning slots (start/end
// pictures or control clip) and CLIP Vision checkpoint/image bytes attached to
// a WanRequest for conditioned Wan 2.1 Fun checkpoints.
type WanConditioningInput struct {
	Mode           WanConditioningMode
	StartImages    []image.Image
	EndImages      []image.Image
	ControlFrames  []image.Image
	CLIPVisionPath string
	StartImagePNG  []byte
	CameraMove     string
	CameraSpeed    float64
}

// WanConditioningRequest specifies the target clip geometry and optional image
// or control-clip slots for one conditioned Wan run.
type WanConditioningRequest struct {
	Mode          WanConditioningMode
	Profile       SourceCodecProfile
	Width, Height int
	Frames        int
	StartImages   []image.Image
	EndImages     []image.Image
	ControlFrames []image.Image
}

// WanConditioning holds the normalized conditioning latent, optional ComfyUI
// concat_mask (0=keep, 1=generate), and the ready-to-concatenate denoiser
// ConditioningLatent (ModelInput) in WAN21.concat_cond channel order.
type WanConditioning struct {
	LatentFrames, LatentHeight, LatentWidth int
	// Latent is the normalized conditioning latent: 16 channels for InP/Camera,
	// 32 channels ([control, start]) for Control.
	Latent []float32
	// Mask is ComfyUI's [4, F_lat, H/8, W/8] concat_mask (0=conditioned,
	// 1=generated) for InP and Camera, and nil for Control.
	Mask []float32
	// ModelInput is the channel-major tensor concatenated after the 16 noisy
	// latent channels for the denoiser (20 ch for InP = [1-Mask, Latent], 32 ch
	// for Control = Latent, 16 ch for Camera = Latent).
	ModelInput []float32
}

// BuildWanConditioning sizes input pictures/frames as ComfyUI's common_upscale
// ("bilinear", "center") does, encodes them through encode, and assembles the
// normalized conditioning latent, optional 4-channel frame mask, and denoiser
// ModelInput.
func BuildWanConditioning(ctx context.Context, encode WanVideoEncoder, req WanConditioningRequest) (WanConditioning, error) {
	if encode == nil {
		return WanConditioning{}, errors.New("wan conditioning: video encoder is nil")
	}
	if !checked.PositiveInts(req.Width, req.Height, req.Frames) {
		return WanConditioning{}, fmt.Errorf("wan conditioning: invalid geometry %dx%dx%d", req.Width, req.Height, req.Frames)
	}
	fullPlan, err := CompileSourceCodecBoundary(req.Profile, SourceVideoShape{
		Channels: req.Profile.InputChannels,
		Frames:   req.Frames,
		Height:   req.Height,
		Width:    req.Width,
	})
	if err != nil {
		return WanConditioning{}, fmt.Errorf("wan conditioning: %w", err)
	}
	latF, latH, latW := fullPlan.Latent.Frames, fullPlan.Latent.Height, fullPlan.Latent.Width
	latC := fullPlan.Latent.Channels
	latSpatial := latH * latW
	latPlane := latF * latSpatial

	encodeSlice := func(frames []image.Image) ([]float32, int, error) {
		if len(frames) > req.Frames {
			frames = frames[:req.Frames]
		}
		plan, err := CompileSourceCodecBoundary(req.Profile, SourceVideoShape{
			Channels: req.Profile.InputChannels,
			Frames:   len(frames),
			Height:   req.Height,
			Width:    req.Width,
		})
		if err != nil {
			return nil, 0, err
		}
		source, err := packComfyScaledPlanar(frames, nil, req.Width, req.Height, len(frames))
		if err != nil {
			return nil, 0, err
		}
		lat, err := encode(ctx, plan, source)
		if err != nil {
			return nil, 0, err
		}
		return lat, plan.Latent.Frames, nil
	}

	switch req.Mode {
	case WanConditioningInP:
		start := req.StartImages
		if len(start) > req.Frames {
			start = start[:req.Frames]
		}
		end := req.EndImages
		if len(end) > req.Frames {
			end = end[len(end)-req.Frames:]
		}
		source, err := packComfyScaledPlanar(start, end, req.Width, req.Height, req.Frames)
		if err != nil {
			return WanConditioning{}, err
		}
		latent, err := encode(ctx, fullPlan, source)
		if err != nil {
			return WanConditioning{}, err
		}
		mask := buildWanFrameMask(latF, latH, latW, len(start), len(end))
		modelInput := make([]float32, len(mask)+len(latent))
		for i, v := range mask {
			modelInput[i] = 1.0 - v
		}
		copy(modelInput[len(mask):], latent)
		return WanConditioning{
			LatentFrames: latF, LatentHeight: latH, LatentWidth: latW,
			Latent: latent, Mask: mask, ModelInput: modelInput,
		}, nil

	case WanConditioningControl:
		// Control has no mask: 32 normalized channels = [control (0..15), start (16..31)],
		// initialized to 0.0 in normalized space (= process_in(process_out(0))).
		latent := make([]float32, 2*latC*latPlane)
		if len(req.ControlFrames) > 0 {
			ctrlLat, ctrlF, err := encodeSlice(req.ControlFrames)
			if err != nil {
				return WanConditioning{}, fmt.Errorf("wan conditioning control clip: %w", err)
			}
			copyF := min(ctrlF, latF)
			for c := range latC {
				copy(latent[c*latPlane:c*latPlane+copyF*latSpatial], ctrlLat[c*ctrlF*latSpatial:(c*ctrlF+copyF)*latSpatial])
			}
		}
		if len(req.StartImages) > 0 {
			startLat, startF, err := encodeSlice(req.StartImages)
			if err != nil {
				return WanConditioning{}, fmt.Errorf("wan conditioning start image: %w", err)
			}
			copyF := min(startF, latF)
			for c := range latC {
				dstBase := (latC + c) * latPlane
				copy(latent[dstBase:dstBase+copyF*latSpatial], startLat[c*startF*latSpatial:(c*startF+copyF)*latSpatial])
			}
		}
		return WanConditioning{
			LatentFrames: latF, LatentHeight: latH, LatentWidth: latW,
			Latent: latent, ModelInput: latent,
		}, nil

	case WanConditioningCamera:
		latent := make([]float32, latC*latPlane)
		var mask []float32
		if len(req.StartImages) > 0 {
			start := req.StartImages
			if len(start) > req.Frames {
				start = start[:req.Frames]
			}
			startLat, startF, err := encodeSlice(start)
			if err != nil {
				return WanConditioning{}, fmt.Errorf("wan conditioning camera start image: %w", err)
			}
			copyF := min(startF, latF)
			for c := range latC {
				copy(latent[c*latPlane:c*latPlane+copyF*latSpatial], startLat[c*startF*latSpatial:(c*startF+copyF)*latSpatial])
			}
			mask = buildWanFrameMask(latF, latH, latW, len(start), 0)
		}
		return WanConditioning{
			LatentFrames: latF, LatentHeight: latH, LatentWidth: latW,
			Latent: latent, Mask: mask, ModelInput: latent,
		}, nil

	default:
		return WanConditioning{}, fmt.Errorf("wan conditioning: unsupported mode %q", req.Mode)
	}
}

// packComfyScaledPlanar creates a signed [-1, 1] planar RGB video of totalFrames
// initialized to 0.0 (= ComfyUI's 0.5 grey canvas), placing centre-crop bilinear
// scaled start frames at the front and end frames at the back.
func packComfyScaledPlanar(start, end []image.Image, width, height, totalFrames int) ([]float32, error) {
	spatial := width * height
	plane := totalFrames * spatial
	out := make([]float32, media.RGBChannels*plane)
	place := func(frameIndex int, img image.Image) error {
		rgb, err := media.ScaleBilinearLikeComfyUI(img, width, height)
		if err != nil {
			return err
		}
		frameOff := frameIndex * spatial
		for i := range spatial {
			at := i * media.RGBChannels
			out[frameOff+i] = 2*rgb[at] - 1
			out[plane+frameOff+i] = 2*rgb[at+1] - 1
			out[2*plane+frameOff+i] = 2*rgb[at+2] - 1
		}
		return nil
	}
	for i, img := range start {
		if err := place(i, img); err != nil {
			return nil, fmt.Errorf("wan conditioning start frame %d: %w", i, err)
		}
	}
	for i, img := range end {
		if err := place(totalFrames-len(end)+i, img); err != nil {
			return nil, fmt.Errorf("wan conditioning end frame %d: %w", i, err)
		}
	}
	return out, nil
}

// buildWanFrameMask builds ComfyUI's [4, latentFrames, latentH, latentW]
// concat_mask (0.0 for conditioned frames, 1.0 for generated frames):
// raw[0 : startCount+3] = 0 when startCount > 0, and
// raw[latentFrames*4 - endCount :] = 0 when endCount > 0.
func buildWanFrameMask(latentFrames, latentH, latentW, startCount, endCount int) []float32 {
	const maskChannels = 4
	totalTime := latentFrames * maskChannels
	raw := make([]float32, totalTime)
	for i := range raw {
		raw[i] = 1.0
	}
	if startCount > 0 {
		limit := min(startCount+3, totalTime)
		for i := range limit {
			raw[i] = 0.0
		}
	}
	if endCount > 0 {
		start := max(totalTime-endCount, 0)
		for i := start; i < totalTime; i++ {
			raw[i] = 0.0
		}
	}
	spatial := latentH * latentW
	plane := latentFrames * spatial
	mask := make([]float32, maskChannels*plane)
	for f := range latentFrames {
		for c := range maskChannels {
			val := raw[f*maskChannels+c]
			if val == 0 {
				continue
			}
			dst := mask[c*plane+f*spatial : c*plane+(f+1)*spatial]
			for i := range dst {
				dst[i] = val
			}
		}
	}
	return mask
}
