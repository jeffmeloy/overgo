package latentvideo

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash"
	"image"
	"math"
	"sync"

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
// EncodeClipLatent and GPU vaeEncoderCUDASession.Encode).
type WanVideoEncoder func(ctx context.Context, plan sourceCodecPlan, source []float32) ([]float32, error)

// WanConditioningRequest holds the resolved visual inputs. The resident
// profile and requested geometry determine the canvas used for encoding.
type WanConditioningRequest struct {
	Mode                                  WanConditioningMode
	Profile                               SourceCodecProfile
	Width, Height, Frames                 int
	StartImages, EndImages, ControlFrames []image.Image
	// GeneratePixels holds one alpha byte per source pixel in frame order.
	// For spatial InP, StartImages supplies the full clip. Neutralize blanks
	// only selected source pixels to 0.5 before the VAE sees them.
	GeneratePixels []byte
	Neutralize     bool
	CLIPVisionPath string
	StartImagePNG  []byte
	CameraMove     string
	CameraSpeed    float64
}

func (p Profile) codecProfile() SourceCodecProfile {
	return SourceCodecProfile{
		InputChannels: media.RGBChannels, LatentChannels: len(p.LatentStats.Mean),
		Stride: p.Policy.VAEStride, LatentStats: p.LatentStats,
	}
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
	if req.GeneratePixels != nil {
		pixels, err := checkedProduct(req.Frames, req.Height, req.Width)
		if err != nil {
			return WanConditioning{}, fmt.Errorf("wan conditioning: spatial mask size: %w", err)
		}
		if len(req.GeneratePixels) != pixels || req.Mode != WanConditioningInP ||
			len(req.StartImages) != req.Frames || len(req.EndImages) != 0 || len(req.ControlFrames) != 0 ||
			req.Profile.Stride[0] != 4 || req.Frames != 1+(latF-1)*4 {
			return WanConditioning{}, errors.New("wan conditioning: spatial InP requires one full mask and source clip on the causal frame grid")
		}
	} else if req.Neutralize {
		return WanConditioning{}, errors.New("wan conditioning: neutralizing requires a pixel mask")
	}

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
		mask := buildWanFrameMask(latF, latH, latW, len(start), len(end))
		if req.GeneratePixels != nil {
			req.selectCells(mask, source, latPlane, latSpatial, latW)
		}
		latent, err := encode(ctx, fullPlan, source)
		if err != nil {
			return WanConditioning{}, err
		}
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

// The first picture fills all four channels at latent time zero. Each
// later picture occupies one channel. A single selected pixel opens its
// spatial cell, but does not erase its neighbours from the source.
func (req WanConditioningRequest) selectCells(mask, source []float32, plane, spatial, width int) {
	stride := req.Profile.Stride
	frame := req.Width * req.Height
	for i, alpha := range req.GeneratePixels {
		if alpha == 0 {
			continue
		}
		if req.Neutralize {
			for c := range media.RGBChannels {
				source[c*len(req.GeneratePixels)+i] = 0
			}
		}
		n, p := i/frame, i%frame
		cell := (p/req.Width/stride[1])*width + (p%req.Width)/stride[2]
		if n == 0 {
			for c := range stride[0] {
				mask[c*plane+cell] = 1
			}
		} else {
			channel := (n - 1) % stride[0]
			time := 1 + (n-1)/stride[0]
			mask[channel*plane+time*spatial+cell] = 1
		}
	}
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

// wanVisualMemo retains the most recent content-addressed visual conditioning
// results (CLIP vision tokens, VAE-encoded conditioning latent, and camera
// bias) for one resident runtime so repeated requests against unchanged input
// pictures or control clips do not re-encode them.
type wanVisualMemo struct {
	mu          sync.Mutex
	clipKey     [sha256.Size]byte
	clipReady   bool
	clipValue   []float32
	condKey     [sha256.Size]byte
	condReady   bool
	condValue   WanConditioning
	cameraKey   [sha256.Size]byte
	cameraReady bool
	cameraValue []float32
}

func (m *wanVisualMemo) clipTokens(clipPath, ditPath string, png []byte, compute func() ([]float32, error)) ([]float32, error) {
	sum := sha256.New()
	writeMemoString(sum, clipPath)
	writeMemoString(sum, ditPath)
	writeMemoUint64(sum, uint64(len(png)))
	_, _ = sum.Write(png)
	var key [sha256.Size]byte
	sum.Sum(key[:0])
	m.mu.Lock()
	if m.clipReady && m.clipKey == key {
		cached := m.clipValue
		m.mu.Unlock()
		return cached, nil
	}
	m.mu.Unlock()
	value, err := compute()
	if err != nil {
		return nil, err
	}
	m.mu.Lock()
	m.clipKey, m.clipValue, m.clipReady = key, value, true
	m.mu.Unlock()
	return value, nil
}

func (m *wanVisualMemo) conditioning(req WanConditioningRequest, compute func() (WanConditioning, error)) (WanConditioning, error) {
	sum := sha256.New()
	writeMemoString(sum, string(req.Mode))
	writeMemoUint64(sum, uint64(req.Width))
	writeMemoUint64(sum, uint64(req.Height))
	writeMemoUint64(sum, uint64(req.Frames))
	writeMemoImages(sum, req.StartImages)
	writeMemoImages(sum, req.EndImages)
	writeMemoImages(sum, req.ControlFrames)
	if req.GeneratePixels != nil || req.Neutralize {
		writeMemoUint64(sum, uint64(len(req.GeneratePixels)))
		_, _ = sum.Write(req.GeneratePixels)
		if req.Neutralize {
			writeMemoString(sum, "neutral")
		}
	}
	var key [sha256.Size]byte
	sum.Sum(key[:0])
	m.mu.Lock()
	if m.condReady && m.condKey == key {
		cached := m.condValue
		m.mu.Unlock()
		return cached, nil
	}
	m.mu.Unlock()
	value, err := compute()
	if err != nil {
		return WanConditioning{}, err
	}
	m.mu.Lock()
	m.condKey, m.condValue, m.condReady = key, value, true
	m.mu.Unlock()
	return value, nil
}

func (m *wanVisualMemo) cameraBias(ditPath, move string, speed float64, width, height, frames int, compute func() ([]float32, error)) ([]float32, error) {
	sum := sha256.New()
	writeMemoString(sum, ditPath)
	writeMemoString(sum, move)
	writeMemoUint64(sum, math.Float64bits(speed))
	writeMemoUint64(sum, uint64(width))
	writeMemoUint64(sum, uint64(height))
	writeMemoUint64(sum, uint64(frames))
	var key [sha256.Size]byte
	sum.Sum(key[:0])
	m.mu.Lock()
	if m.cameraReady && m.cameraKey == key {
		cached := m.cameraValue
		m.mu.Unlock()
		return cached, nil
	}
	m.mu.Unlock()
	value, err := compute()
	if err != nil {
		return nil, err
	}
	m.mu.Lock()
	m.cameraKey, m.cameraValue, m.cameraReady = key, value, true
	m.mu.Unlock()
	return value, nil
}

func writeMemoUint64(h hash.Hash, v uint64) {
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], v)
	_, _ = h.Write(buf[:])
}

func writeMemoString(h hash.Hash, s string) {
	writeMemoUint64(h, uint64(len(s)))
	_, _ = h.Write([]byte(s))
}

func writeMemoImages(h hash.Hash, imgs []image.Image) {
	writeMemoUint64(h, uint64(len(imgs)))
	for _, img := range imgs {
		if img == nil {
			writeMemoUint64(h, 0)
			continue
		}
		b := img.Bounds()
		writeMemoUint64(h, uint64(b.Dx()))
		writeMemoUint64(h, uint64(b.Dy()))
		switch typed := img.(type) {
		case *image.RGBA:
			writeMemoUint64(h, 1)
			for y := b.Min.Y; y < b.Max.Y; y++ {
				row := typed.PixOffset(b.Min.X, y)
				_, _ = h.Write(typed.Pix[row : row+b.Dx()*4])
			}
		case *image.NRGBA:
			writeMemoUint64(h, 2)
			for y := b.Min.Y; y < b.Max.Y; y++ {
				row := typed.PixOffset(b.Min.X, y)
				_, _ = h.Write(typed.Pix[row : row+b.Dx()*4])
			}
		default:
			writeMemoUint64(h, 3)
			var px [8]byte
			for y := b.Min.Y; y < b.Max.Y; y++ {
				for x := b.Min.X; x < b.Max.X; x++ {
					r, g, bl, a := img.At(x, y).RGBA()
					binary.LittleEndian.PutUint16(px[0:2], uint16(r))
					binary.LittleEndian.PutUint16(px[2:4], uint16(g))
					binary.LittleEndian.PutUint16(px[4:6], uint16(bl))
					binary.LittleEndian.PutUint16(px[6:8], uint16(a))
					_, _ = h.Write(px[:])
				}
			}
		}
	}
}
