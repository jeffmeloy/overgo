package latentvideo

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"strconv"

	"overgo/internal/media"
	"overgo/internal/processcontrol"
)

// BookStudio 1d2635d39 compositor.go, ExtractSceneVideoRefMP4 and
// ExtractSceneAudioRefWAV. Both cuts start on the generated take's video
// clock, even when its AAC track ends later. Keep the H.264 round trip.
func decodeLocationReference(ctx context.Context, raw []byte) (clip Ref2VAReferenceClip, err error) {
	if err = context.Cause(ctx); err != nil {
		return clip, err
	}
	grid, err := media.MP4FrameGrid(raw)
	if err != nil {
		return clip, fmt.Errorf("Ref2VA: location take: %w", err)
	}
	if max(grid.Width, grid.Height) > Ref2VA().MaxSide {
		return clip, fmt.Errorf("Ref2VA: location take exceeds %d pixels per side", Ref2VA().MaxSide)
	}
	ffmpeg, err := media.ResolveFFmpeg("", "libx264")
	if err != nil {
		return clip, err
	}
	dir, err := os.MkdirTemp("", "overgo-location-*")
	if err != nil {
		return clip, err
	}
	defer func() { err = errors.Join(err, context.Cause(ctx), os.RemoveAll(dir)) }()
	if err = os.WriteFile(filepath.Join(dir, "take.mp4"), raw, 0o600); err != nil {
		return clip, err
	}
	const seconds = 8
	start := max(0, float64(grid.Frames)/float64(grid.FPS)-seconds)
	duration := strconv.Itoa(seconds)
	_, err = processcontrol.Output(ctx, processcontrol.Command{Path: ffmpeg, Dir: dir, Args: []string{
		"-nostdin", "-v", "error", "-xerror", "-abort_on", "empty_output_stream",
		"-protocol_whitelist", "file", "-f", "mov", "-ss", fmt.Sprintf("%.6f", start), "-i", "take.mp4",
		"-map", "0:v:0", "-t", duration, "-vf", "fps=4,scale=640:360",
		"-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p", "cut.mp4",
		"-map", "0:a:0", "-t", duration, "-ar", strconv.Itoa(audioRate), "-ac", "2", "-c:a", "pcm_s16le", "cut.wav",
	}})
	if err != nil {
		return clip, fmt.Errorf("Ref2VA: cut location reference: %w", err)
	}
	wav, err := os.ReadFile(filepath.Join(dir, "cut.wav"))
	if err != nil {
		return clip, err
	}
	sound, _, err := media.DecodeAudio(ctx, wav, seconds*audioRate*audioStreams)
	if err != nil {
		return clip, err
	}
	frames, err := locationFrames(ctx, dir, ffmpeg)
	if err != nil {
		return clip, err
	}

	// ComfyUI-MiniMaxH3Mod 54f93eb common.py sample_video_for_vae and
	// resize_ref. Sample the whole cut, falling back to its first image
	// below five frames. The 512 short-edge cap only rounds 360 to 352.
	count := min(len(frames)/locationFrameBytes, 22)
	if count < fl2vaOverlap {
		count = 1
	} else {
		count -= (count - fl2vaOverlap) % fl2vaKeep
	}
	sampled := make([]image.Image, count)
	for i := range sampled {
		if err = context.Cause(ctx); err != nil {
			return clip, err
		}
		index := int(math.RoundToEven(float64(i*(len(frames)/locationFrameBytes-1)) / float64(max(1, count-1))))
		sampled[i], err = media.ResizeLikeComfyUI(frames.rgb(index), 640, 352)
		if err != nil {
			return clip, err
		}
	}
	return Ref2VAReferenceClip{Frames: sampled, Sound: &sound}, nil
}

// ComfyUI reads planar GBR floats and truncates to bytes for PIL. Asking
// FFmpeg for RGB24 instead performs a different colour conversion.
const locationFrameBytes = 640 * 360 * 3 * 4

type locationPixels []byte

func locationFrames(ctx context.Context, dir, ffmpeg string) (locationPixels, error) {
	raw, err := processcontrol.Output(ctx, processcontrol.Command{Path: ffmpeg, Dir: dir, Args: []string{
		"-nostdin", "-v", "error", "-xerror", "-i", "cut.mp4", "-vf", "scale=flags=bilinear",
		"-frames:v", "32", "-pix_fmt", "gbrpf32le", "-f", "rawvideo", "-",
	}})
	if err != nil {
		return nil, fmt.Errorf("Ref2VA: decode location cut: %w", err)
	}
	if len(raw) == 0 || len(raw)%locationFrameBytes != 0 {
		return nil, errors.New("Ref2VA: incomplete location cut")
	}
	return raw, nil
}

func (frames locationPixels) rgb(index int) image.Image {
	frame := frames[index*locationFrameBytes:][:locationFrameBytes]
	img := image.NewNRGBA(image.Rect(0, 0, 640, 360))
	for channel, plane := range [...]int{2, 0, 1} {
		src := frame[plane*locationFrameBytes/3:]
		for i := 0; i < len(img.Pix); i += 4 {
			img.Pix[i+channel] = byte(math.Float32frombits(binary.LittleEndian.Uint32(src[i:])) * media.UnitLevels)
			img.Pix[i+3] = media.UnitLevels
		}
	}
	return img
}
