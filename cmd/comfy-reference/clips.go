package main

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"image/gif"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"time"

	"overgo/internal/media"
	"overgo/internal/quietmachine"
)

// maxRecordedClipFrames bounds the frames extracted from a recorded ComfyUI clip.
const maxRecordedClipFrames = 512

// recordedClip describes a recorded video/animated clip output alongside its decoded PNG frames.
type recordedClip struct {
	Node   string         `json:"node"`
	Kind   string         `json:"kind"`
	File   string         `json:"file"`
	SHA256 string         `json:"sha256"`
	Bytes  int            `json:"bytes"`
	Width  int            `json:"width"`
	Height int            `json:"height"`
	FPS    float64        `json:"fps"`
	Frames []recordedFile `json:"frames"`
}

// isClipFile reports whether a kept ComfyUI output entry is a video or animated clip whose frames should be decoded.
func isClipFile(kind, name string) bool {
	if kind == "videos" || kind == "gifs" {
		return true
	}
	switch strings.ToLower(filepath.Ext(name)) {
	case ".mp4", ".webm", ".mkv", ".mov", ".gif":
		return true
	default:
		return false
	}
}

// clipFPS determines the clip's frame rate from MP4 boxes, GIF delays, or the workflow's CreateVideo node. A clip whose
// container is MP4 or GIF by its name and does not read as one is an error.
func clipFPS(data []byte, name string, request map[string]apiNode) (float64, error) {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".mp4", ".mov":
		shape, err := media.DecodeMP4Shape(data)
		if err != nil {
			return 0, fmt.Errorf("comfy-reference: clip %s: %w", name, err)
		}
		if shape.FPS > 0 {
			return float64(shape.FPS), nil
		}
	case ".gif":
		decoded, err := gif.DecodeAll(bytes.NewReader(data))
		if err != nil {
			return 0, fmt.Errorf("comfy-reference: clip %s: %w", name, err)
		}
		if len(decoded.Delay) > 0 && decoded.Delay[0] > 0 {
			return 100.0 / float64(decoded.Delay[0]), nil
		}
	}
	for _, node := range request {
		if node.ClassType == "CreateVideo" {
			if fps, ok := node.Inputs["fps"].(float64); ok && fps > 0 {
				return fps, nil
			}
		}
	}
	return 16, nil
}

// extractClip decodes a kept clip's frames into PNGs in folder and returns its recordedClip metadata.
func extractClip(ctx context.Context, folder string, kept recordedFile, data []byte, request map[string]apiNode) (recordedClip, error) {
	fps, err := clipFPS(data, kept.Name, request)
	if err != nil {
		return recordedClip{}, err
	}
	frames, err := media.DecodeEncodedVideo(ctx, data, "", fps, maxRecordedClipFrames)
	if err != nil {
		return recordedClip{}, fmt.Errorf("comfy-reference: decode clip %s: %w", kept.Name, err)
	}
	if len(frames) == 0 {
		return recordedClip{}, fmt.Errorf("comfy-reference: clip %s decoded zero frames", kept.Name)
	}
	bounds := frames[0].Bounds()
	clip := recordedClip{
		Node: kept.Node, Kind: kept.Kind, File: kept.Name, SHA256: kept.SHA256, Bytes: kept.Bytes,
		Width: bounds.Dx(), Height: bounds.Dy(), FPS: fps,
		Frames: make([]recordedFile, 0, len(frames)),
	}
	stem := strings.TrimSuffix(kept.Name, filepath.Ext(kept.Name))
	for index, frame := range frames {
		var buf bytes.Buffer
		if err := png.Encode(&buf, frame); err != nil {
			return recordedClip{}, fmt.Errorf("comfy-reference: encode frame %d of %s: %w", index, kept.Name, err)
		}
		frameBytes := buf.Bytes()
		frameName := fmt.Sprintf("%s-frame-%04d.png", stem, index)
		if err := os.WriteFile(filepath.Join(folder, frameName), frameBytes, fixtureMode); err != nil {
			return recordedClip{}, err
		}
		clip.Frames = append(clip.Frames, recordedFile{
			Node: kept.Node, Kind: "clip_frames", Type: kept.Type,
			Name: frameName, SHA256: hashOf(frameBytes), Bytes: len(frameBytes),
		})
	}
	return clip, nil
}

// validateRecording refuses a fresh recording that omits per-node times or drops a clip output's decoded frames.
func validateRecording(taken recording) error {
	if !taken.Resumed && len(taken.NodeSeconds) == 0 {
		return errors.New("comfy-reference: recording drops per-node execution times")
	}
	byFile := make(map[string]recordedClip, len(taken.Clips))
	for _, clip := range taken.Clips {
		if clip.File == "" || clip.FPS <= 0 || clip.Width <= 0 || clip.Height <= 0 || len(clip.Frames) == 0 {
			return fmt.Errorf("comfy-reference: clip %q drops its frames or rate", clip.File)
		}
		byFile[clip.File] = clip
	}
	for _, file := range taken.Files {
		if isClipFile(file.Kind, file.Name) {
			if _, kept := byFile[file.Name]; !kept {
				return fmt.Errorf("comfy-reference: clip output %q drops its decoded frames", file.Name)
			}
		}
	}
	return nil
}

// holdQuietMachine takes the exclusive side of the quiet machine for a recording unless a parent already holds it.
func (r recorder) holdQuietMachine(ctx context.Context) (func() error, time.Duration, error) {
	if os.Getenv(quietmachine.HeldEnvironment) != "" {
		return func() error { return nil }, 0, nil
	}
	machine := cmp.Or(r.quietMachine, quietmachine.Name)
	out := r.output
	if out == nil {
		out = os.Stderr
	}
	release, waited, err := quietmachine.Await(ctx, machine, true, func() {
		fmt.Fprintln(out, "comfy-reference: waiting for the commit or workload on this machine to finish before recording")
	})
	if err != nil {
		return nil, 0, fmt.Errorf("comfy-reference: quiet machine: %w", err)
	}
	if waited > 0 {
		fmt.Fprintf(out, "comfy-reference: waited %s for a quiet machine before recording\n", waited.Round(time.Millisecond))
	}
	return release, waited, nil
}
