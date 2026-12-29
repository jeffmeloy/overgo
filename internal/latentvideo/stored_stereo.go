package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/vitencoder"
)

type storedStereo struct {
	request media.ClipEnhancement
	model   artifact.ID
	load    func(context.Context) (vitencoder.ClipDepth, func() error, error)
}

func newStoredStereo(e media.ClipEnhancement) (*storedStereo, error) {
	if _, err := e.StereoWidth(0); err != nil {
		return nil, err
	}
	path, err := vitencoder.DepthAnythingPath()
	if err != nil {
		return nil, err
	}
	id, err := artifact.IdentifyFile(artifact.KindFile, path)
	if err != nil {
		return nil, err
	}
	if e.Disparity == 0 {
		e.Disparity = media.StereoDisparity
	}
	return &storedStereo{e, id, func(ctx context.Context) (vitencoder.ClipDepth, func() error, error) {
		return vitencoder.OpenClipDepth(ctx, path, id)
	}}, nil
}

func (s *storedStereo) record(codec string) *media.Finish {
	return &media.Finish{Method: fmt.Sprintf("depth-anything-v2-pixel-v1/%s/%d/%g", s.request.Stereo, s.request.Disparity, s.request.Convergence), Scale: 1, Runtime: []artifact.ID{s.model}, Encoder: codec}
}

func (s *storedStereo) outputSize(shape media.MP4Shape) (image.Point, error) {
	// Bound the depth encoder's token grid as for a still selection.
	if max(shape.Width, shape.Height) > 4*min(shape.Width, shape.Height) {
		return image.Point{}, errors.New("crop the video to at most 4:1 before converting to stereo")
	}
	w, err := s.request.StereoWidth(shape.Width)
	return image.Pt(w, shape.Height), err
}

// A preview needs the extrema from the entire source, including frames
// outside its interval. Retain at most one inline artifact of depth planes.
// For larger selections reread depth during packing instead of growing
// memory or scratch with the length of a film.
func (s *storedStereo) stream(ctx context.Context, ffmpeg, dir string, shape media.MP4Shape, from, to int, sink VideoFrameSink) (err error) {
	read, release, err := s.load(ctx)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, release()) }()
	w, h := shape.Width, shape.Height
	unit := make([]float32, w*h*media.RGBChannels)
	estimate := func(raw []byte) ([]float32, error) {
		for i, v := range raw {
			unit[i] = float32(v) / 255
		}
		z, err := read(unit, h, w)
		if err != nil {
			return nil, err
		}
		if len(z) != w*h {
			return nil, errors.New("incomplete stereo depth plane")
		}
		return z, nil
	}
	low, high := float32(math.Inf(1)), float32(math.Inf(-1))
	var cached []float32
	if to-from <= artifact.MaxContentBytes/float32Bytes/w/h {
		cached = make([]float32, 0, (to-from)*w*h)
	}
	err = streamStoredClip(ctx, ffmpeg, dir, shape, 0, shape.Frames, func(i int, raw []byte) error {
		z, err := estimate(raw)
		if err != nil {
			return err
		}
		for _, v := range z {
			low = min(low, v)
			high = max(high, v)
		}
		if cached != nil && i >= from && i < to {
			cached = append(cached, z...)
		}
		return nil
	})
	if err != nil {
		return err
	}
	if !(low <= high) || math.IsInf(float64(low), 0) || math.IsInf(float64(high), 0) {
		return errors.New("non-finite stereo depth")
	}
	output, err := s.outputSize(shape)
	if err != nil {
		return err
	}
	plane := output.X * h
	pixels := make([]float32, plane*media.RGBChannels)
	return streamStoredClip(ctx, ffmpeg, dir, shape, from, to, func(i int, raw []byte) error {
		var depth []float32
		if cached != nil {
			depth = cached[i*w*h : (i+1)*w*h]
		} else {
			z, err := estimate(raw)
			if err != nil {
				return err
			}
			depth = z
		}
		packed, err := s.request.StereoFrame(raw, depth, low, high, w, h)
		if err != nil {
			return err
		}
		storedRGB(pixels, packed)
		return sink(i, pixels, h, output.X)
	})
}
