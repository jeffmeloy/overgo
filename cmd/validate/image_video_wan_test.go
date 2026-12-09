package main

import (
	"bytes"
	"errors"
	"image/gif"
	"overgo/internal/artifact"
	"reflect"
)

const imageVideoWanSHA256 = "9eb2557509af96b4180b5364ba71da4103d393dbaf01d5abcef75f7cf5280183"

type mediaWanBundle struct {
	Version         uint16                 `json:"version"`
	Source          string                 `json:"source_base"`
	Previous        string                 `json:"previous_source"`
	Protocol        artifact.ID            `json:"protocol"`
	Cases           []mediaRoutedCase      `json:"cases"`
	Numerical       []mediaSharedCheck     `json:"numerical"`
	Instrumentation map[string]artifact.ID `json:"instrumentation"`
	Conditioning    artifact.ID            `json:"conditioning"`
	Inspection      artifact.ID            `json:"full_clip_inspection"`
	Frames          []artifact.ID          `json:"representative_frames"`
	Reuse           artifact.ID            `json:"reuse_binding"`
	Scope           string                 `json:"scope"`
}

// Compare complete decoded GIFs so frame order, pixels, palette and disposal
// remain checked independently of the recorded review. GIF time uses 100 ticks
// per second; cumulative rounding permits at most half a tick of total error.
func checkMediaWanGIF(current, historical []byte, observation imageVideoObservation) error {
	actual, err := gif.DecodeAll(bytes.NewReader(current))
	if err != nil {
		return err
	}
	old, err := gif.DecodeAll(bytes.NewReader(historical))
	if err != nil {
		return err
	}
	delay := 0
	for _, ticks := range actual.Delay {
		if ticks <= 0 {
			return errors.New("nonpositive frame delay")
		}
		delay += ticks
	}
	if len(actual.Image) != observation.Frames || actual.Config.Width != observation.Width || actual.Config.Height != observation.Height || observation.FPS <= 0 {
		return errors.New("video geometry or frame count differs")
	}
	delta := delay*observation.FPS - observation.Frames*100
	if delta < 0 {
		delta = -delta
	}
	if delta*2 > observation.FPS {
		return errors.New("video duration exceeds quantization bound")
	}
	old.Delay = actual.Delay
	if !reflect.DeepEqual(old, actual) {
		return errors.New("video differs beyond corrected delay")
	}
	return nil
}
