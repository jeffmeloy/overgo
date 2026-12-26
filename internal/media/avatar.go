package media

import (
	"context"
	"image"
)

// AvatarRequest borrows one portrait and the original interleaved recording.
type AvatarRequest struct {
	Portrait       image.Image
	DrivingAudio   DecodedAudio
	Prompt, Motion string
	Width, Height  int
	Seed           int64
	BudgetBytes    uint64
}

// AvatarFrame borrows signed planar RGB for one synchronous callback.
// [SampleStart,SampleEnd) indexes the original recording per channel.
type AvatarFrame struct {
	Index, SampleStart, SampleEnd int
	RGB                           []float32
}

type AvatarClock struct {
	FPS, VisibleFrames, Samples, SampleRate int
}

// SampleAt gives the source sample boundary at a display frame. Adjacent
// frames share a boundary even at fractional rates, and padding is silent.
func (p AvatarClock) SampleAt(frame int) int {
	if frame >= p.VisibleFrames {
		return p.Samples
	}
	return max(frame, 0) * p.SampleRate / p.FPS
}

// AvatarRenderer validates the complete turn on the host before streaming
// from the selected video fileset. A sink error ends the draw.
type AvatarRenderer struct {
	Plan   func(AvatarRequest) (AvatarClock, error)
	Stream func(context.Context, string, AvatarRequest, func(AvatarFrame) error) error
}
