package latentvideo

import (
	"context"
	"errors"

	"overgo/internal/checked"
	"overgo/internal/latentimage"
	"overgo/internal/media"
)

// Ref2VASource is a clip to refine on the sampling pass's canvas. Root
// holds the video and audio VAEs. DrivingAudio, when set on the sample,
// supplies the soundtrack directly and makes Audio unnecessary.
type Ref2VASource struct {
	Root  string
	Video SourceVideo
	Audio media.DecodedAudio
}

func (s Ref2VASample) encodeSource(ctx context.Context) (video, audio []float32, grid [4]int, err error) {
	v := s.Source.Video
	if v.Width != s.Width || v.Height != s.Height || v.Frames != s.Frames {
		return nil, nil, grid, errors.New("Ref2VA: source video must match the sampling canvas and frame count")
	}
	audio = s.DrivingAudio
	if audio == nil {
		if audio, err = encodePerformance(ctx, s.Source.Root, s.Source.Audio, s.Frames); err != nil {
			return nil, nil, grid, err
		}
	}
	ticks := audioTicks(s.Frames, refFPS)
	if checked.Length(audio, audioChannels, audioStreams, ticks) != nil || !checked.AllFinite32(audio) {
		return nil, nil, grid, errors.New("Ref2VA: expected finite source audio on the video clock")
	}
	video, shape, err := EncodeRef2VAVideo(ctx, FL2VAVideoPath(s.Source.Root), v)
	if err != nil {
		return nil, nil, grid, err
	}
	return video, audio, [4]int{shape[1], shape[2], shape[3], ticks}, nil
}

// EncodeRef2VAVideo encodes a source clip's planar unit RGB [3,T,H,W] with
// the H3 video VAE at path. The latent and its shape are [24,t,H/16,W/16].
// A complete clip of 5+17k frames yields 2+5k tokens. For other lengths,
// ComfyUI keeps 5*ceil(T/17)-3 tokens, so the final chunk contributes at
// most five source frames. Pictures use H3Ref2VAPictures independently.
func EncodeRef2VAVideo(ctx context.Context, path string, source SourceVideo) ([]float32, []int, error) {
	if source.Channels != media.RGBChannels {
		return nil, nil, errors.New("Ref2VA: expected a planar RGB video")
	}
	return latentimage.H3Ref2VAVideo(ctx, path, source.Pixels, source.Frames, source.Height, source.Width)
}
