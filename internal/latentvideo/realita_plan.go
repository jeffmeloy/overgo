package latentvideo

import (
	"errors"
	"math"

	"overgo/internal/latentimage"
	"overgo/internal/media"
)

// RealitaPlan follows OpenSenseNova/SenseNova-Realita
// a1441c2c15a4f2fae312bacb2f58ed23d1605ebc, packing.py, pipeline.py and
// streaming.py. Chunk boundaries are computed on demand, in latent units.
// Frames includes model padding. Samples counts source samples per channel.
type RealitaPlan struct {
	media.AvatarClock
	Frames                             int
	VideoLatents, AudioLatents, Chunks int
}

// RealitaChunk gives half-open input ranges for one transformer step over
// time. The same audio range applies independently to both stereo channels.
type RealitaChunk struct {
	VideoStart, VideoEnd int
	AudioStart, AudioEnd int
}

// NewRealitaPlan requires at least one complete seven-latent window, as
// models/vae.py VideoDecoder does. The default clock is the 32 kHz VAE rate.
func NewRealitaPlan(frames int) (RealitaPlan, error) {
	if frames < fl2vaKeep+fl2vaOverlap || frames%fl2vaKeep != fl2vaOverlap || frames > math.MaxInt/audioRate {
		return RealitaPlan{}, errors.New("realita: streaming requires 17*n+5 frames with n >= 1 and a representable sample clock")
	}
	return RealitaPlan{
		Frames: frames, AvatarClock: media.AvatarClock{FPS: refFPS, VisibleFrames: frames, Samples: frames * audioRate / refFPS, SampleRate: audioRate},
		VideoLatents: fl2vaLatentFrames(frames), AudioLatents: audioTicks(frames, refFPS),
		Chunks: frames/fl2vaKeep + 1,
	}, nil
}

// NewRealitaSpeechPlan covers the original recording on the smallest
// streaming grid. Even a one-sample reply needs a complete decoder window.
func NewRealitaSpeechPlan(samples, sampleRate int) (RealitaPlan, error) {
	if samples < 1 || samples > math.MaxInt/refFPS || sampleRate < refFPS {
		return RealitaPlan{}, errors.New("realita: invalid speech duration or sample rate")
	}
	visible, padded := performanceFrames(samples, sampleRate)
	p, err := NewRealitaPlan(max(padded, fl2vaKeep+fl2vaOverlap))
	if err != nil {
		return RealitaPlan{}, err
	}
	p.VisibleFrames, p.Samples, p.SampleRate = visible, samples, sampleRate
	return p, nil
}

func (p RealitaPlan) Chunk(i int) (RealitaChunk, error) {
	if i < 0 || i >= p.Chunks {
		return RealitaChunk{}, errors.New("realita: chunk index outside plan")
	}
	start, first := latentimage.RealitaChunkEnd(i-1, p.VideoLatents, p.AudioLatents)
	end, last := latentimage.RealitaChunkEnd(i, p.VideoLatents, p.AudioLatents)
	return RealitaChunk{start, end, first, last}, nil
}
