package latentvideo

import (
	"errors"
	"overgo/internal/artifact"
)

// FL2VAProfile describes the first/last-frame H3 variant. Ref2VA uses
// a different conditioner and schedule, and cannot share this profile.
type FL2VAProfile struct {
	Geometry                                  [3]int
	SizeMultiple, FrameOffset, FrameStep, FPS int
	Width, Height, Frames, Steps              int
	Shift, CFG                                float32
	Prediction, Sampler, Schedule             string
	Audio, Vision, Connector                  bool
	FlashAttention, TiledVAE                  bool
}

// FL2VA binds stable-diffusion.cpp 532d2c15's minimax_h3.cpp geometry
// and minimax-h3-fl2va.json grid to the installed four-step turbo LoRA.
func FL2VA(audio, vision, connector bool) FL2VAProfile {
	return FL2VAProfile{
		Geometry: [3]int{2, 24, 3}, SizeMultiple: 32, FrameOffset: 5, FrameStep: 17, FPS: 24,
		Width: 1344, Height: 768, Frames: 56, Steps: 4, Shift: 12, CFG: 1,
		Prediction: "H3_AV_FLOW_PRED", Sampler: "euler", Schedule: "discrete",
		Audio: audio, Vision: vision, Connector: connector, FlashAttention: true, TiledVAE: true,
	}
}

// CheckClip validates the native frame grid after request rounding.
func (p FL2VAProfile) CheckClip(width, height, frames, fps int) error {
	if p.SizeMultiple <= 0 || p.FrameStep <= 0 || width <= 0 || height <= 0 || width%p.SizeMultiple != 0 || height%p.SizeMultiple != 0 || fps != p.FPS || frames < p.FrameOffset || (frames-p.FrameOffset)%p.FrameStep != 0 {
		return errors.New("FL2VA: clip outside the model's spatial, temporal or frame rate constraints")
	}
	return nil
}

// Content names the profile independently of the weights it runs.
func (p FL2VAProfile) Content() (artifact.Content, error) {
	if err := p.CheckClip(p.Width, p.Height, p.Frames, p.FPS); err != nil {
		return artifact.Content{}, err
	}
	return artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo.fl2va-profile.v1"}, p)
}
