package latentvideo

import (
	"overgo/internal/tensor"
)

// controlBound gives a text default or the default and stride of a numeric control.
// A frame count also carries the number of frames in one second.
type controlBound struct {
	Default, Step, Rate int
	Text                string
}

// profileControlBounds derives the bounds of the Wan request's geometry
// from the profile's generation policy and the denoiser's patch size:
// width and height move by the spatial stride, frames by the temporal
// stride at the profile's sample rate, steps default without a stride.
func profileControlBounds(profile Profile, config DenoiserConfig) map[string]controlBound {
	stride := func(axis int) int { return profile.Policy.VAEStride[axis] * config.PatchSize[axis] }
	return map[string]controlBound{
		"width":       {Default: profile.Generation.Width, Step: stride(tensor.PairedExtent)},
		"height":      {Default: profile.Generation.Height, Step: stride(tensor.SingletonExtent)},
		"frames":      {Default: profile.Generation.Frames, Step: stride(tensor.FirstOffset), Rate: profile.SampleFPS},
		"steps":       {Default: profile.Generation.Steps},
		"seed":        {Default: int(profile.Generation.Seed)},
		"guide_scale": {Default: int(profile.Generation.GuideScale)},
		"shift":       {Default: int(profile.Generation.Shift)},
	}
}

// ControlBounds resolves the profile and the denoiser config of the model
// at directory and derives the request's bounds from them. A student's
// frames move by a whole chunk of its policy, the latent frames it denoises
// together, and its configuration is its base's.
func ControlBounds(directory string) (map[string]controlBound, error) {
	preset := officialExclusivePreset(directory)
	profile, err := ResolveProfile(directory)
	if err != nil {
		return nil, err
	}
	chunk := tensor.SingletonExtent
	studentModel := IsWanStudent(directory)
	if studentModel {
		student, err := resolveWanStudent(directory)
		if err != nil {
			return nil, err
		}
		directory, chunk = student.base, student.policy.FramesPerChunk
	} else if IsWanOfficial(directory) {
		directory = officialDefaultDenoiser(directory)
	}
	config, err := LoadDenoiserConfig(directory, profile.Policy)
	if err != nil {
		return nil, err
	}
	bounds := profileControlBounds(profile, config)
	frames := bounds["frames"]
	frames.Step *= chunk
	bounds["frames"] = frames
	if !studentModel {
		if preset != "" {
			bounds["preset"] = controlBound{Text: preset}
		}
		sample, err := resolveWanSampling(profile.Generation.Sampler, profile.Generation.Schedule)
		if err != nil {
			return nil, err
		}
		bounds["sampler"] = controlBound{Text: sample.Sampler}
		bounds["negative_prompt"] = controlBound{Text: referenceNegativePrompt}
		if sample.Schedule != "" {
			bounds["schedule"] = controlBound{Text: sample.Schedule}
		}
	}
	return bounds, nil
}
