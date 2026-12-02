package latentvideo

import (
	"overgo/internal/tensor"
)

// controlBound is what a page needs to offer presets for one numeric
// request field: the profile's default, the step a valid value moves by
// (the VAE stride times the patch size on that axis; zero when any
// value is valid) and, for a frame count, the frames one second holds.
type controlBound struct {
	Default, Step, Rate int
}

// profileControlBounds derives the bounds of the Wan request's geometry
// from the profile's generation policy and the denoiser's patch size:
// width and height move by the spatial stride, frames by the temporal
// stride at the profile's sample rate, steps default without a stride.
func profileControlBounds(profile Profile, config DenoiserConfig) map[string]controlBound {
	stride := func(axis int) int { return profile.Policy.VAEStride[axis] * config.PatchSize[axis] }
	return map[string]controlBound{
		"width":  {Default: profile.Generation.Width, Step: stride(tensor.PairedExtent)},
		"height": {Default: profile.Generation.Height, Step: stride(tensor.SingletonExtent)},
		"frames": {Default: profile.Generation.Frames, Step: stride(tensor.FirstOffset), Rate: profile.SampleFPS},
		"steps":  {Default: profile.Generation.Steps},
	}
}

// ControlBounds resolves the profile and the denoiser config of the model
// at directory and derives the request's bounds from them. A student's
// frames move by a whole chunk of its policy, the latent frames it denoises
// together, and its configuration is its base's.
func ControlBounds(directory string) (map[string]controlBound, error) {
	profile, err := ResolveProfile(directory)
	if err != nil {
		return nil, err
	}
	chunk := tensor.SingletonExtent
	if IsWanStudent(directory) {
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
	return bounds, nil
}
