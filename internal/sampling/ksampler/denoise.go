// Package ksampler is the home of the denoise ComfyUI's KSampler draws a schedule whole above, as ComfyUI
// 7cebca52227c63b4180ceed448cbd7ad22903b6d's comfy/samplers.py states it in KSampler.set_steps: a schedule matches
// ComfyUI's only where it is cut at the same denoise. It declares constants alone, the sampler's definitions.
package ksampler

// FullDenoise is the 0.9999 of "if denoise is None or denoise > 0.9999": above it KSampler draws the schedule whole,
// and at it and below it draws int(steps / denoise) steps and samples the last steps of them.
const FullDenoise = 0.9999
