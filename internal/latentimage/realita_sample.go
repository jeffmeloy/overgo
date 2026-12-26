package latentimage

import (
	"context"
	"errors"

	"overgo/internal/cuda/device"
	"overgo/internal/media"
	"overgo/internal/torchrng"
)

// Restart reuses a released turn's three immutable prefixes for new speech.
// Portrait augmentation depends on the original seed. The new generator
// consumes those same draws before allocating the new turn's noise.
func (d *Realita) Restart(ctx context.Context, frames, ticks int) error {
	if d.source == nil || d.noise != nil || len(d.history) != 0 || !realitaDuration(frames, ticks) {
		return errors.New("realita: restart needs a released turn and valid speech grid")
	}
	d.frames, d.ticks, d.current = frames, ticks, 0
	return d.initNoise(ctx, nil, nil)
}

// OpenSenseNova/SenseNova-Realita a1441c2c15a4f2fae312bacb2f58ed23d1605ebc,
// pipeline.py _noise_state. The portrait and initial video draws are planar.
// Reserve the entire video as one draw but read only the current time range.
// RefA2V still consumes every audio draw in the shared CUDA generator.
func (d *Realita) initNoise(ctx context.Context, pictures []H3AVReference, refs []float32) error {
	d.noiseFrames = d.frames
	d.noise = torchrng.NewStream(d.seed)
	return d.session.Do(ctx, func(state *device.State) error {
		for i, count := range d.pictureDraws {
			if pictures == nil {
				if _, err := d.noise.Reserve(state, count); err != nil {
					return err
				}
				continue
			}
			pic := pictures[i]
			noise := make([]float32, len(pic.Latent))
			if err := d.noise.FillHost(state, noise); err != nil {
				return err
			}
			rows, _, _, err := media.PackPlanar(noise, h3Channels, pic.Height, pic.Width, h3Patch, media.PatchChannelsFirst)
			if err != nil {
				return err
			}
			PinH3(refs[:len(rows)], rows)
			refs = refs[len(rows):]
		}
		var err error
		d.initial, err = d.noise.Reserve(state, h3Channels*d.frames*d.width*d.height)
		if err != nil {
			return err
		}
		_, err = d.noise.Reserve(state, h3AudioStreams*h3AudioChannels*d.ticks)
		return err
	})
}

// EndSpeech fixes a provisional live draw to the completed recording. Prior
// chunks keep their time ranges and the reserved planar noise keeps its stride.
func (d *Realita) EndSpeech(frames, ticks int) error {
	if !realitaDuration(frames, ticks) || frames > d.frames || d.current > frames/h3RunLatents || d.noise == nil {
		return errors.New("realita: speech ended outside the reserved turn")
	}
	d.frames, d.ticks = frames, ticks
	return nil
}

// scheduler.py RenoiseScheduler, configs/inference.yaml. A shift of five
// applied to linspace(1, 0, 5) gives these four noisy calls and clean end.
// The model head already negates the output. Torch rounds each product
// before the add, including both terms of the fresh noise mixture.
var realitaSigmas = [...]float32{1, 15.0 / 16, 5.0 / 6, 5.0 / 8, 0}

func realitaStep(x, velocity, noise []float32, sigma, target float32) {
	for i, v := range velocity {
		clean := x[i] - float32(sigma*v)
		x[i] = float32((1-target)*clean) + float32(target*noise[i])
	}
}

// Sample advances by one chunk, returning finalized video patch rows
// [frames,height/2,width/2,24,2,2]. Audio is clean planar [32,2,ticks].
// The initial draw is planar, but every step draws directly in patch order.
func (d *Realita) Sample(ctx context.Context, audio []float32) ([]float32, error) {
	if err := context.Cause(ctx); err != nil {
		return nil, err
	}
	start, first := RealitaChunkEnd(d.current-1, d.frames, d.ticks)
	end, last := RealitaChunkEnd(d.current, d.frames, d.ticks)
	if d.noise == nil || end <= start || len(audio) != (last-first)*h3AudioStreams*h3AudioChannels {
		return nil, errors.New("realita: draw ended or unexpected audio extent")
	}
	audio = packH3Audio(audio)
	area := d.width * d.height
	size := (end - start) * area
	noise := make([]float32, h3Channels*size)
	if err := d.session.Do(ctx, func(state *device.State) error {
		for c := range len(noise) / size {
			if err := d.initial.ReadHost(state, noise[c*size:(c+1)*size], (c*d.noiseFrames+start)*area); err != nil {
				return err
			}
		}
		return nil
	}); err != nil {
		return nil, err
	}
	video, _, _, err := media.PackPlanar(noise, h3Channels, (end-start)*d.height, d.width, h3Patch, media.PatchChannelsFirst)
	if err != nil {
		return nil, err
	}
	for i, sigma := range realitaSigmas[:len(realitaSigmas)-1] {
		v, err := d.velocity(ctx, video, audio, sigma)
		if err != nil {
			return nil, err
		}
		if err := d.session.Do(ctx, func(state *device.State) error {
			if err := d.noise.FillHost(state, noise); err != nil {
				return err
			}
			_, err := d.noise.Reserve(state, len(audio))
			return err
		}); err != nil {
			return nil, err
		}
		realitaStep(video, v, noise, sigma, realitaSigmas[i+1])
	}
	if err := d.commit(ctx, video, audio); err != nil {
		return nil, err
	}
	return video, nil
}
