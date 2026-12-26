package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/safetensors"
)

// The two decoders of the MiniMax H3 fileset 74f340a66930dc5c, which a Ref2VA clip is decoded by as an FL2VA clip is.
const (
	ref2vaVideoVAE = "file:sha256:7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"
	ref2vaAudioVAE = "file:sha256:8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"
	// ComfyUI's VAEDecodeAudio divides a waveform by five times its deviation where that exceeds one.
	ref2vaLoudness = 5
)

// openRef2VADecode binds the decoders under root's vae directory to the video latent of clip and the audio latent of
// sound, a clip on the same grid, or of clip itself where sound is empty.
func openRef2VADecode(ctx context.Context, root, clip, sound string) (o FL2VAOutput, tracks fl2vaTracks, err error) {
	video, audio, grid, _, err := readRef2VALatents(clip)
	if err != nil {
		return o, tracks, err
	}
	if sound != "" {
		var other [4]int
		if _, audio, other, _, err = readRef2VALatents(sound); err != nil {
			return o, tracks, err
		}
		if other[3] != grid[3] {
			return o, tracks, errors.New("Ref2VA: the clip whose audio is decoded runs a different number of ticks")
		}
	}
	o = FL2VAOutput{profile: FL2VA(true, false, false), videoCheck: new(safetensors.FileCheck), audioCheck: new(safetensors.FileCheck),
		videoPath: FL2VAVideoPath(root), audioPath: FL2VAAudioPath(root)}
	if o.videoID, err = artifact.ParseID(ref2vaVideoVAE); err != nil {
		return o, tracks, err
	}
	if o.audioID, err = artifact.ParseID(ref2vaAudioVAE); err != nil {
		return o, tracks, err
	}
	frames := fl2vaOverlap + (grid[0]-2)/fl2vaAdvance*fl2vaKeep
	if grid[0] < 2 || fl2vaLatentFrames(frames) != grid[0] {
		return o, tracks, fmt.Errorf("Ref2VA: %d latent frames are not a whole clip", grid[0])
	}
	held := FL2VAClip{Video: SourceVideo{Channels: media.RGBChannels, Width: grid[2] * fl2vaStride, Height: grid[1] * fl2vaStride, Frames: frames}, VideoLatent: video, AudioLatent: audio, Format: mp4Clip}
	if err := held.Validate(); err != nil {
		return o, tracks, err
	}
	if tracks, err = o.integrate(ctx, fl2vaPrepared{clip: held}); err != nil {
		return o, tracks, err
	}
	decode := tracks.audio
	tracks.audio = func(ctx context.Context) (media.DecodedAudio, error) {
		wave, err := decode(ctx)
		if err != nil {
			return wave, err
		}
		// torch.std over both channels of the clip, with Bessel's correction.
		// Keep the reference gain tied to the generated samples, excluding
		// any partial tick added for the container's end time.
		generated := wave.Samples[:min(len(wave.Samples), grid[3]*audioHop*audioStreams)]
		var sum, squares float64
		for _, x := range generated {
			sum, squares = sum+float64(x), squares+float64(x)*float64(x)
		}
		n := float64(len(generated))
		if scale := ref2vaLoudness * math.Sqrt((squares-sum*sum/n)/(n-1)); scale > 1 {
			for i := range wave.Samples {
				wave.Samples[i] = float32(float64(wave.Samples[i]) / scale)
			}
		}
		return wave, nil
	}
	return o, tracks, nil
}

// decode muxes the original performance or decodes the first pass’s sound at 32 kHz
// as the decode part of a shot (ref2vaPart).
func (c Ref2VAClips) decode(ctx context.Context, root string) (encoded EncodedVideo, err error) {
	err = ref2vaPart(ctx, "decode", func(ctx context.Context) error {
		clip, sound := c.Saved()
		if c.driving != nil {
			sound = ""
		}
		o, tracks, err := openRef2VADecode(ctx, root, clip, sound)
		if err != nil {
			return err
		}
		if c.driving != nil {
			tracks.visible, _, err = performanceGrid(*c.driving)
			if err != nil {
				return err
			}
			tracks.audio = func(context.Context) (media.DecodedAudio, error) { return *c.driving, nil }
		} else if c.phase != 0 {
			decode := tracks.audio
			tracks.audio = func(ctx context.Context) (media.DecodedAudio, error) {
				wave, err := decode(ctx)
				if err == nil {
					wave.Samples, err = alignRef2VASound(ctx, wave.Samples, int(wave.Format.Channels), c.phase)
				}
				return wave, err
			}
		}
		tracks.preview = c.preview
		encoded, err = c.playback.play(ctx, o, tracks, c.driving, c.phase)
		return err
	})
	return encoded, err
}

// DecodeRef2VA writes the selected video with the original driving track, when present.
// Otherwise it uses the first pass’s generated sound, or the clip’s own if there is no first pass.
func (c Ref2VAClips) DecodeRef2VA(ctx context.Context, root, output string) (err error) {
	if _, err := os.Lstat(output); err == nil {
		return fmt.Errorf("%s: %w", output, os.ErrExist)
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	encoded, err := c.decode(ctx, root)
	if err != nil {
		return err
	}
	dir, err := os.MkdirTemp(filepath.Dir(output), ".decode-")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(dir)) }()
	tmp := filepath.Join(dir, "clip.mp4")
	if err := os.WriteFile(tmp, encoded.Data, 0644); err != nil {
		return err
	}
	return os.Link(tmp, output)
}

// The previous clip ends overhang ticks after the video clock. Its PCM
// length is truncated to whole samples. The difference between that
// endpoint and the first clean tick determines the new clip's origin.
func ref2vaSoundPhase(overhang float64, held int) int {
	return ref2vaContext*audioRate/refFPS - held*audioHop + int(math.Ceil(overhang*audioHop))
}

// Match the held PCM and the first kept sample exactly. Return to the
// original clock before the next cut without dropping a block of sound.
// The 40 Hz tick clock has three phases at 24 fps, separated by a third
// of a tick. A positive delay pads only the discarded opening.
// Spread it over the available body, up to the 12 frames separating the
// two holds of a 56-frame shot. The shortest hop, 39 frames, has overlapping
// holds. It still has 17 new frames in which to recover the clock.
func alignRef2VASound(ctx context.Context, pcm []float32, channels, phase int) ([]float32, error) {
	if phase == 0 {
		return pcm, nil
	}
	const cut = ref2vaContext * audioRate / refFPS
	magnitude := max(phase, -phase)
	if channels != audioStreams || magnitude != (audioHop+2)/3 || len(pcm) < (ref2vaContext+fl2vaKeep)*audioRate/refFPS*audioStreams {
		return nil, errors.New("Ref2VA: invalid continuation sound clock")
	}
	// An integral number of polyphase cycles gives an exact endpoint.
	// Include one filter cycle on either side, then discard both margins.
	to := (fl2vaKeep - fl2vaOverlap) * audioRate / refFPS / magnitude
	from := to + phase/magnitude
	begin := cut + 1
	end := begin + to*magnitude
	out := make([]float32, len(pcm))
	copy(out[max(0, phase)*channels:begin*channels], pcm[max(0, -phase)*channels:])
	copy(out[end*channels:], pcm[end*channels:])
	mono := make([]float32, (magnitude+2)*from)
	for c := range channels {
		for i := range mono {
			mono[i] = pcm[(begin-phase-from+i)*channels+c]
		}
		converted, err := media.ResampleTo(ctx, mono, from, to)
		if err != nil {
			return nil, err
		}
		for i := begin; i < end; i++ {
			out[i*channels+c] = min(1, max(-1, converted[to+i-begin]))
		}
	}
	return out, nil
}
