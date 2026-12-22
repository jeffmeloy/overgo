package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/strictjson"
	"overgo/internal/workflowruntime"
)

// FL2VAClip pairs signed planar RGB frames with the unpacked audio latent.
type FL2VAClip struct {
	Video       SourceVideo `json:"video"`
	AudioLatent []float32   `json:"audio_latent,omitempty"`
	Format      ClipFormat  `json:"output_format,omitempty"`
}

// Validate checks the frame grid and both tensor lengths before opening any weights.
func (clip FL2VAClip) Validate() error {
	v := clip.Video
	if clip.Format != "" && clip.Format != mp4Clip && clip.Format != webmClip {
		return errors.New("FL2VA: output_format must be mp4 or webm")
	}
	if v.Channels != media.RGBChannels || !checked.AllFinite32(v.Pixels) {
		return errors.New("FL2VA: expected finite RGB frames")
	}
	if err := media.ValidatePlanarVideo(v.Pixels, v.Channels, v.Frames, v.Height, v.Width); err != nil {
		return err
	}
	p := FL2VA(clip.AudioLatent != nil, false, false)
	if err := p.CheckClip(v.Width, v.Height, v.Frames, p.FPS); err != nil {
		return err
	}
	if p.Audio && (len(clip.AudioLatent) != audioTicks(v.Frames, p.FPS)*audioStreams*audioChannels || !checked.AllFinite32(clip.AudioLatent)) {
		return errors.New("FL2VA: expected finite stereo audio latents on the video clock")
	}
	return nil
}

// FL2VAAudioPath locates the optional decoder beside the video VAE.
func FL2VAAudioPath(root string) string {
	return filepath.Join(root, "vae", "minimax_h3_audio_vae_fp32.safetensors")
}

// FL2VAOutput binds the final clip to its recipe's decoder slots.
type FL2VAOutput struct {
	profile   FL2VAProfile
	audioPath string
	audioID   artifact.ID
}

// LoadFL2VAOutput checks the decoder slots against the stored profile.
// A later file cannot add an audio slot.
func LoadFL2VAOutput(ctx context.Context, store artifact.Repository, root string, program recipe.Program, clip FL2VAClip) (FL2VAOutput, error) {
	var output FL2VAOutput
	def := program.Definition()
	profileID, _ := def.PrimaryDependency(recipe.DependencyProfile)
	content, err := artifact.RequireTypedContent(ctx, store, profileID)
	if err != nil {
		return output, err
	}
	if err := strictjson.DecodeBytes(content.Data, &output.profile); err != nil {
		return output, err
	}
	p := output.profile
	_, audio := def.Dependency(recipe.DependencyModel, 4)
	if p != FL2VA(audio, p.Vision, p.Connector) || audio != (clip.AudioLatent != nil) {
		return output, errors.New("FL2VA: clip and decoder slots differ from profile")
	}
	for i, role := range []string{"vae/weights", "audio_vae/weights"} {
		if i == 1 && !audio {
			break
		}
		id, _ := def.Dependency(recipe.DependencyModel, uint32(3+i))
		m, found, err := store.Manifest(ctx, id)
		if err != nil {
			return output, err
		}
		if !found || len(m.Components) != 1 || m.Components[0].Name != role {
			return output, fmt.Errorf("FL2VA: missing bound %s", role)
		}
		if i == 1 {
			output.audioID = m.Components[0].Artifact
			output.audioPath = FL2VAAudioPath(root)
		}
	}
	return output, nil
}

type fl2vaTracks struct {
	clip  FL2VAClip
	audio media.DecodedAudio
}

func (o FL2VAOutput) tracks(ctx context.Context, clip FL2VAClip) (fl2vaTracks, error) {
	tracks := fl2vaTracks{clip: clip}
	if !o.profile.Audio {
		return tracks, nil
	}
	audio, err := decodeAudio(ctx, o.audioPath, o.audioID, clip.AudioLatent, clip.Video.Frames, o.profile.FPS)
	tracks.audio = audio
	return tracks, err
}

func (o FL2VAOutput) mux(ctx context.Context, tracks fl2vaTracks) (EncodedVideo, error) {
	v := tracks.clip.Video
	return muxClip(ctx, tracks.clip.Format, o.profile.FPS, tracks.audio, func(sink VideoFrameSink) error {
		spatial := v.Width * v.Height
		frame := make([]float32, v.Channels*spatial)
		for i := range v.Frames {
			if err := context.Cause(ctx); err != nil {
				return err
			}
			if err := media.CopyPlanarFrames(frame, 1, 0, v.Pixels, v.Frames, i, v.Channels, 1, spatial); err != nil {
				return err
			}
			if err := sink(i, frame, v.Height, v.Width); err != nil {
				return err
			}
		}
		return nil
	})
}

// RegisterFL2VAOutput registers the paired tensor form of a packed video request.
func RegisterFL2VAOutput(runtime *workflowruntime.Runtime, modelID artifact.ID, o FL2VAOutput) error {
	return workflowruntime.RegisterContextPipeline(runtime, modelID,
		modelrecipe.ModuleLatentVideoPrepare, func(_ context.Context, c FL2VAClip) (FL2VAClip, error) { return c, c.Validate() },
		modelrecipe.ModuleLatentVideoIntegrate, o.tracks,
		modelrecipe.ModuleLatentVideoDecode, o.mux, VideoContent)
}
