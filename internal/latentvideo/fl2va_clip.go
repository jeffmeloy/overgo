package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"image"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/graphruntime"
	"overgo/internal/heldfile"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
	"overgo/internal/workflowruntime"
)

// FL2VAClip requests a prompt draw or replays pixels or latents on the same frame grid.
type FL2VAClip struct {
	Prompt      string      `json:"prompt,omitempty"`
	Seed        int64       `json:"seed,omitempty"`
	InitImage   string      `json:"init_image,omitempty"`
	EndImage    string      `json:"end_image,omitempty"`
	Video       SourceVideo `json:"video"`
	VideoLatent []float32   `json:"video_latent,omitempty"`
	AudioLatent []float32   `json:"audio_latent,omitempty"`
	Silent      bool        `json:"silent_shot,omitempty"`
	Format      ClipFormat  `json:"output_format,omitempty"`
}

func (clip FL2VAClip) generate() bool {
	return clip.Prompt != "" || clip.InitImage != "" || clip.EndImage != ""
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
	p := FL2VA(clip.AudioLatent != nil, false, false)
	if err := p.CheckClip(v.Width, v.Height, v.Frames, p.FPS); err != nil {
		return err
	}
	if clip.generate() {
		if clip.Seed < 0 || v.Pixels != nil || v.Fitted != nil || clip.VideoLatent != nil || clip.AudioLatent != nil || (strings.TrimSpace(clip.Prompt) == "" && clip.InitImage == "" && clip.EndImage == "") {
			return errors.New("FL2VA: generation expects a prompt or keyframes, a nonnegative seed and no supplied tensors")
		}
		return nil
	}
	if clip.Seed != 0 {
		return errors.New("FL2VA: a seed requires generation")
	}
	if clip.VideoLatent != nil {
		_, fits := checked.ProductInt(v.Width, v.Height, 3, fl2vaKeep+fl2vaOverlap, 4)
		if v.Pixels != nil || !fits || checked.Length(clip.VideoLatent, fl2vaChannels, fl2vaLatentFrames(v.Frames), v.Height/fl2vaStride, v.Width/fl2vaStride) != nil || !checked.AllFinite32(clip.VideoLatent) {
			return errors.New("FL2VA: expected finite video latents matching the frame grid without pixels")
		}
	} else if err := media.ValidatePlanarVideo(v.Pixels, v.Channels, v.Frames, v.Height, v.Width); err != nil {
		return err
	}
	if p.Audio && (len(clip.AudioLatent) != audioTicks(v.Frames, p.FPS)*audioStreams*audioChannels || !checked.AllFinite32(clip.AudioLatent)) {
		return errors.New("FL2VA: expected finite stereo audio latents on the video clock")
	}
	return nil
}

// FL2VAVideoPath locates the video decoder in the packed fileset.
func FL2VAVideoPath(root string) string {
	return filepath.Join(root, "vae", "minimax_h3_video_vae_fp16.safetensors")
}

// FL2VAAudioPath locates the optional decoder beside the video VAE.
func FL2VAAudioPath(root string) string {
	return filepath.Join(root, "vae", "minimax_h3_audio_vae_fp32.safetensors")
}

// FL2VAOutput binds the final clip to its recipe's decoder slots.
type FL2VAOutput struct {
	weights                *FL2VAWeights
	videoCheck, audioCheck *safetensors.FileCheck
	store                  artifact.Reader
	profile                FL2VAProfile
	files                  latentimage.PackedFiles
	lora                   latentimage.FlowLoRA
	videoPath              string
	videoID                artifact.ID
	audioPath              string
	audioID                artifact.ID
}

// FL2VAWeights holds verified checkpoint identities while their component is warm.
// One component lease covers binding and execution.
type FL2VAWeights struct {
	tokenizer             latentimage.H3KeyframeTokenizer
	textScratch           []byte
	text                  *graphruntime.ResidentSession
	textID                artifact.ID
	textPath              string
	transformer           fl2vaResident
	decoder               fl2vaDecoder
	identity              artifact.ID
	video, audio, adapter *safetensors.FileCheck
	release               func() error
}

// DropTransformer releases device state on a failed request. Verified
// host file identities remain usable while the component is leased.
func (w *FL2VAWeights) DropTransformer() error {
	err := errors.Join(w.transformer.session.Close(), w.decoder.session.Close(), w.text.Close())
	w.text = nil
	w.decoder = fl2vaDecoder{}
	w.transformer = fl2vaResident{}
	return err
}

// Close releases both device weights and prompt files on eviction.
func (w *FL2VAWeights) Close() error {
	w.tokenizer = latentimage.H3KeyframeTokenizer{}
	w.textScratch = nil
	err := w.DropTransformer()
	if w.release != nil {
		err = errors.Join(err, w.release())
		w.release = nil
	}
	return err
}

// Load checks every binding again. Overlap ownership so a repeated path
// keeps its stat-checked digest and a moved model drops the old files.
func (w *FL2VAWeights) Load(ctx context.Context, store artifact.Repository, root string, program recipe.Program, clip FL2VAClip) (FL2VAOutput, error) {
	if !clip.generate() {
		return LoadFL2VAOutput(ctx, store, root, program, clip)
	}
	files, _ := FL2VAFiles(root)
	release, err := ownModelDirectories(nil, files.TextEncoder, files.Transformer)
	if err != nil {
		return FL2VAOutput{}, err
	}
	output, err := LoadFL2VAOutput(ctx, store, root, program, clip)
	if err != nil {
		return FL2VAOutput{}, errors.Join(err, release())
	}
	transformer, _ := program.Definition().Dependency(recipe.DependencyModel, 2)
	text, _ := program.Definition().Dependency(recipe.DependencyModel, 1)
	if w.identity != transformer || w.textID != text || w.textPath != files.TextEncoder {
		err = w.Close()
		w.identity, w.textID, w.textPath = transformer, text, files.TextEncoder
	} else {
		if w.decoder.graph != nil && w.decoder.key != output.decoderKey(clip.Video) {
			err = w.decoder.session.Close()
			w.decoder = fl2vaDecoder{}
		}
		if w.release != nil {
			err = errors.Join(err, w.release())
		}
	}
	w.release = release
	output.weights = w
	if w.video == nil {
		identify := heldfile.Session.DigestReader()
		w.video = &safetensors.FileCheck{Identify: identify}
		w.audio = &safetensors.FileCheck{Identify: identify}
		w.adapter = &safetensors.FileCheck{Identify: identify}
	}
	output.videoCheck, output.audioCheck, output.lora.Verified = w.video, w.audio, w.adapter
	return output, err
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
	expected := FL2VA(audio, p.Vision, p.Connector)
	// The profile binds decoder execution choices independently of the frame grid and sampling policy.
	expected.TiledVAE, expected.FlashAttention = p.TiledVAE, p.FlashAttention
	if p != expected || !clip.generate() && audio != (clip.AudioLatent != nil) {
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
		if i == 0 {
			output.videoID = m.Components[0].Artifact
			output.videoPath = FL2VAVideoPath(root)
		} else {
			output.audioID = m.Components[0].Artifact
			output.audioPath = FL2VAAudioPath(root)
		}
	}
	if clip.generate() {
		output.store = store
		if err := output.bindPrompt(ctx, store, root, def); err != nil {
			return output, err
		}
	}
	return output, nil
}

type fl2vaTracks struct {
	preview image.Point // delivery canvas for a resized first pass
	visible int         // optional number of frames to deliver from a padded clip
	clip    FL2VAClip
	audio   func(context.Context) (media.DecodedAudio, error)
}

func (o FL2VAOutput) mux(ctx context.Context, tracks fl2vaTracks) (EncodedVideo, error) {
	v := tracks.clip.Video
	return tracks.muxClip(ctx, o.profile.FPS, func(sink VideoFrameSink) error {
		if tracks.clip.VideoLatent != nil {
			if tracks.visible > 0 && tracks.visible < v.Frames {
				deliver := sink
				sink = func(i int, frame []float32, h, w int) error {
					if i >= tracks.visible {
						return nil
					}
					return deliver(i, frame, h, w)
				}
			}
			return o.decodeVideo(ctx, tracks.clip, 0, sink)
		}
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

// RegisterFL2VAOutput registers generation and replay through the same packed video pipeline.
func RegisterFL2VAOutput(runtime *workflowruntime.Runtime, modelID artifact.ID, o FL2VAOutput) error {
	return workflowruntime.RegisterContextPipeline(runtime, modelID,
		modelrecipe.ModuleLatentVideoPrepare, o.prepare,
		modelrecipe.ModuleLatentVideoIntegrate, o.integrate,
		modelrecipe.ModuleLatentVideoDecode, o.mux, VideoContent)
}
