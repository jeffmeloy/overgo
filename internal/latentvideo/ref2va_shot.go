package latentvideo

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/heldfile"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/workflowruntime"
)

// Ref2VAProfile describes BookStudio's two-pass reference shot: the canvases and frame grid a shot is asked on, the
// first pass's levels, the refinement and the transformer whose bytes it is bound to.
type Ref2VAProfile struct {
	SizeMultiple, MaxSide, FrameOffset, FrameStep, FPS int
	Width, Height, RefineWidth, RefineHeight           int
	Frames                                             int
	Sigmas                                             []float32
	RefineSteps                                        int
	RefineDenoise                                      float64
	RefineSeed                                         int64
	Transformer                                        string
}

// Ref2VA is BookStudio's two-pass Ref2VA shot (overgo-bookstudio 2109cd5ac, internal/bookstudio/h3/recipe.go's v14
// and comfy_worker.go): a pass at full strength through SGUN's five levels (recipe.go's SGUN5StepSigmas),
// MiniMaxH3LatentUpscaleWithModel to the refine canvas, and a refinement of three steps at 0.45 from noise seeded 777
// past the shot's, each stepped by ER-SDE and attending through routed key blocks where the clip is long enough. A
// shot's canvases are multiples of 32 no wider than the 4096 its encoder and upscaler take, and its frames lie on the
// decoder's grid; one of 294 frames is a pinned shot's length. The transformer is
// OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM at f35f94f7, whose card names its licence "other" and ships
// no licence text, so its bytes are what is bound.
func Ref2VA() Ref2VAProfile {
	return Ref2VAProfile{
		SizeMultiple: 32, MaxSide: 4096, FrameOffset: fl2vaOverlap, FrameStep: fl2vaKeep, FPS: refFPS,
		Width: 960, Height: 544, RefineWidth: 1344, RefineHeight: 768, Frames: 294,
		Sigmas:      []float32{1, 0.9825, 0.9234, 0.7207, 0.3604, 0},
		RefineSteps: 3, RefineDenoise: 0.45, RefineSeed: 777,
		Transformer: "948e1d56621f5e76677d515939c716ebf85de8131e4e498013c87ec9e4edba46",
	}
}

// ran is what a shot's clip was made at: its refined size, its frames and the steps of both passes. The scorecard left
// the shot's time out without it and asked for it again in every cycle.
func (p Ref2VAProfile) ran(clip EncodedVideo) media.Preset {
	return media.Preset{Width: clip.Width, Height: clip.Height, Frames: clip.Frames, Steps: len(p.Sigmas) - 1 + p.RefineSteps,
		Sampler: "two-pass ER-SDE", Shift: latentimage.H3VideoShift}
}

// checkClip refuses canvases off the size grid or past its widest side, a refinement no larger than its first pass
// and frames off the decoder's grid. A clip of more rows than the transformer or the card takes is refused where it
// is drawn.
func (p Ref2VAProfile) checkClip(canvases [2]image.Point, frames int) error {
	for _, side := range []int{canvases[0].X, canvases[0].Y, canvases[1].X, canvases[1].Y} {
		if side <= 0 || side > p.MaxSide || side%p.SizeMultiple != 0 {
			return fmt.Errorf("Ref2VA: sides must be positive multiples of %d up to %d", p.SizeMultiple, p.MaxSide)
		}
	}
	if canvases[1].X <= canvases[0].X || canvases[1].Y <= canvases[0].Y || frames < p.FrameOffset || (frames-p.FrameOffset)%p.FrameStep != 0 {
		return errors.New("Ref2VA: expected a refinement canvas larger than the first pass's and frames on the model's grid")
	}
	return nil
}

// Content names the profile independently of the weights it runs.
func (p Ref2VAProfile) Content() (artifact.Content, error) {
	if err := p.checkClip([2]image.Point{{X: p.Width, Y: p.Height}, {X: p.RefineWidth, Y: p.RefineHeight}}, p.Frames); err != nil {
		return artifact.Content{}, err
	}
	return artifact.JSONContent(artifact.JSONContract(artifact.KindProfile, "overgo.ref2va-profile.v1"), p)
}

// Ref2VAFiles names what a shot reads under its fileset's root beside the two decoders (FL2VAVideoPath,
// FL2VAAudioPath): the PRISM transformer, the 32B encoder with its tokenizer, the video VAE that encodes reference
// pictures, and the latent upscaler.
func Ref2VAFiles(root string) (latentimage.PackedFiles, string) {
	return latentimage.PackedFiles{
		Transformer: filepath.Join(root, "diffusion_models", "PRISM_DMAD_PDMD_int8.safetensors"),
		TextEncoder: filepath.Join(root, "text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
		VAE:         FL2VAVideoPath(root),
		Tokenizer:   filepath.Join(root, "tokenizers", "qwen25_tokenizer"),
	}, filepath.Join(root, "latent_upscale_models", "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors")
}

// IsRef2VA recognizes a Ref2VA fileset by its transformer.
func IsRef2VA(root string) bool {
	files, _ := Ref2VAFiles(root)
	info, err := os.Stat(readnotes.Path(files.Transformer))
	return err == nil && !info.IsDir()
}

// Ref2VAPrompt is what a shot is conditioned on at each of its canvases: its words, up to nine pictures in the
// order the words number them, and its reference sounds. Labels is how many sounds the words are tokenized with,
// which a condition exported without waveforms states alone. PlatosKey conditions it through Qwen3.5-4B and the Plato's
// Key adapter under the fileset (latentimage.H3PlatosKeyFileset) in place of the 32B.
type Ref2VAPrompt struct {
	Prompt    string
	Pictures  []image.Image
	Labels    int
	Sounds    []media.DecodedAudio
	PlatosKey bool
}

// ref2vaSound is one reference waveform as the transformer pins it.
type ref2vaSound struct {
	latent []float32
	shape  []int
}

// encodeSounds encodes each reference waveform with the fileset's audio VAE.
func (p Ref2VAPrompt) encodeSounds(ctx context.Context, root string) ([]ref2vaSound, error) {
	sounds := make([]ref2vaSound, len(p.Sounds))
	for i, sound := range p.Sounds {
		var err error
		if sounds[i].latent, sounds[i].shape, err = EncodeRef2VAAudio(ctx, FL2VAAudioPath(root), sound); err != nil {
			return nil, err
		}
	}
	return sounds, nil
}

// encode is the prompt's tokens, states and each token's modality from the encoder it names under root. No recipe binds
// the Plato's Key files, so weights other than those TestMiniMaxH3PlatosKeyEncoder holds to ComfyUI are refused.
func (p Ref2VAPrompt) encode(ctx context.Context, root string, request latentimage.Request) (tokens []int32, hidden []float32, tags []int32, err error) {
	if !p.PlatosKey {
		files, _ := Ref2VAFiles(root)
		return latentimage.H3Ref2VACondition(ctx, files, request, p.Pictures, p.Labels)
	}
	files := latentimage.H3PlatosKeyFileset(root)
	if err := boundFiles(map[string]string{
		files.Key:  "87b74623938878cdeb1f8dfbc47fa1daf6b803e101eb7627f81a9a3ec771670e",
		files.Sink: "164b7dff19ba643afe45664960770e197c39639c29a758d77d1e6df27736f285",
		filepath.Join(files.Donor, "model.safetensors-00001-of-00002.safetensors"): "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
		filepath.Join(files.Donor, "model.safetensors-00002-of-00002.safetensors"): "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
	}); err != nil {
		return nil, nil, nil, err
	}
	key, err := latentimage.OpenH3PlatosKey(files)
	if err != nil {
		return nil, nil, nil, err
	}
	text, err := key.Encode(ctx, request, p.Pictures, p.Labels)
	return text.Rows, text.Hidden, text.Tags, errors.Join(err, key.Close())
}

// write conditions the prompt on one canvas with the fileset under root and saves the file a sampling pass reads: the
// states, each token's modality and the numbered reference latents.
func (p Ref2VAPrompt) write(ctx context.Context, root, output string, canvas image.Point, sounds []ref2vaSound) (tokens, tags []int32, err error) {
	request := latentimage.Request{Prompt: p.Prompt, Width: canvas.X, Height: canvas.Y}
	tokens, hidden, tags, err := p.encode(ctx, root, request)
	if err != nil {
		return nil, nil, err
	}
	tensors := map[string][]float32{"conditioning": hidden, "tags": make([]float32, len(tags))}
	shapes := map[string][]int{"conditioning": {1, len(tokens), len(hidden) / len(tokens)}, "tags": {len(tags)}}
	for i, tag := range tags {
		tensors["tags"][i] = float32(tag)
	}
	latents, err := latentimage.H3Ref2VAPictures(ctx, FL2VAVideoPath(root), request, p.Pictures)
	if err != nil {
		return nil, nil, err
	}
	for i, latent := range latents {
		name := fmt.Sprintf("picture.%d", i+1)
		tensors[name], shapes[name] = latent.Latent, []int{len(latent.Latent) / (latent.Height * latent.Width), 1, latent.Height, latent.Width}
	}
	for i, sound := range sounds {
		name := fmt.Sprintf("audio.%d", i+1)
		tensors[name], shapes[name] = sound.latent, sound.shape
	}
	return tokens, tags, safetensors.Save(output, tensors, shapes, nil)
}

// WriteRef2VACondition conditions a prompt on one canvas with the fileset under root and writes the file
// SampleRef2VA reads to output. It returns the prompt's tokens and each one's modality.
func WriteRef2VACondition(ctx context.Context, root, output string, canvas image.Point, prompt Ref2VAPrompt) (tokens, tags []int32, err error) {
	sounds, err := prompt.encodeSounds(ctx, root)
	if err != nil {
		return nil, nil, err
	}
	return prompt.write(ctx, root, output, canvas, sounds)
}

// Ref2VADraw is one two-pass shot: its prompt, seed, the first pass's canvas and the refinement's, and its frames.
// Continuation, where given, makes it a later hop whose first pass continues from the previous hop's saved tail, and
// Drift pulls that pass toward hop 1's numbers; SaveTail saves the first pass's tail for the next hop.
type Ref2VADraw struct {
	// DrivingAudio is the performance to follow and deliver, distinct from reference voices.
	DrivingAudio *media.DecodedAudio
	Ref2VAPrompt
	Seed         int64
	Canvases     [2]image.Point
	Frames       int
	Continuation string
	Drift        *[2][fl2vaChannels]float32
	SaveTail     bool
}

// Ref2VADrift is hop 1's drift numbers as BookStudio's drift file holds them, [[24 means],[24 deviations]], each
// rounded to float32 from the float64 it is read as, as torch takes them.
func Ref2VADrift(stats [][]float64) (*[2][fl2vaChannels]float32, error) {
	var drift [2][fl2vaChannels]float32
	if len(stats) != len(drift) || len(stats[0]) != fl2vaChannels || len(stats[1]) != fl2vaChannels {
		return nil, errors.New("Ref2VA: drift numbers are [[24 means],[24 deviations]]")
	}
	for i, row := range stats {
		for c, x := range row {
			if drift[i][c] = float32(x); !checked.Finite32(drift[i][c]) {
				return nil, errors.New("Ref2VA: nonfinite drift numbers")
			}
		}
	}
	return &drift, nil
}

// DecodeRef2VASound decodes one reference sound, a WAV or a FLAC, and refuses any not at the audio VAE's rate, which
// ComfyUI would resample. What it decodes is bounded at four samples for each byte of the file, the projector's bound
// for the speech it reads; a FLAC that is mostly digital silence exceeds it and is refused.
func DecodeRef2VASound(ctx context.Context, raw []byte) (media.DecodedAudio, error) {
	sound, _, err := media.DecodeAudio(ctx, raw, 4*uint64(len(raw)))
	if err == nil && sound.Format.SampleRate != audioRate {
		err = fmt.Errorf("Ref2VA: a reference sound is at %d Hz, not %d", sound.Format.SampleRate, audioRate)
	}
	return sound, err
}

// ref2vaPart times one named part of a shot on the ledger the context carries, where it carries one. The part runs
// under a ledger nothing reads, so what it begins inside itself (a graph compiled, a frame taken) stays its own time
// and a shot's ledger names the shot's six parts alone; a section that records device launches still receives them.
func ref2vaPart(ctx context.Context, name string, part func(context.Context) error) error {
	defer processmeasure.Stage(ctx, name)()
	inner, own := processmeasure.WithStages(ctx)
	own.Launches = processmeasure.Recorder(ctx)
	return part(inner)
}

// SampleRef2VAShot draws a shot's latents with the fileset under root into dir, an existing directory: each pass's
// condition and clip in a directory of its own (pass-one, refine) and the first pass resized to the second canvas
// between them. The reference sounds are encoded once for both passes, and the upscaler refuses bytes other than its
// bound ones where it is opened.
func SampleRef2VAShot(ctx context.Context, root, dir string, shot Ref2VADraw) (clips Ref2VAClips, err error) {
	p := Ref2VA()
	if err := p.checkClip(shot.Canvases, shot.Frames); err != nil {
		return clips, err
	}
	if shot.Seed < 0 || shot.Seed > math.MaxInt64-p.RefineSeed {
		return clips, errors.New("Ref2VA: a shot's seed and its refinement's must be nonnegative")
	}
	files, upscaler := Ref2VAFiles(root)
	var openings [2][]float32
	if shot.Continuation != "" {
		if openings, err = ref2vaOpenings(shot.Continuation, shot.Canvases); err != nil {
			return clips, err
		}
	}
	passes := [2]Ref2VASample{
		{Steps: len(p.Sigmas) - 1, Denoise: 1, Seed: shot.Seed, Sigmas: p.Sigmas, Drift: shot.Drift, Continuation: shot.Continuation, Opening: openings[0]},
		{Steps: p.RefineSteps, Denoise: p.RefineDenoise, Seed: shot.Seed + p.RefineSeed, Opening: openings[1]},
	}
	clips.driving = shot.DrivingAudio
	var driving []float32
	var sounds []ref2vaSound
	for i, name := range [2]string{"pass-one", "refine"} {
		own := filepath.Join(dir, name)
		if err := os.Mkdir(own, 0755); err != nil {
			return clips, err
		}
		pass, canvas := passes[i], shot.Canvases[i]
		pass.Condition, pass.Start, pass.Width, pass.Height, pass.Frames = filepath.Join(own, "condition.safetensors"), clips.Upscaled, canvas.X, canvas.Y, shot.Frames
		if err := ref2vaPart(ctx, name+" condition", func(ctx context.Context) (err error) {
			if i == 0 {
				if shot.DrivingAudio != nil {
					driving, err = encodePerformance(ctx, root, *shot.DrivingAudio, shot.Frames)
					if err != nil {
						return err
					}
				}
				if sounds, err = shot.encodeSounds(ctx, root); err != nil {
					return err
				}
			}
			_, _, err = shot.write(ctx, root, pass.Condition, canvas, sounds)
			return err
		}); err != nil {
			return clips, err
		}
		clip := filepath.Join(own, "clip.safetensors")
		pass.DrivingAudio = driving
		if err := ref2vaPart(ctx, name+" sample", func(ctx context.Context) error { return SampleRef2VA(ctx, files.Transformer, clip, pass) }); err != nil {
			return clips, err
		}
		clips.Refined = clip
		if i == 0 {
			clips.First, clips.Upscaled = clip, filepath.Join(dir, "upscaled.safetensors")
			if err := ref2vaPart(ctx, "upscale", func(ctx context.Context) error {
				return UpscaleRef2VA(ctx, upscaler, clip, clips.Upscaled, shot.Canvases[1].X, shot.Canvases[1].Y)
			}); err != nil {
				return clips, err
			}
		}
	}
	if shot.SaveTail {
		return clips.saveTail(dir, shot.Continuation != "")
	}
	return clips, nil
}

// Ref2VAShot is the page request of a two-pass reference shot. Its reference slots are filled in order: the words
// number the pictures (<Picture 1>) and the sounds (<Audio 1>) as the slots do. The step counts and the refinement's
// strength are the recipe's own, which a request may state and may not change. A silent shot is one that takes no
// reference sound, as BookStudio's graph wires none for it: its clip keeps the audio track the model draws, as that
// graph decodes one for every shot. A continued hop names the stored tail a previous hop saved (save_tail, its
// tail_latent_id) and hop 1's drift numbers, as BookStudio's v14 chains hops; both of its passes keep that hop's
// last 22 frames as they are, and all of its frames are returned for the caller to trim, as BookStudio trims ComfyUI's.
// PlatosKey asks for the encoder v14 conditions its films through (Ref2VAPrompt), and a shot that does not name it takes
// the 32B.
type Ref2VAShot struct {
	Prompt        string      `json:"prompt" role:"prompt"`
	Width         int         `json:"width,omitempty" role:"width"`
	Height        int         `json:"height,omitempty" role:"height"`
	Frames        int         `json:"frames,omitempty" role:"frames"`
	Steps         int         `json:"steps,omitempty" role:"steps"`
	Seed          int64       `json:"seed,omitempty" role:"seed"`
	RefineWidth   int         `json:"refine_width,omitempty"`
	RefineHeight  int         `json:"refine_height,omitempty"`
	RefineSteps   int         `json:"refine_steps,omitempty"`
	RefineDenoise float64     `json:"refine_denoise,omitempty"`
	Format        ClipFormat  `json:"output_format,omitempty" role:"format"`
	Silent        bool        `json:"silent_shot,omitempty"`
	Picture1      artifact.ID `json:"reference_1,omitzero" label:"reference picture 1" media:"image"`
	Picture2      artifact.ID `json:"reference_2,omitzero" label:"reference picture 2" media:"image"`
	Picture3      artifact.ID `json:"reference_3,omitzero" label:"reference picture 3" media:"image"`
	Picture4      artifact.ID `json:"reference_4,omitzero" label:"reference picture 4" media:"image"`
	Picture5      artifact.ID `json:"reference_5,omitzero" label:"reference picture 5" media:"image"`
	Picture6      artifact.ID `json:"reference_6,omitzero" label:"reference picture 6" media:"image"`
	Picture7      artifact.ID `json:"reference_7,omitzero" label:"reference picture 7" media:"image"`
	Picture8      artifact.ID `json:"reference_8,omitzero" label:"reference picture 8" media:"image"`
	Picture9      artifact.ID `json:"reference_9,omitzero" label:"reference picture 9" media:"image"`
	DrivingAudio  artifact.ID `json:"driving_audio,omitzero" label:"driving audio" media:"audio"`
	Sound1        artifact.ID `json:"reference_audio_1,omitzero" label:"reference sound 1" media:"audio"`
	Sound2        artifact.ID `json:"reference_audio_2,omitzero" label:"reference sound 2" media:"audio"`
	Sound3        artifact.ID `json:"reference_audio_3,omitzero" label:"reference sound 3" media:"audio"`
	Continuation  artifact.ID `json:"continuation_latent_id,omitzero" label:"continuation latent"`
	Overlap       int         `json:"overlap_frames,omitempty"`
	DriftStats    [][]float64 `json:"drift_stats,omitempty" controls:"fields" label:"drift numbers"`
	SaveTail      bool        `json:"save_tail,omitempty"`
	PlatosKey     bool        `json:"platos_key,omitempty" label:"Plato's Key encoder"`
}

// references are a shot's pictures and sounds, each list its leading filled slots; ordered is false where a slot is
// filled after an empty one.
func (shot Ref2VAShot) references() (pictures, sounds []artifact.ID, ordered bool) {
	ordered = true
	leading := func(slots ...artifact.ID) []artifact.ID {
		filled := 0
		for filled < len(slots) && slots[filled].Valid() {
			filled++
		}
		for _, slot := range slots[filled:] {
			ordered = ordered && !slot.Valid()
		}
		return slots[:filled]
	}
	pictures = leading(shot.Picture1, shot.Picture2, shot.Picture3, shot.Picture4, shot.Picture5, shot.Picture6, shot.Picture7, shot.Picture8, shot.Picture9)
	audio := [latentimage.H3Ref2VASounds]artifact.ID{shot.Sound1, shot.Sound2, shot.Sound3}
	return pictures, leading(audio[:]...), ordered
}

// canvases are the shot's two canvases, each side the profile's where the request names none.
func (shot Ref2VAShot) canvases(p Ref2VAProfile) [2]image.Point {
	return [2]image.Point{
		{X: cmp.Or(shot.Width, p.Width), Y: cmp.Or(shot.Height, p.Height)},
		{X: cmp.Or(shot.RefineWidth, p.RefineWidth), Y: cmp.Or(shot.RefineHeight, p.RefineHeight)},
	}
}

// Validate checks a shot before any weight is opened: its words, its canvases and frames on the profile's grid, a
// seed whose refinement's is one too, the recipe's own steps and strength where stated, an MP4, references in slot
// order, no reference sound for a silent shot, and a continuation with hop 1's drift numbers, the model's 22 frames of
// overlap and more frames than those, as v14 refuses a continued hop without its drift file.
func (shot Ref2VAShot) Validate() error {
	p := Ref2VA()
	if strings.TrimSpace(shot.Prompt) == "" || shot.Seed < 0 || shot.Seed > math.MaxInt64-p.RefineSeed {
		return errors.New("Ref2VA: expected a prompt and a nonnegative seed")
	}
	if err := p.checkClip(shot.canvases(p), cmp.Or(shot.Frames, p.Frames)); err != nil {
		return err
	}
	if cmp.Or(shot.Steps, len(p.Sigmas)-1) != len(p.Sigmas)-1 || cmp.Or(shot.RefineSteps, p.RefineSteps) != p.RefineSteps || cmp.Or(shot.RefineDenoise, p.RefineDenoise) != p.RefineDenoise {
		return fmt.Errorf("Ref2VA: the recipe draws %d steps and refines by %d at %g", len(p.Sigmas)-1, p.RefineSteps, p.RefineDenoise)
	}
	if shot.Format != "" && shot.Format != mp4Clip {
		return errors.New("Ref2VA: output_format must be mp4")
	}
	pictures, sounds, ordered := shot.references()
	if shot.DrivingAudio.Valid() && (len(pictures) != 1 || len(sounds) != 0 || shot.Silent || shot.Continuation.Valid() || shot.SaveTail || shot.Frames != 0) {
		return errors.New("Ref2VA: driving audio needs one portrait and determines the duration. Omit reference sounds, silent mode, frames and continuation controls")
	}
	if !ordered {
		return errors.New("Ref2VA: reference slots are filled in order")
	}
	if shot.Silent && len(sounds) != 0 {
		return errors.New("Ref2VA: a silent shot takes no reference sound")
	}
	overlap := 0
	if shot.Continuation.Valid() {
		overlap = ref2vaContext
	}
	if shot.Overlap != overlap || shot.Continuation.Valid() != (shot.DriftStats != nil) || overlap >= cmp.Or(shot.Frames, p.Frames) {
		return fmt.Errorf("Ref2VA: a continued shot takes drift_stats, overlap_frames %d and more frames than those; another takes neither", ref2vaContext)
	}
	if shot.DriftStats == nil {
		return nil
	}
	_, err := Ref2VADrift(shot.DriftStats)
	return err
}

// Ref2VARuntime serves shots from one fileset. It keeps nothing on the card: each part of a shot opens what it reads
// and closes it, passing its latents to the next through a directory of the request's own.
type Ref2VARuntime struct {
	root  string
	store artifact.Reader
	dir   string
}

// LoadRef2VAShot binds a shot to the fileset under root: the recipe's profile is the one this code draws, and the
// transformer's bytes are the bound ones.
func LoadRef2VAShot(store artifact.Repository, root string, program recipe.Program) (*Ref2VARuntime, error) {
	p := Ref2VA()
	profile, err := p.Content()
	if err != nil {
		return nil, err
	}
	if bound, _ := program.Definition().PrimaryDependency(recipe.DependencyProfile); bound != profile.Descriptor.ID {
		return nil, errors.New("Ref2VA: the recipe's profile differs from the shot this code draws")
	}
	files, _ := Ref2VAFiles(root)
	transformer, err := heldfile.Session.Identity(files.Transformer)
	if err != nil {
		return nil, err
	}
	if transformer.DigestHex() != p.Transformer {
		return nil, errors.New("Ref2VA: expected the PRISM DMAD/PDMD int8 transformer")
	}
	return &Ref2VARuntime{root: root, store: store}, nil
}

// Close removes the request's directory, on a shot that ended in a fault or was cancelled as on one that was drawn.
func (r *Ref2VARuntime) Close() error {
	if r.dir == "" {
		return nil
	}
	dir := r.dir
	r.dir = ""
	return os.RemoveAll(dir)
}

// Ref2VAClips are the latents a shot draws: its first pass, that pass resized to the second canvas, and the refined
// clip; and, where the shot saves its tail, the end of both passes and, for a first hop, the drift reference it computed.
type Ref2VAClips struct {
	driving                        *media.DecodedAudio
	First, Upscaled, Refined, Tail string
	Reference                      *[2][fl2vaChannels]float32
}

// saveTail writes the end of both passes' clips into dir, drawn with overlap where they continued a previous hop, and
// computes the drift reference of a first hop from its first pass.
func (c Ref2VAClips) saveTail(dir string, continued bool) (Ref2VAClips, error) {
	video, audio, grid, _, err := readRef2VALatents(c.First)
	if err != nil {
		return c, err
	}
	finished, _, refined, _, err := readRef2VALatents(c.Refined)
	if err != nil {
		return c, err
	}
	overlap := 0
	if continued {
		overlap = ref2vaContext
	} else {
		reference := ref2vaDriftReference(video, grid[0], grid[1]*grid[2])
		c.Reference = &reference
	}
	c.Tail = filepath.Join(dir, "tail.h3latent")
	return c, writeRef2VATail(c.Tail, video, audio, grid, overlap, finished, [2]int(refined[1:3]))
}

// Saved are the two clips a shot's decode takes (DecodeRef2VA): the refined one, whose video it decodes, and the first
// pass's, whose audio BookStudio's graph keeps (LTXVSeparateAVLatent).
func (c Ref2VAClips) Saved() (clip, sound string) { return c.Refined, c.First }

// prepare reads the shot's stored references, refusing a sound the audio VAE does not read before anything is opened
// on the card, makes the request's directory and writes there the stored tail a continued hop reads.
func (r *Ref2VARuntime) prepare(ctx context.Context, shot Ref2VAShot) (Ref2VADraw, error) {
	p := Ref2VA()
	draw := Ref2VADraw{Seed: shot.Seed, Canvases: shot.canvases(p), Frames: cmp.Or(shot.Frames, p.Frames), SaveTail: shot.SaveTail}
	draw.Prompt, draw.PlatosKey = shot.Prompt, shot.PlatosKey
	pictures, sounds, _ := shot.references()
	for _, id := range pictures {
		picture, _, err := readStoredPicture(ctx, r.store, id)
		if err != nil {
			return draw, err
		}
		draw.Pictures = append(draw.Pictures, picture)
	}
	for _, id := range sounds {
		raw, err := readStoredBytes(ctx, r.store, id, "reference sound")
		if err != nil {
			return draw, err
		}
		sound, err := DecodeRef2VASound(ctx, raw)
		if err != nil {
			return draw, fmt.Errorf("reference sound %s: %w", id, err)
		}
		draw.Sounds = append(draw.Sounds, sound)
	}
	draw.Labels = len(sounds)
	if shot.DrivingAudio.Valid() {
		raw, err := readStoredBytes(ctx, r.store, shot.DrivingAudio, "driving audio")
		if err != nil {
			return draw, err
		}
		source, _, err := media.DecodeAudio(ctx, raw, 4*uint64(len(raw)))
		if err != nil {
			return draw, err
		}
		_, draw.Frames, err = performanceGrid(source)
		if err != nil {
			return draw, err
		}
		draw.DrivingAudio = &source
	}
	var err error
	if r.dir, err = os.MkdirTemp("", "overgo-ref2va-*"); err != nil || !shot.Continuation.Valid() {
		return draw, err
	}
	raw, err := readStoredBytes(ctx, r.store, shot.Continuation, "continuation latent")
	if err != nil {
		return draw, err
	}
	if draw.Drift, err = Ref2VADrift(shot.DriftStats); err != nil {
		return draw, err
	}
	draw.Continuation = filepath.Join(r.dir, "continuation.h3latent")
	return draw, os.WriteFile(draw.Continuation, raw, 0644)
}

func (r *Ref2VARuntime) integrate(ctx context.Context, draw Ref2VADraw) (Ref2VAClips, error) {
	return SampleRef2VAShot(ctx, r.root, r.dir, draw)
}

// decode decodes the shot's clip and holds beside it the tail it saved, read before Close removes the request's
// directory, with a first hop's drift numbers.
func (r *Ref2VARuntime) decode(ctx context.Context, drawn Ref2VAClips) (EncodedVideo, error) {
	video, err := drawn.decode(ctx, r.root)
	if err != nil {
		return video, err
	}
	video.Preset = Ref2VA().ran(video)
	if drawn.Tail == "" {
		return video, nil
	}
	if drawn.Reference != nil {
		video.drift = [][]float32{drawn.Reference[0][:], drawn.Reference[1][:]}
	}
	video.tail, err = os.ReadFile(drawn.Tail)
	return video, err
}

// RegisterRef2VAShot registers a shot's reading of its references, its two passes and its decode on the latent video
// pipeline, for a runtime LoadRef2VAShot bound to a fileset.
func RegisterRef2VAShot(runtime *workflowruntime.Runtime, modelID artifact.ID, r *Ref2VARuntime) error {
	if r == nil || r.root == "" {
		return errors.New("Ref2VA: incomplete shot runtime binding")
	}
	return workflowruntime.RegisterContextPipeline(runtime, modelID,
		modelrecipe.ModuleLatentVideoPrepare, r.prepare,
		modelrecipe.ModuleLatentVideoIntegrate, r.integrate,
		modelrecipe.ModuleLatentVideoDecode, r.decode, VideoContent)
}
