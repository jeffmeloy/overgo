package latentimage

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/media"
	"overgo/internal/sampling"
	"overgo/internal/strictjson"
)

const (
	profileVersion   uint16 = 1
	profileMediaType        = "application/vnd.overgo.image-profile+json"
	profileSchema           = "overgo/image-profile/v1"
)

//go:embed profiles.json
var profileCatalogJSON []byte

var profileContract = artifact.DocumentContract{
	Kind: artifact.KindProfile, MediaType: profileMediaType, Schema: profileSchema,
}

var profileCodec = sync.OnceValue(func() artifact.DocumentCodec[Profile] {
	return artifact.DocumentCodec[Profile]{
		Name: "image profile", Contract: profileContract,
		Decode: func(data []byte, value *Profile) error { return strictjson.DecodeBytes(data, value) },
		Encode: func(value Profile) ([]byte, error) {
			return json.Marshal(value)
		},
		Canonicalize: func(value *Profile) error { return value.validate() },
		Clone:        artifact.DeepCopy[Profile](),
		Identity:     func(value Profile) artifact.ID { return value.ID },
		SetIdentity:  func(value *Profile, id artifact.ID) { value.ID = id },
	}
})

type classPolicy struct {
	Pipeline          string `json:"pipeline"`
	Transformer       string `json:"transformer"`
	VAE               string `json:"vae"`
	TextEncoderModule string `json:"text_encoder_module"`
	TextEncoder       string `json:"text_encoder"`
	Tokenizer         string `json:"tokenizer"`
	Scheduler         string `json:"scheduler"`
}

type samplingPolicy struct {
	DefaultSteps          int     `json:"default_steps"`
	TrainTimesteps        int     `json:"train_timesteps"`
	TimestepFrequencyBase float64 `json:"timestep_frequency_base"`
	BaseImageSequence     int     `json:"base_image_sequence"`
	MaxImageSequence      int     `json:"max_image_sequence"`
	BaseShift             float64 `json:"base_shift"`
	MaxShift              float64 `json:"max_shift"`
}

// Profile: recipe-bound image execution facts.
type Profile struct {
	ID       artifact.ID    `json:"-"`
	Version  uint16         `json:"version"`
	Classes  classPolicy    `json:"classes"`
	Prompt   textTemplate   `json:"prompt"`
	Sampling samplingPolicy `json:"sampling"`
	Rotary   *rotaryPolicy  `json:"rotary,omitempty"`
	Packed   *packedPolicy  `json:"packed,omitempty"`
	Turbo    *turboPolicy   `json:"turbo,omitempty"`
	FluxDev  *fluxDevPolicy `json:"flux_dev,omitempty"`
	Sage     bool           `json:"sage_attention,omitempty"`
}

// rotaryPolicy binds joint rotary execution and its fixed training-grid sampler.
type rotaryPolicy struct {
	Guidance      float32 `json:"guidance"`
	NegativeSkip  []int   `json:"negative_skip"`
	Shift         float64 `json:"shift"`
	TrainingShift float64 `json:"training_shift"`
	SpatialScale  int     `json:"spatial_scale"`
	DefaultSize   int     `json:"default_size,omitempty"`
}

type catalogProfile struct {
	// Model is the published model the entry serves, as the record of its presets' readings names it; no part of a
	// recipe's profile.
	Model                 string         `json:"model"`
	Pipeline              string         `json:"pipeline"`
	Transformer           string         `json:"transformer"`
	VAE                   string         `json:"vae"`
	TextEncoderModule     string         `json:"text_encoder_module"`
	TextEncoder           string         `json:"text_encoder"`
	Tokenizer             string         `json:"tokenizer"`
	Scheduler             string         `json:"scheduler"`
	DefaultSteps          int            `json:"default_steps"`
	TrainTimesteps        int            `json:"train_timesteps,omitempty"`
	TimestepFrequencyBase float64        `json:"timestep_frequency_base"`
	Prompt                textTemplate   `json:"prompt"`
	Rotary                *rotaryPolicy  `json:"rotary,omitempty"`
	Packed                *packedPolicy  `json:"packed,omitempty"`
	Turbo                 *turboPolicy   `json:"turbo,omitempty"`
	FluxDev               *fluxDevPolicy `json:"flux_dev,omitempty"`
	Files                 PackedFiles    `json:"files,omitzero"`
	BookStudio            PackedFiles    `json:"bookstudio,omitzero"`
	// DefaultSize is a flow model's side, as its publisher draws it when asked for nothing else; a rotary model's is
	// its policy's. It is no part of a recipe's profile, so stating it moves no recipe.
	DefaultSize int `json:"default_size,omitempty"`
	// Presets are the model's other recipes beside the authors', each named, which a request may name: no part of a
	// recipe's profile either.
	Presets map[string]imagePreset `json:"presets,omitempty"`
	// Sections are the presets that are the sections of the model's own workflow, in its order (the MOSS Ultra
	// workflow's six), which a page offers first, as the choice its form leads with (moss-page/sections). No part of a
	// recipe's profile.
	Sections []string `json:"sections,omitempty"`
	// NegativeGuidance is the normalized attention guidance a distilled model honours a negative prompt by (NAG, arXiv
	// 2505.21179), on only where a request gives a negative prompt and states no guidance of its own, so the negative
	// prompt works on it as on a guided model, with no preset to pick (common-controls/negative). No part of a recipe's
	// profile: a request without a negative prompt draws as the authors' recipe does.
	NegativeGuidance *sampling.NormalizedAttention `json:"negative_guidance,omitempty"`
	// QwenImageGrid says the model's decoder is one that leaves the Qwen-Image VAE's 2-pixel grid, which the picture's
	// finish takes away before the picture drawn and the one sharpened are written (media.RemoveQwenImageGrid,
	// finishedPNGs, krea-degrid); absent, it leaves none. No part of a recipe's profile, so stating it moves no recipe.
	QwenImageGrid bool `json:"qwen_image_grid,omitzero"`
}

type schedulerProfile struct {
	ClassName       string   `json:"_class_name"`
	BaseImageSeqLen int      `json:"base_image_seq_len"`
	BaseShift       float64  `json:"base_shift"`
	MaxImageSeqLen  int      `json:"max_image_seq_len"`
	MaxShift        float64  `json:"max_shift"`
	TrainTimesteps  int      `json:"num_train_timesteps"`
	TimeShiftType   string   `json:"time_shift_type"`
	DynamicShifting bool     `json:"use_dynamic_shifting"`
	Shift           float64  `json:"shift"`
	TrainingShift   float64  `json:"training_shift"`
	Invert          bool     `json:"invert_sigmas"`
	Stochastic      bool     `json:"stochastic_sampling"`
	Beta            bool     `json:"use_beta_sigmas"`
	Exponential     bool     `json:"use_exponential_sigmas"`
	Karras          bool     `json:"use_karras_sigmas"`
	Terminal        *float64 `json:"shift_terminal"`
}

func (c catalogProfile) classes() classPolicy {
	return classPolicy{
		Pipeline: c.Pipeline, Transformer: c.Transformer, VAE: c.VAE,
		TextEncoderModule: c.TextEncoderModule, TextEncoder: c.TextEncoder,
		Tokenizer: c.Tokenizer, Scheduler: c.Scheduler,
	}
}

func ResolveProfile(modelDir string) (Profile, error) {
	var index modelIndex
	if err := readJSON(filepath.Join(modelDir, "model_index.json"), &index); err != nil {
		return Profile{}, err
	}
	catalog, err := lookupCatalogProfile(index.ClassName)
	if err != nil {
		return Profile{}, err
	}
	var scheduler schedulerProfile
	if err := readJSON(filepath.Join(modelDir, "scheduler", "scheduler_config.json"), &scheduler); err != nil {
		return Profile{}, err
	}
	var tokenizer struct {
		ClassName string `json:"tokenizer_class"`
		PadToken  string `json:"pad_token"`
	}
	if err := readJSON(filepath.Join(modelDir, "tokenizer", "tokenizer_config.json"), &tokenizer); err != nil {
		return Profile{}, err
	}
	classes := catalog.classes()
	if index.Transformer[1] != classes.Transformer || index.VAE[1] != classes.VAE ||
		index.TextEncoder[1] != classes.TextEncoderModule || index.Tokenizer[1] != classes.Tokenizer ||
		index.Scheduler[1] != classes.Scheduler || tokenizer.ClassName != classes.Tokenizer ||
		scheduler.ClassName != classes.Scheduler || scheduler.DynamicShifting != (catalog.Rotary == nil) || scheduler.TimeShiftType != "exponential" {
		return Profile{}, errors.New("latent image: artifact classes differ from image profile")
	}
	prompt := catalog.Prompt
	prompt.PadToken = tokenizer.PadToken
	var rotary *rotaryPolicy
	if catalog.Rotary != nil {
		if scheduler.Invert || scheduler.Stochastic || scheduler.Beta || scheduler.Exponential || scheduler.Karras || scheduler.Terminal != nil {
			return Profile{}, errors.New("latent image: unsupported training-grid scheduler policy")
		}
		text, err := os.ReadFile(readnotes.Path(filepath.Join(modelDir, "tokenizer", "chat_template.jinja")))
		if err != nil {
			return Profile{}, err
		}
		prompt.ChatTemplate = string(text)
		// The catalog is decoded once and shared by every resolution (profileCatalog): the model's own shifts go into
		// a policy of its own, where writing them into the catalog's had raced and handed one model's shifts to another.
		own := *catalog.Rotary
		own.Shift, own.TrainingShift = scheduler.Shift, scheduler.TrainingShift
		rotary = &own
	}
	return profileCodec().New(Profile{
		Version: profileVersion, Classes: classes, Prompt: prompt, Rotary: rotary,
		Sampling: samplingPolicy{
			DefaultSteps: catalog.DefaultSteps, TrainTimesteps: scheduler.TrainTimesteps,
			TimestepFrequencyBase: catalog.TimestepFrequencyBase,
			BaseImageSequence:     scheduler.BaseImageSeqLen, MaxImageSequence: scheduler.MaxImageSeqLen,
			BaseShift: scheduler.BaseShift, MaxShift: scheduler.MaxShift,
		},
	})
}

// PersonSize is the side of the square picture a person gets from the model in directory by asking for nothing else,
// as its publisher draws it: a rotary model's default size, or a flow model's catalog one (Krea-2-Turbo's official
// example draws 2048 x 2048); zero where neither states one.
func PersonSize(directory string) (int, error) {
	var index modelIndex
	if err := readJSON(filepath.Join(directory, "model_index.json"), &index); err != nil {
		return 0, err
	}
	catalog, err := lookupCatalogProfile(index.ClassName)
	if err != nil || catalog.Rotary == nil {
		return catalog.DefaultSize, err
	}
	return catalog.Rotary.DefaultSize, nil
}

// imagePreset is a named recipe's steps, guidance scale and guidance over the steps, each filling a request that leaves
// it unset.
type imagePreset struct {
	// Name is the plain name a page offers the preset by ("Depth control (Turbo)"), the request naming it by its key;
	// none where a page shows the key. It fills no request field.
	Name string `json:"name,omitempty"`
	// Shows are, for a section of the model's workflow, the request's fields it runs that another section does not (an
	// image to image section's picture and denoise, a depth section's control), which a page shows only while it is
	// chosen (moss-page/groups). It fills no request field.
	Shows         []string `json:"shows,omitempty"`
	Steps         int      `json:"steps,omitzero"`
	GuidanceScale *float32 `json:"guidance_scale,omitempty"`
	// Guidance is how the guidance varies over the steps (sampling.Guidance), the key Wan's presets use.
	Guidance sampling.Guidance `json:"guidance,omitzero"`
	// EightBitAttention computes the denoiser's attention in 8 bits (tensor.AttentionAttributes.EightBit), a speed
	// preset's whole recipe.
	EightBitAttention bool `json:"eight_bit_attention,omitzero"`
	// A section of the MOSS Ultra workflow (moss-ultra-compare/section-presets) fixes its schedule, its denoise, its
	// adapters, its canvas, its sharpening and the blocks its negative pass skips, which fill a request that leaves them
	// unset as the fields above do, the canvas only where the request gives no size; and its negative the exclusions or
	// the workflow's backup negative where they are empty or a none (BackupNegative, RegexReplace 707:703:470).
	Schedule       *sampling.Schedule `json:"schedule,omitempty"`
	Denoise        float64            `json:"denoise,omitzero"`
	Adapters       *[]AppliedAdapter  `json:"adapters,omitempty"`
	Canvas         *media.Canvas      `json:"canvas,omitempty"`
	Sharpen        *media.Sharpening  `json:"sharpen,omitempty"`
	SkipBlocks     *[]int             `json:"skip_blocks,omitempty"`
	BackupNegative bool               `json:"backup_negative,omitzero"`
	// ControlEnd is the share of the sampling a depth section's control ends at, as its MOSSImageControl takes
	// end_percent (0.5 at 612:441 and 366:46), which fills a depth control that states no end.
	ControlEnd *float64 `json:"control_end,omitempty"`
}

// catalogOf is the catalog's entry for the model in directory, by its pipeline class.
func catalogOf(directory string) (catalogProfile, error) {
	var index modelIndex
	if err := readJSON(filepath.Join(directory, "model_index.json"), &index); err != nil {
		return catalogProfile{}, err
	}
	return lookupCatalogProfile(index.ClassName)
}

// ModelName is the published model the catalog entry for the model in directory serves (catalogProfile.Model).
func ModelName(directory string) (string, error) {
	catalog, err := catalogOf(directory)
	return catalog.Model, err
}

// PresetNames are the presets the catalog declares for the model in directory, for a page to offer: its workflow's
// sections in the workflow's order, then the others by key.
func PresetNames(directory string) ([]string, error) {
	catalog, err := catalogOf(directory)
	others := slices.DeleteFunc(slices.Sorted(maps.Keys(catalog.Presets)), func(name string) bool { return slices.Contains(catalog.Sections, name) })
	return append(slices.Clone(catalog.Sections), others...), err
}

// PresetPlainNames are the plain names the catalog gives the presets of the model in directory, by key, and whether
// they are its workflow's sections, which a page's form leads with.
func PresetPlainNames(directory string) (names map[string]string, sectioned bool, err error) {
	catalog, err := catalogOf(directory)
	if err != nil {
		return nil, false, err
	}
	names = map[string]string{}
	for key, preset := range catalog.Presets {
		if preset.Name != "" {
			names[key] = preset.Name
		}
	}
	return names, len(catalog.Sections) > 0, nil
}

// SectionShows are, for each section of the workflow of the model in directory, the request's fields it runs that
// another section does not, none for a section that runs only what every section runs; nothing for a model with no
// sections.
func SectionShows(directory string) (map[string][]string, error) {
	catalog, err := catalogOf(directory)
	if err != nil {
		return nil, err
	}
	shows := make(map[string][]string, len(catalog.Sections))
	for _, section := range catalog.Sections {
		shows[section] = append([]string{}, catalog.Presets[section].Shows...)
	}
	return shows, nil
}

// NegativeGuided says the model in directory honours a negative prompt by normalized attention guidance
// (catalogProfile.NegativeGuidance), so a page offers its negative prompt though the model runs unguided.
func NegativeGuided(directory string) (bool, error) {
	catalog, err := catalogOf(directory)
	return catalog.NegativeGuidance != nil, err
}

// Catalog is the catalog entry a request's preset and negative guidance are read from (Request.withPreset), resolved
// once it is first asked for: the model directory's, by the pipeline class its model_index.json names (CatalogIn), or a
// selected profile's, by the class the profile names, the profile read when asked (CatalogRead). A served picture's
// preset had been read from model_index.json up to six times before its stored answer was sought (moss-served-repeat).
type Catalog struct {
	entry func() (catalogProfile, error)
}

// CatalogIn is the catalog entry of the model in directory, read from its model_index.json once it is asked for.
func CatalogIn(directory string) Catalog {
	return Catalog{entry: sync.OnceValues(func() (catalogProfile, error) { return catalogOf(directory) })}
}

// CatalogRead is the catalog entry of the pipeline class of the profile read gives, read once it is asked for: a
// request naming no preset, canvas or negative asks none, so its profile is never read (SQA-461).
func CatalogRead(read func() (Profile, error)) Catalog {
	return Catalog{entry: sync.OnceValues(func() (catalogProfile, error) {
		profile, err := read()
		if err != nil {
			return catalogProfile{}, err
		}
		return lookupCatalogProfile(profile.Classes.Pipeline)
	})}
}

// presetOf is the preset catalog's entry names.
func presetOf(entry Catalog, name string) (imagePreset, error) {
	catalog, err := entry.entry()
	if err != nil {
		return imagePreset{}, err
	}
	preset, declared := catalog.Presets[name]
	if !declared {
		return imagePreset{}, fmt.Errorf("latent image: %s declares no preset %q", catalog.Pipeline, name)
	}
	return preset, nil
}

func lookupCatalogProfile(pipeline string) (catalogProfile, error) {
	catalog, err := profileCatalog()
	if err != nil {
		return catalogProfile{}, err
	}
	for _, profile := range catalog {
		if profile.Pipeline == pipeline {
			return profile, nil
		}
	}
	return catalogProfile{}, fmt.Errorf("latent image: unsupported pipeline class %q", pipeline)
}

// profileCatalog is the embedded catalog, decoded once, so a preset's fields are the same values each time a request
// takes them and a request a preset filled twice is one request.
var profileCatalog = sync.OnceValues(func() ([]catalogProfile, error) {
	var catalog []catalogProfile
	if err := strictjson.DecodeBytes(profileCatalogJSON, &catalog); err != nil {
		return nil, fmt.Errorf("latent image: decode profile catalog: %w", err)
	}
	for _, profile := range catalog {
		for _, section := range profile.Sections {
			if _, declared := profile.Presets[section]; !declared {
				return nil, fmt.Errorf("latent image: %s's section %q is no preset it declares", profile.Pipeline, section)
			}
		}
	}
	return catalog, nil
})

func ReadProfile(ctx context.Context, store artifact.Reader, id artifact.ID) (Profile, error) {
	return profileCodec().Require(ctx, store, id)
}

func (p Profile) Content() (artifact.Content, error) { return profileCodec().Content(p) }

func (p Profile) validateIdentity() error { return profileCodec().ValidateIdentity(p) }

// WithSageAttention binds the optional 8-bit denoiser path to a separate profile.
func (p Profile) WithSageAttention() (Profile, error) {
	if err := p.validateIdentity(); err != nil {
		return Profile{}, err
	}
	p.Sage = true
	return profileCodec().New(p)
}

func (p Profile) validate() error {
	if p.Sage && p.Packed == nil && p.Turbo == nil && p.FluxDev == nil {
		return errors.New("image profile: Sage attention requires a packed flow pipeline")
	}
	if !checked.Equal(p.Version, profileVersion) || !checked.NonzeroAll(
		p.Classes.Pipeline, p.Classes.Transformer, p.Classes.VAE, p.Classes.TextEncoderModule,
		p.Classes.TextEncoder, p.Classes.Tokenizer, p.Classes.Scheduler, p.Prompt.PadToken) {
		return errors.New("latent image: incomplete image profile")
	}
	if f := p.FluxDev; f != nil {
		entry, err := lookupCatalogProfile(p.Classes.Pipeline)
		if err != nil {
			return err
		}
		if entry.FluxDev == nil || *entry.FluxDev != *f || entry.classes() != p.Classes || p.Turbo != nil || p.Packed != nil || p.Rotary != nil ||
			p.Sampling.DefaultSteps != entry.DefaultSteps || p.Sampling.TrainTimesteps != entry.TrainTimesteps ||
			p.Sampling.TimestepFrequencyBase != entry.TimestepFrequencyBase || p.Prompt != entry.Prompt {
			return errors.New("latent image: invalid FLUX.1 profile")
		}
		return nil
	}
	if t := p.Turbo; t != nil {
		if p.Packed != nil || p.Rotary != nil || p.Classes.Pipeline != "ZImagePipeline" || (p.Classes.Scheduler != "DiscreteFlow" && p.Classes.Scheduler != "Simple") ||
			t.Shift != 3 || t.CFG != 1 || t.Sampler != "euler" || t.TextBlock != 35 || t.RopeBase != 1e6 ||
			p.Sampling.TrainTimesteps != 1000 || p.Sampling.DefaultSteps != 8 || p.Prompt.Prefix == "" || p.Prompt.Suffix == "" {
			return errors.New("latent image: invalid turbo profile")
		}
		return nil
	}
	if p.Packed != nil {
		return p.validatePacked()
	}
	if !checked.PositiveInts(p.Prompt.MaxTokens) {
		return errors.New("latent image: incomplete image profile")
	}
	sampling := p.Sampling
	if p.Rotary != nil {
		if p.Rotary.DefaultSize != 0 && (p.Rotary.SpatialScale <= 0 || p.Rotary.DefaultSize < p.Rotary.SpatialScale || p.Rotary.DefaultSize%p.Rotary.SpatialScale != 0) {
			return errors.New("latent image: default image extent differs from the source stride")
		}
		if p.Prompt.ChatTemplate == "" || !checked.PositiveInts(sampling.DefaultSteps, sampling.TrainTimesteps, p.Rotary.SpatialScale) || !checked.PositiveFinite64(sampling.TimestepFrequencyBase) || !checked.PositiveFinite64(p.Rotary.Shift) || !checked.PositiveFinite64(p.Rotary.TrainingShift) || !checked.NonNegativeFinite32(p.Rotary.Guidance) {
			return errors.New("latent image: invalid rotary image profile")
		}
		for _, index := range p.Rotary.NegativeSkip {
			if index < 0 {
				return errors.New("latent image: negative skipped block")
			}
		}
		return nil
	}
	if !checked.NonzeroAll(p.Prompt.Prefix, p.Prompt.Suffix) || !checked.PositiveInts(p.Prompt.PrefixTokens, p.Prompt.SuffixTokens) {
		return errors.New("latent image: incomplete padded prompt profile")
	}
	if !checked.PositiveInts(sampling.DefaultSteps, sampling.TrainTimesteps, sampling.BaseImageSequence) ||
		!checked.GreaterInt(sampling.MaxImageSequence, sampling.BaseImageSequence) ||
		!checked.PositiveFinite64(sampling.TimestepFrequencyBase) || !checked.PositiveFinite64(sampling.BaseShift) ||
		!checked.AtLeastFinite64(sampling.MaxShift, sampling.BaseShift) {
		return errors.New("latent image: invalid sampling profile")
	}
	return nil
}

// dynamicShiftMu is the timestep shift a request that names none is given. A
// checkpoint that is not distilled takes a shift that grows with the picture,
// from the base shift to the largest. A distilled one takes the largest at
// every size: it was distilled at that shift, and its own pipeline fixes it
// there whatever the picture's size.
func (p samplingPolicy) dynamicShiftMu(imageSequence int, distilled bool) float64 {
	if distilled || checked.AtLeastInt(imageSequence, p.MaxImageSequence) {
		return p.MaxShift
	}
	if checked.AtMostInt(imageSequence, p.BaseImageSequence) {
		return p.BaseShift
	}
	position := float64(imageSequence-p.BaseImageSequence) / float64(p.MaxImageSequence-p.BaseImageSequence)
	return p.BaseShift + position*(p.MaxShift-p.BaseShift)
}
