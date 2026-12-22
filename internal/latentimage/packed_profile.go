package latentimage

import (
	"errors"
	"path/filepath"

	"overgo/internal/checked"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/pathidentity"
)

// PackedFiles names a packed flow pipeline. A separate tokenizer supplies
// vocabulary and merges only when the encoder is a safetensors checkpoint.
type PackedFiles struct {
	CLIP        string `json:"clip,omitempty"`
	CLIPMerges  string `json:"clip_merges,omitempty"`
	Tokenizer   string `json:"tokenizer,omitempty"`
	TextEncoder string `json:"text_encoder"`
	Transformer string `json:"transformer"`
	VAE         string `json:"vae"`
}

// packedPolicy binds the execution choices absent from a standalone GGUF and spatial decoder fileset.
// MinTokens pads the entire templated sequence, including the suffix, before the masked causal pass.
type packedPolicy struct {
	ParseSpecial        bool             `json:"parse_special"`
	PadID               int              `json:"pad_id"`
	PadSide             string           `json:"pad_side"`
	MinTokens           int              `json:"min_tokens"`
	MaskPaddedKeys      bool             `json:"mask_padded_keys"`
	ResidualAfterBlocks []int            `json:"residual_after_blocks"`
	TextHidden          int              `json:"text_hidden"`
	TextStorage         string           `json:"text_storage"`
	TextNorm            string           `json:"text_norm"`
	MatrixStorage       string           `json:"matrix_storage"`
	ProjectionStorage   string           `json:"projection_storage"`
	NormStorage         string           `json:"norm_storage"`
	NormEpsilon         float64          `json:"norm_epsilon"`
	DoubleBlocks        int              `json:"double_blocks"`
	SingleBlocks        int              `json:"single_blocks"`
	Heads               int              `json:"heads"`
	HeadWidth           int              `json:"head_width"`
	MLPHidden           int              `json:"mlp_hidden"`
	Axes                []int            `json:"axes"`
	Theta               float64          `json:"theta"`
	TimeWidth           int              `json:"time_width"`
	Sampler             string           `json:"sampler"`
	CFGScale            float32          `json:"cfg_scale"`
	MuAt10              [2]float64       `json:"mu_at_10"`
	MuAt200             [2]float64       `json:"mu_at_200"`
	MuThreshold         int              `json:"mu_threshold"`
	Decoder             spatialVAEConfig `json:"decoder"`
}

type turboPolicy struct {
	Shift     float32 `json:"shift"`
	CFG       float32 `json:"cfg_scale"`
	Sampler   string  `json:"sampler"`
	TextBlock int     `json:"text_block"`
	RopeBase  float32 `json:"rope_base"`
}

type fluxDevPolicy struct {
	Guidance float32 `json:"guidance"`
	Kontext  bool    `json:"kontext"`
	Shift    float32 `json:"shift"`
}

// ResolvePackedFiles recognizes a standalone transformer and names its encoder and decoder.
// An empty fileset means the directory holds no registered standalone transformer.
// The image capability inventories all three files before binding the returned profile.
func ResolvePackedFiles(directory string) (PackedFiles, Profile, error) {
	catalog, err := profileCatalog()
	if err != nil {
		return PackedFiles{}, Profile{}, err
	}
	for _, entry := range catalog {
		if entry.Packed == nil && entry.Turbo == nil && entry.FluxDev == nil {
			continue
		}
		for _, files := range []PackedFiles{entry.Files, entry.BookStudio} {
			if files.Transformer == "" {
				continue
			}
			files.Transformer = filepath.Join(directory, files.Transformer)
			_, held, err := pathidentity.Present(readnotes.Path(files.Transformer))
			if err != nil {
				return PackedFiles{}, Profile{}, err
			}
			if !held {
				continue
			}
			classes := entry.classes()
			if files.Tokenizer != "" {
				files.Tokenizer = filepath.Join(directory, files.Tokenizer)
				if entry.FluxDev != nil {
					files.CLIP = filepath.Join(directory, files.CLIP)
					files.CLIPMerges = filepath.Join(directory, files.CLIPMerges)
				} else {
					classes.Scheduler = "Simple"
				}
			}
			files.TextEncoder = filepath.Join(directory, files.TextEncoder)
			files.VAE = filepath.Join(directory, files.VAE)
			profile, err := profileCodec().New(Profile{
				Version: profileVersion, Classes: classes, Prompt: entry.Prompt, Packed: entry.Packed, Turbo: entry.Turbo, FluxDev: entry.FluxDev,
				Sampling: samplingPolicy{DefaultSteps: entry.DefaultSteps, TrainTimesteps: entry.TrainTimesteps, TimestepFrequencyBase: entry.TimestepFrequencyBase},
			})
			return files, profile, err
		}
	}
	return PackedFiles{}, Profile{}, nil
}

func (p Profile) validatePacked() error {
	policy := p.Packed
	if p.Rotary != nil || !policy.ParseSpecial || policy.PadID < 0 || policy.PadSide != "right" || !policy.MaskPaddedKeys ||
		!checked.NonzeroAll(p.Prompt.Prefix, p.Prompt.Suffix, policy.TextStorage, policy.TextNorm, policy.MatrixStorage, policy.ProjectionStorage, policy.NormStorage) ||
		policy.MinTokens != kleinContextRows || !checked.PositiveInts(policy.TextHidden, len(policy.ResidualAfterBlocks), policy.DoubleBlocks, policy.SingleBlocks, policy.Heads, policy.HeadWidth, policy.MLPHidden, policy.TimeWidth) ||
		!checked.PositiveFinite64(policy.NormEpsilon) || !checked.PositiveFinite64(policy.Theta) {
		return errors.New("latent image: invalid packed flow profile")
	}
	previous := 0
	for _, block := range policy.ResidualAfterBlocks {
		if block <= previous {
			return errors.New("latent image: invalid encoder block order")
		}
		previous = block
	}
	width := 0
	for _, axis := range policy.Axes {
		if axis <= 0 || axis%2 != 0 {
			return errors.New("latent image: invalid rotary axis")
		}
		width += axis
	}
	if len(policy.Axes) != 4 || width != policy.HeadWidth {
		return errors.New("latent image: rotary axes differ from head width")
	}
	if policy.Sampler != "euler" || policy.CFGScale != 1 || !checked.PositiveInts(p.Sampling.DefaultSteps, p.Sampling.TrainTimesteps, policy.MuThreshold) || !checked.PositiveFinite64(p.Sampling.TimestepFrequencyBase) ||
		!checked.PositiveFinite64(policy.MuAt10[0]) || !checked.PositiveFinite64(policy.MuAt10[1]) || !checked.PositiveFinite64(policy.MuAt200[0]) || !checked.PositiveFinite64(policy.MuAt200[1]) {
		return errors.New("latent image: invalid packed flow scheduler")
	}
	if policy.Decoder.ClassName != p.Classes.VAE {
		return errors.New("latent image: mismatched spatial decoder")
	}
	return policy.Decoder.validateDecoder()
}
