package audioparity

import (
	_ "embed"
	"encoding/json"
	"errors"

	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
	"overgo/internal/strictjson"
)

const (
	audioRecipeMediaType = "application/vnd.overgo.audio-architecture-recipe+json"
	audioRecipeSchema    = "overgo/audio-architecture-recipe/v1"
)

var (
	//go:embed recipes/granite5asr.json
	graniteRecipeJSON   []byte
	audioRecipeContract = artifact.DocumentContract{
		Kind: artifact.KindProfile, MediaType: audioRecipeMediaType, Schema: audioRecipeSchema,
	}
)

type recipeComponent struct {
	Name string                 `json:"name"`
	Role artifact.ComponentRole `json:"role"`
	Path string                 `json:"path"`
}

type graniteConfig struct {
	VocabSize             uint64   `json:"vocab_size"`
	PadTokenID            uint64   `json:"pad_token_id"`
	HiddenSize            uint64   `json:"hidden_size"`
	IntermediateSize      uint64   `json:"intermediate_size"`
	NumHiddenLayers       uint64   `json:"num_hidden_layers"`
	NumAttentionHeads     uint64   `json:"num_attention_heads"`
	NumKeyValueHeads      uint64   `json:"num_key_value_heads"`
	HeadDim               uint64   `json:"head_dim"`
	ContextSize           uint64   `json:"context_size"`
	ConvKernelSize        uint64   `json:"conv_kernel_size"`
	ConvExpansionFactor   uint64   `json:"conv_expansion_factor"`
	MaxPositionEmbeddings uint64   `json:"max_position_embeddings"`
	NumMelBins            uint64   `json:"num_mel_bins"`
	SubsampleLayers       []uint64 `json:"subsample_layers"`
}

type granitePreprocessor struct {
	SampleRate     uint64  `json:"sample_rate"`
	NFFT           uint64  `json:"n_fft"`
	WinLength      uint64  `json:"win_length"`
	HopLength      uint64  `json:"hop_length"`
	NMels          uint64  `json:"n_mels"`
	StackFactor    uint64  `json:"stack_factor"`
	Deltas         bool    `json:"deltas"`
	DeltaWinLength uint64  `json:"delta_win_length"`
	LogmelFloorDB  float64 `json:"logmel_floor_db"`
}

type audioArchitectureRecipe struct {
	ID                      artifact.ID                `json:"-"`
	Version                 uint16                     `json:"version"`
	Family                  string                     `json:"family"`
	Capability              string                     `json:"capability"`
	Format                  modelartifact.TensorFormat `json:"format"`
	ModelType               string                     `json:"model_type"`
	Architecture            string                     `json:"architecture"`
	TokenizerClass          string                     `json:"tokenizer_class"`
	ProcessorClass          string                     `json:"processor_class"`
	FeatureExtractorClass   string                     `json:"feature_extractor_class"`
	ReferenceImplementation string                     `json:"reference_implementation"`
	Components              []recipeComponent          `json:"components"`
	Config                  graniteConfig              `json:"config"`
	Preprocessor            granitePreprocessor        `json:"preprocessor"`
}

func graniteRecipe() (audioArchitectureRecipe, artifact.Content, error) {
	var recipe audioArchitectureRecipe
	if err := strictjson.DecodeBytes(graniteRecipeJSON, &recipe); err != nil {
		return audioArchitectureRecipe{}, artifact.Content{}, err
	}
	if err := validateAudioRecipe(recipe); err != nil {
		return audioArchitectureRecipe{}, artifact.Content{}, err
	}
	encoded, err := json.Marshal(recipe)
	if err != nil {
		return audioArchitectureRecipe{}, artifact.Content{}, err
	}
	content, err := audioRecipeContract.ContentBytes(encoded)
	if err != nil {
		return audioArchitectureRecipe{}, artifact.Content{}, err
	}
	recipe.ID = content.Descriptor.ID
	return recipe, content, nil
}

func validateAudioRecipe(recipe audioArchitectureRecipe) error {
	if recipe.Version != artifact.InitialDocumentVersion || recipe.Family == "" || recipe.Capability != "offline-asr" ||
		recipe.Format != modelartifact.TensorFormatSafetensors || recipe.ModelType == "" || recipe.Architecture == "" ||
		recipe.TokenizerClass == "" || recipe.ProcessorClass == "" || recipe.FeatureExtractorClass == "" ||
		recipe.ReferenceImplementation == "" ||
		len(recipe.Components) == 0 || recipe.Config.NumHiddenLayers == 0 || recipe.Config.HiddenSize == 0 ||
		recipe.Preprocessor.SampleRate == 0 || !recipe.Preprocessor.Deltas {
		return errors.New("audio parity: invalid audio architecture recipe")
	}
	seenNames, seenPaths := map[string]bool{}, map[string]bool{}
	for _, component := range recipe.Components {
		if component.Name == "" || component.Role == artifact.ComponentInvalid || component.Path == "" ||
			seenNames[component.Name] || seenPaths[component.Path] {
			return errors.New("audio parity: invalid recipe component")
		}
		seenNames[component.Name], seenPaths[component.Path] = true, true
	}
	return nil
}
