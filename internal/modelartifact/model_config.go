// Model-config components as typed store artifacts: the inference- and
// training-relevant declarations a checkpoint directory carries, committed
// beside the model so generic code reads declarations, never literals.
package modelartifact

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/strictjson"
)

const (
	ModelConfigVersion   uint16 = 1
	ModelConfigMediaType        = "application/vnd.overgo.model-config+json"
	ModelConfigSchema           = "overgo/model-config/v1"
)

// SequenceExtensionConfig is the declared k-mer tokenizer extension: chunk
// width, ID range, the special tokens in declaration order, and whether
// untagged input auto-wraps. The same facts the converter writes into
// tokenizer metadata, preserved as a store declaration.
type SequenceExtensionConfig struct {
	K             uint32   `json:"k"`
	StartID       uint32   `json:"start_id"`
	Vocabulary    uint32   `json:"vocabulary"`
	SpecialTokens []string `json:"special_tokens"`
	AutoTags      bool     `json:"auto_tags"`
}

// GenerationEssentials are the generation-relevant declarations: begin and
// end-of-sequence token IDs, the declared context length, and the
// sampling the model's own configuration or card recommends.
type GenerationEssentials struct {
	BOSTokens     []int64             `json:"bos_tokens,omitempty"`
	EOSTokens     []int64             `json:"eos_tokens,omitempty"`
	ContextLength uint64              `json:"context_length,omitzero"`
	Sampling      *GenerationSampling `json:"sampling,omitempty"`
	// ThinkingOffSampling is the set its maker recommends with thinking off, where it recommends one apart (Qwen3.8's
	// page: temperature 0.7, top-p 0.8, presence penalty 1.5); none where Sampling serves both modes.
	ThinkingOffSampling *GenerationSampling `json:"thinking_off_sampling,omitempty"`
	// ImageAttention preserves an explicit text-model declaration. Empty means
	// absent; causal and vision are distinct from an omitted or unknown value.
	ImageAttention string `json:"image_attention,omitzero"`
}

// GenerationSampling is the sampling a model ships with: the
// generation_config.json of its checkpoint, or the settings its model
// card recommends when the checkpoint declares none. Origin names which;
// a model card declaration carries its URL and mode. Zero fields are
// undeclared and leave the runtime policy's value standing.
type GenerationSampling struct {
	Origin            string  `json:"origin"`
	Mode              string  `json:"mode,omitzero"`
	DoSample          bool    `json:"do_sample"`
	Temperature       float64 `json:"temperature,omitzero"`
	TopP              float64 `json:"top_p,omitzero"`
	TopK              int     `json:"top_k,omitzero"`
	MinP              float64 `json:"min_p,omitzero"`
	PresencePenalty   float64 `json:"presence_penalty,omitzero"`
	RepetitionPenalty float64 `json:"repetition_penalty,omitzero"`
}

// declaredSampling is the shape both generation_config.json and a
// model_card_sampling.json declaration share.
type declaredSampling struct {
	Source            string   `json:"source"`
	Mode              string   `json:"mode"`
	DoSample          *bool    `json:"do_sample"`
	Temperature       *float64 `json:"temperature"`
	TopP              *float64 `json:"top_p"`
	TopK              *int     `json:"top_k"`
	MinP              *float64 `json:"min_p"`
	PresencePenalty   *float64 `json:"presence_penalty"`
	RepetitionPenalty *float64 `json:"repetition_penalty"`
}

// ModelCardSamplingFile is the declaration file an operator writes beside
// a checkpoint (or in a directory of its own for a GGUF-only model) to
// record the sampling a model card recommends, with its source URL.
const ModelCardSamplingFile = "model_card_sampling.json"

// thinkingOffMode is the mode a model card declaration names for the set its maker recommends with thinking off; a
// set of any other mode, or of none, is the set to think with, and serves both modes where it stands alone.
const thinkingOffMode = "thinking-off"

func (declared declaredSampling) sampling(origin string) *GenerationSampling {
	if declared.DoSample == nil && declared.Temperature == nil && declared.TopP == nil && declared.TopK == nil &&
		declared.MinP == nil && declared.PresencePenalty == nil && declared.RepetitionPenalty == nil {
		return nil
	}
	result := &GenerationSampling{Origin: origin, Mode: declared.Mode}
	if declared.Source != "" {
		result.Origin = declared.Source
	}
	if declared.DoSample != nil {
		result.DoSample = *declared.DoSample
	}
	if declared.Temperature != nil {
		result.Temperature = *declared.Temperature
	}
	if declared.TopP != nil {
		result.TopP = *declared.TopP
	}
	if declared.TopK != nil {
		result.TopK = *declared.TopK
	}
	if declared.MinP != nil {
		result.MinP = *declared.MinP
	}
	if declared.PresencePenalty != nil {
		result.PresencePenalty = *declared.PresencePenalty
	}
	if declared.RepetitionPenalty != nil {
		result.RepetitionPenalty = *declared.RepetitionPenalty
	}
	return result
}

// ConfigSource names one source file and its content digest, so the
// extraction is a claim the original directory can refute.
type ConfigSource struct {
	Name   string `json:"name"`
	SHA256 string `json:"sha256"`
}

// ModelConfigDocument binds the extracted configuration components to a
// model identity with provenance digests for every file consumed.
type ModelConfigDocument struct {
	Version    uint16                   `json:"version"`
	Model      artifact.ID              `json:"model"`
	Sequence   *SequenceExtensionConfig `json:"sequence,omitempty"`
	Generation *GenerationEssentials    `json:"generation,omitempty"`
	Sources    []ConfigSource           `json:"sources"`
	ID         artifact.ID              `json:"-"`
}

var modelConfigCodec = sync.OnceValue(func() artifact.DocumentCodec[ModelConfigDocument] {
	return artifact.JSONDocumentCodec(
		"model config", artifact.KindProfile, ModelConfigMediaType, ModelConfigSchema,
		canonicalizeModelConfig,
		func(value ModelConfigDocument) artifact.ID { return value.ID },
		func(value *ModelConfigDocument, id artifact.ID) { value.ID = id },
	)
})

func NewModelConfigDocument(
	model artifact.ID,
	sequence *SequenceExtensionConfig,
	generation *GenerationEssentials,
	sources []ConfigSource,
) (ModelConfigDocument, error) {
	return modelConfigCodec().New(ModelConfigDocument{
		Version: ModelConfigVersion, Model: model,
		Sequence: sequence, Generation: generation, Sources: slices.Clone(sources),
	})
}

func ParseModelConfigDocument(content []byte) (ModelConfigDocument, error) {
	return modelConfigCodec().Parse(content)
}

func (d ModelConfigDocument) Content() (artifact.Content, error) {
	return modelConfigCodec().Content(d)
}

// Batch commits the declaration with lineage to the model it describes.
func (d ModelConfigDocument) Batch(key string) (artifact.Batch, error) {
	return modelConfigCodec().DependentBatch(key, d, d.Model)
}

// ReadModelConfigComponents extracts the typed components from a checkpoint
// directory: the sequence extension declaration, generation essentials from
// the generation and model configs, and a digest for every file consumed.
// Absent files are absent components, never inventions; malformed files are
// errors, never silence.
func ReadModelConfigComponents(directory string) (*SequenceExtensionConfig, *GenerationEssentials, []ConfigSource, error) {
	var sources []ConfigSource
	read := func(name string) ([]byte, bool, error) {
		data, err := os.ReadFile(readnotes.Path(filepath.Join(directory, name)))
		if os.IsNotExist(err) {
			return nil, false, nil
		}
		if err != nil {
			return nil, false, fmt.Errorf("model config: read %s: %w", name, err)
		}
		digest := sha256.Sum256(data)
		sources = append(sources, ConfigSource{Name: name, SHA256: hex.EncodeToString(digest[:])})
		return data, true, nil
	}

	var sequence *SequenceExtensionConfig
	if data, ok, err := read("dna_config.json"); err != nil {
		return nil, nil, nil, err
	} else if ok {
		var declared struct {
			K             uint32   `json:"k"`
			StartID       uint32   `json:"dna_start_id"`
			Vocabulary    uint32   `json:"dna_vocab_size"`
			SpecialTokens []string `json:"dna_special_tokens"`
			AutoTags      bool     `json:"auto_dna_tags"`
		}
		if err := json.Unmarshal(data, &declared); err != nil {
			return nil, nil, nil, fmt.Errorf("model config: parse dna_config.json: %w", err)
		}
		sequence = &SequenceExtensionConfig{
			K: declared.K, StartID: declared.StartID, Vocabulary: declared.Vocabulary,
			SpecialTokens: declared.SpecialTokens, AutoTags: declared.AutoTags,
		}
	}

	generation := &GenerationEssentials{}
	populated := false
	if data, ok, err := read("generation_config.json"); err != nil {
		return nil, nil, nil, err
	} else if ok {
		var declared map[string]json.RawMessage
		if err := json.Unmarshal(data, &declared); err != nil {
			return nil, nil, nil, fmt.Errorf("model config: parse generation_config.json: %w", err)
		}
		bos, err := tokenIDList(declared["bos_token_id"])
		if err != nil {
			return nil, nil, nil, fmt.Errorf("model config: generation_config.json bos_token_id: %w", err)
		}
		eos, err := tokenIDList(declared["eos_token_id"])
		if err != nil {
			return nil, nil, nil, fmt.Errorf("model config: generation_config.json eos_token_id: %w", err)
		}
		generation.BOSTokens, generation.EOSTokens = bos, eos
		populated = populated || len(bos) > 0 || len(eos) > 0
		var sampling declaredSampling
		if err := json.Unmarshal(data, &sampling); err != nil {
			return nil, nil, nil, fmt.Errorf("model config: parse generation_config.json sampling: %w", err)
		}
		if declared := sampling.sampling("generation_config.json"); declared != nil {
			generation.Sampling = declared
			populated = true
		}
	}
	// A model card declaration, when present, is the operator's explicit
	// record of the recommended settings and stands over the checkpoint's
	// generation config.
	if data, ok, err := read(ModelCardSamplingFile); err != nil {
		return nil, nil, nil, err
	} else if ok {
		// One set, or a set for each mode its maker recommends one for, the thinking-off set named by its mode.
		var sets []declaredSampling
		if trimmed := bytes.TrimSpace(data); len(trimmed) > 0 && trimmed[0] == '[' {
			if err := json.Unmarshal(data, &sets); err != nil {
				return nil, nil, nil, fmt.Errorf("model config: parse %s: %w", ModelCardSamplingFile, err)
			}
		} else {
			var one declaredSampling
			if err := json.Unmarshal(data, &one); err != nil {
				return nil, nil, nil, fmt.Errorf("model config: parse %s: %w", ModelCardSamplingFile, err)
			}
			sets = []declaredSampling{one}
		}
		for _, set := range sets {
			declared := set.sampling(ModelCardSamplingFile)
			if declared == nil || set.Source == "" {
				return nil, nil, nil, fmt.Errorf("model config: %s declares no sampling or no source", ModelCardSamplingFile)
			}
			if set.Mode == thinkingOffMode {
				generation.ThinkingOffSampling = declared
			} else {
				generation.Sampling = declared
			}
		}
		if generation.Sampling == nil {
			return nil, nil, nil, fmt.Errorf("model config: %s declares a set with thinking off and none to think with", ModelCardSamplingFile)
		}
		populated = true
	}
	if data, ok, err := read("config.json"); err != nil {
		return nil, nil, nil, err
	} else if ok {
		var declared struct {
			MaxPositionEmbeddings *uint64         `json:"max_position_embeddings"`
			ImageAttention        json.RawMessage `json:"use_bidirectional_attention"`
			TextConfig            json.RawMessage `json:"text_config"`
		}
		if err := json.Unmarshal(data, &declared); err != nil {
			return nil, nil, nil, fmt.Errorf("model config: parse config.json: %w", err)
		}
		if len(declared.TextConfig) != 0 && string(declared.TextConfig) != "null" {
			var text struct {
				MaxPositionEmbeddings *uint64         `json:"max_position_embeddings"`
				ImageAttention        json.RawMessage `json:"use_bidirectional_attention"`
			}
			if err := json.Unmarshal(declared.TextConfig, &text); err != nil {
				return nil, nil, nil, fmt.Errorf("model config: parse text_config: %w", err)
			}
			if len(declared.ImageAttention) != 0 && len(text.ImageAttention) != 0 {
				outer, outerErr := imageAttentionDeclaration(declared.ImageAttention)
				inner, innerErr := imageAttentionDeclaration(text.ImageAttention)
				if err := errors.Join(outerErr, innerErr); err != nil {
					return nil, nil, nil, err
				}
				if outer != inner {
					return nil, nil, nil, errors.New("model config: contradictory image attention declarations")
				}
			}
			if len(text.ImageAttention) != 0 {
				declared.ImageAttention = text.ImageAttention
			}
			if text.MaxPositionEmbeddings != nil {
				declared.MaxPositionEmbeddings = text.MaxPositionEmbeddings
			}
		}
		if len(declared.ImageAttention) != 0 {
			generation.ImageAttention, err = imageAttentionDeclaration(declared.ImageAttention)
			if err != nil {
				return nil, nil, nil, err
			}
			populated = true
		}
		if declared.MaxPositionEmbeddings != nil {
			generation.ContextLength = *declared.MaxPositionEmbeddings
			populated = true
		}
	}
	if !populated {
		generation = nil
	}
	return sequence, generation, sources, nil
}

func imageAttentionDeclaration(raw json.RawMessage) (string, error) {
	var value *string
	if err := json.Unmarshal(raw, &value); err != nil {
		return "", fmt.Errorf("model config: image attention declaration: %w", err)
	}
	if value == nil {
		return "causal", nil
	}
	if *value != "vision" {
		return "", errors.New("model config: unsupported image attention declaration")
	}
	return *value, nil
}

// tokenIDList accepts a scalar, list or null token-ID declaration.
func tokenIDList(raw json.RawMessage) ([]int64, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	if strictjson.Kind(raw) == strictjson.KindNumber {
		var scalar int64
		if err := json.Unmarshal(raw, &scalar); err != nil {
			return nil, fmt.Errorf("token ID: %w", err)
		}
		return []int64{scalar}, nil
	}
	var list []int64
	if err := json.Unmarshal(raw, &list); err != nil {
		return nil, errors.Join(errors.New("token IDs must be an integer, a list of integers, or null"), err)
	}
	return list, nil
}

func canonicalizeModelConfig(value *ModelConfigDocument) error {
	if value == nil || value.Version != ModelConfigVersion {
		return errors.New("model config: invalid version")
	}
	if value.Model.Kind() != artifact.KindModel {
		return errors.New("model config: document requires a model identity")
	}
	if value.Sequence == nil && value.Generation == nil {
		return errors.New("model config: document declares no components")
	}
	if value.Generation != nil {
		switch value.Generation.ImageAttention {
		case "", "causal", "vision":
		default:
			return errors.New("model config: invalid image attention policy")
		}
	}
	if len(value.Sources) == 0 {
		return errors.New("model config: document requires source provenance")
	}
	sort.Slice(value.Sources, func(i, j int) bool { return value.Sources[i].Name < value.Sources[j].Name })
	for i, source := range value.Sources {
		if source.Name == "" || strings.ContainsAny(source.Name, "\x00\r\n\\/") {
			return fmt.Errorf("model config: source %d requires a bare file name", i)
		}
		if i > 0 && source.Name == value.Sources[i-1].Name {
			return fmt.Errorf("model config: source %q listed twice", source.Name)
		}
		if len(source.SHA256) != hex.EncodedLen(sha256.Size) || strings.ToLower(source.SHA256) != source.SHA256 {
			return fmt.Errorf("model config: source %q requires a lowercase sha256 digest", source.Name)
		}
		if _, err := hex.DecodeString(source.SHA256); err != nil {
			return fmt.Errorf("model config: source %q digest is not hex", source.Name)
		}
	}
	return nil
}
