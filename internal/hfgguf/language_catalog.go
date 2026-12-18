package hfgguf

import (
	"errors"
	"fmt"
	"overgo/internal/gguf"
	"overgo/internal/hfrepo"
	"overgo/internal/model"
	"slices"
	"strings"
)

// LanguageOutput names the execution contract a language catalog must support.
type LanguageOutput string

const (
	// LanguageTokens retains the prediction topology required for token generation.
	LanguageTokens LanguageOutput = "tokens"
	// LanguageHidden excludes prediction-only weights from the hidden-state consumer.
	LanguageHidden LanguageOutput = "hidden-states"
	// LanguageHiddenComfyUI is LanguageHidden computed as ComfyUI computes a text encoder's states
	// (model.ArithmeticComfyUIF32), each zero-centered norm's scale rounded to BF16 as its RMSNorm gives it
	// (comfyUINormScales): a native BF16 Qwen 3.5 base model's alone.
	LanguageHiddenComfyUI LanguageOutput = "hidden-states-comfyui"
)

// hidden says the output is a hidden-state consumer's, which reads no prediction-only weight.
func (o LanguageOutput) hidden() bool {
	return o == LanguageHidden || o == LanguageHiddenComfyUI
}

// LanguageCatalog holds shape-checked metadata without loading tensor payloads.
type LanguageCatalog struct {
	Output   LanguageOutput
	Spec     model.Spec
	Weights  model.Weights
	mappings []tensorMapping
}

// TensorBinding binds source storage to the converter's ordered operations.
// Shapes use source row-major order on both sides of the conversion.
type TensorBinding struct {
	Source        string            `json:"source"`
	Target        string            `json:"target"`
	SourceShape   []uint64          `json:"source_shape"`
	TargetShape   []uint64          `json:"target_shape"`
	SourceStorage string            `json:"source_storage"`
	TargetStorage string            `json:"target_storage"`
	SourceBytes   uint64            `json:"source_bytes"`
	TargetBytes   uint64            `json:"target_bytes"`
	Transforms    []TensorTransform `json:"transforms,omitempty"`
}

// Bindings returns independent descriptions of the validated materialization mappings.
// Storage conversion precedes the declared payload operations.
func (c LanguageCatalog) Bindings() []TensorBinding {
	bindings := make([]TensorBinding, 0, len(c.mappings))
	for _, mapping := range c.mappings {
		traits, _ := mapping.storage.Traits()
		bindings = append(bindings, TensorBinding{
			Source: mapping.tensor.Name, Target: mapping.name,
			SourceShape: slices.Clone(mapping.tensor.Shape), TargetShape: slices.Clone(mapping.shape),
			SourceStorage: mapping.tensor.DType, TargetStorage: mapping.storage.String(),
			SourceBytes: uint64(mapping.tensor.Size()), TargetBytes: mapping.tensor.Elements() * traits.TypeSize,
			Transforms: slices.Clone(mapping.transforms),
		})
	}
	return bindings
}

// Payload opens a fresh stream with the catalog's declared storage and transforms.
// The source repository must remain open until the stream has been consumed.
func (c LanguageCatalog) Payload(name string) (gguf.TensorData, error) {
	for _, mapping := range c.mappings {
		if mapping.name == name {
			data, err := mappedTensorData([]tensorMapping{mapping})
			if err != nil {
				return gguf.TensorData{}, err
			}
			return data[0], nil
		}
	}
	return gguf.TensorData{}, fmt.Errorf("HF/GGUF adapter: tensor %q has no catalog payload", name)
}

// InspectLanguageModel resolves an explicit output contract through existing mappings.
// Base-model conditioning does not establish token-generation eligibility.
func InspectLanguageModel(repository *hfrepo.Repository, output LanguageOutput) (LanguageCatalog, error) {
	if repository == nil || repository.Tensors == nil {
		return LanguageCatalog{}, errors.New("HF/GGUF adapter: nil repository")
	}
	if output != LanguageTokens && !output.hidden() {
		return LanguageCatalog{}, fmt.Errorf("HF/GGUF adapter: unknown language output %q", output)
	}
	var items []gguf.Metadata
	var mappings []tensorMapping
	var err error
	switch repository.Identity.ModelType {
	case "llama", "qwen2":
		items, err = denseMetadata(repository, repository.Identity.ModelType)
		if err == nil && output == LanguageHiddenComfyUI {
			err = fmt.Errorf("HF/GGUF adapter: %s holds no ComfyUI conditioning", repository.Identity.ModelType)
		}
		if err == nil {
			mappings, err = collectTensorMappings(repository.Tensors, func(name string) (string, bool, error) {
				if output.hidden() && (name == "lm_head.weight" || name == "lm_head.bias") {
					return "", false, nil
				}
				return denseTensorName(name)
			}, nil, nil)
		}
	case "qwen3_5":
		var blocks uint32
		items, blocks, err = qwen35MetadataForOutput(repository, output)
		if err == nil {
			var native bool
			native, err = qwen35NativeConditioning(repository, output)
			if err == nil && output == LanguageHiddenComfyUI && !native {
				err = errors.New("HF/GGUF adapter: ComfyUI conditioning requires a native BF16 Qwen 3.5 base model")
			}
			if err == nil {
				mappings, err = qwen35MappingsForOutput(repository, blocks, output, native)
				arithmetic := model.ArithmeticTransformersBF16
				if output == LanguageHiddenComfyUI {
					arithmetic = model.ArithmeticComfyUIF32
				}
				if native {
					items = append(items, metadata("general.source_arithmetic", gguf.ValueTypeString, string(arithmetic)))
				}
			}
		}
	default:
		return LanguageCatalog{}, fmt.Errorf("HF/GGUF adapter: unsupported language model type %q", repository.Identity.ModelType)
	}
	if err != nil {
		return LanguageCatalog{}, err
	}
	tensors, err := mappedTensorCatalog(mappings)
	if err != nil {
		return LanguageCatalog{}, err
	}
	file, err := gguf.Catalog(items, tensors)
	if err != nil {
		return LanguageCatalog{}, err
	}
	spec, err := model.ReadSpec(file)
	if err != nil {
		return LanguageCatalog{}, err
	}
	weights, err := model.ReadWeights(file, spec)
	if err != nil {
		return LanguageCatalog{}, err
	}
	if output.hidden() && (weights.Output != nil || spec.NextNPredictLayers != 0) {
		return LanguageCatalog{}, errors.New("HF/GGUF adapter: hidden-state catalog contains prediction topology")
	}
	return LanguageCatalog{Output: output, Spec: spec, Weights: weights, mappings: mappings}, nil
}

func qwen35BaseModel(repository *hfrepo.Repository) bool {
	return slices.Contains(repository.Identity.Architectures, "Qwen3_5Model")
}

// qwen35DraftPrefix names the tensors of a Qwen 3.5 checkpoint's draft (multi-token prediction) layer.
const qwen35DraftPrefix = "mtp."

// qwen35HoldsDraft is whether the checkpoint holds its draft layer's tensors.
func qwen35HoldsDraft(repository *hfrepo.Repository) bool {
	for name := range repository.Tensors.Tensors {
		if strings.HasPrefix(name, qwen35DraftPrefix) {
			return true
		}
	}
	return false
}

func qwen35MappingsForOutput(repository *hfrepo.Repository, blocks uint32, output LanguageOutput, native bool) ([]tensorMapping, error) {
	dims, err := qwen35LinearDimensions(repository)
	if err != nil {
		return nil, err
	}
	base := qwen35BaseModel(repository)
	transforms := qwen35TensorTransforms(dims, native)
	if output == LanguageHiddenComfyUI {
		transforms = comfyUINormScales(transforms)
	} else if native && !base {
		// Transformers loads the floating-point parameters in the requested
		// dtype before the gated norm or decay promotes its operands.
		original := transforms
		transforms = func(name string) []TensorTransform {
			if repository.Tensors.Tensors[name].DType == "F32" {
				return []TensorTransform{{Operation: transformRoundBF16}}
			}
			return original(name)
		}
	}
	return collectTensorMappings(repository.Tensors, func(name string) (string, bool, error) {
		if output.hidden() && (strings.HasPrefix(name, "mtp.") || name == "lm_head.weight") {
			if base {
				return "", false, fmt.Errorf("HF/GGUF adapter: base model has prediction tensor %q", name)
			}
			return "", false, nil
		}
		if base {
			if !strings.HasPrefix(name, "language_model.") && !strings.HasPrefix(name, "visual.") {
				return "", false, fmt.Errorf("HF/GGUF adapter: base model tensor %q has no declared component", name)
			}
			name = "model." + name
		}
		return qwen35TensorName(name, blocks)
	}, qwen35TensorShape, transforms)
}

func qwen35NativeConditioning(repository *hfrepo.Repository, output LanguageOutput) (bool, error) {
	if !output.hidden() {
		return false, nil
	}
	conditional := !qwen35BaseModel(repository)
	if conditional && (output != LanguageHidden || !slices.Contains(repository.Identity.Architectures, "Qwen3_5ForConditionalGeneration")) {
		return false, nil
	}
	storage, present, err := optional[string](repository.Config, "dtype")
	if err != nil || !conditional && storage != "bfloat16" {
		return false, err
	}
	text, err := qwen35TextConfig(repository.Config)
	if err != nil {
		return false, err
	}
	textStorage, declared, err := optional[string](text, "dtype")
	if err != nil || conditional && !declared {
		return false, err
	}
	prefix := "language_model."
	if conditional {
		// The conditional checkpoint declares the precision of its text tower
		// independently. Its vision and draft weights do not feed this graph.
		prefix = "model." + prefix
		if !present {
			storage = textStorage
		}
	}
	if declared && textStorage != storage {
		return false, fmt.Errorf("HF/GGUF adapter: text dtype %q differs from model storage %q", textStorage, storage)
	}
	if storage != "bfloat16" {
		return false, nil
	}
	for name, tensor := range repository.Tensors.Tensors {
		if !strings.HasPrefix(name, prefix) || tensor.DType == "BF16" {
			continue
		}
		// Conditional checkpoints store recurrent log decay and group norm
		// scales in F32 even when the text tower runs in BF16.
		if conditional && tensor.DType == "F32" && (strings.HasSuffix(name, ".linear_attn.A_log") || strings.HasSuffix(name, ".linear_attn.norm.weight")) {
			continue
		}
		return false, fmt.Errorf("HF/GGUF adapter: native BF16 tensor %q declares %s storage", name, tensor.DType)
	}
	return true, nil
}
