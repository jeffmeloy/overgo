package hfgguf

import (
	"errors"
	"fmt"
	"strings"

	"overgo/internal/gguf"
	"overgo/internal/hfrepo"
	"overgo/internal/strictjson"
)

// Qwen3VLView reads a dense multimodal embedding model directly from the published tensors.
func Qwen3VLView(repo *hfrepo.Repository) ([]gguf.Metadata, []gguf.ViewTensor, error) {
	if repo == nil || repo.Tensors == nil || repo.Identity.ModelType != "qwen3_vl" {
		return nil, nil, errors.New("HF/GGUF adapter: expected a Qwen3-VL repository")
	}
	text, err := qwen35TextConfig(repo.Config)
	if err != nil {
		return nil, nil, err
	}
	decoder := *repo
	decoder.Config = text
	items, err := denseMetadata(&decoder, "qwen3vl")
	if err != nil {
		return nil, nil, err
	}
	var rotary struct {
		Interleaved bool    `json:"mrope_interleaved"`
		Sections    []int32 `json:"mrope_section"`
		Type        string  `json:"rope_type"`
	}
	if err := strictjson.DecodeBytes(text["rope_scaling"], &rotary); err != nil {
		return nil, nil, err
	}
	if !rotary.Interleaved || len(rotary.Sections) != 3 || rotary.Type != "default" {
		return nil, nil, errors.New("HF/GGUF adapter: unsupported multimodal rotary layout")
	}
	vision, err := qwenVisionConfig(repo)
	if err != nil {
		return nil, nil, err
	}
	items = append(items, gguf.ArrayMetadata("qwen3vl.rope.dimension_sections", gguf.ValueTypeInt32, append(rotary.Sections, 0)),
		gguf.Uint32Metadata("qwen3vl.n_deepstack_layers", uint32(len(vision.DeepstackIndexes))),
		gguf.Uint32Metadata("qwen3vl.pooling_type", 3)) // GGUF LLAMA_POOLING_TYPE_LAST.
	mappings, err := collectTensorMappings(repo.Tensors, func(name string) (string, bool, error) {
		if strings.HasPrefix(name, "model.visual.") {
			return "", false, nil
		}
		if !strings.HasPrefix(name, "model.language_model.") || strings.Contains(name, ".linear_attn.") {
			return "", false, fmt.Errorf("HF/GGUF adapter: unexpected Qwen3-VL embedding tensor %s", name)
		}
		target, ok, err := qwen35TensorName(name, 0)
		// Dense Qwen uses ordinary RMS scales before the MLP, without the
		// recurrent decoder's scale shift or its post-attention naming.
		return strings.Replace(target, ".post_attention_norm.", ".ffn_norm.", 1), ok, err
	}, nil, nil)
	if err != nil {
		return nil, nil, err
	}
	return items, mappedViewTensors(mappings), nil
}

func qwenVisionConfig(repo *hfrepo.Repository) (qwen35VisionConfig, error) {
	var cfg qwen35VisionConfig
	if err := strictjson.DecodeBytes(repo.Config["vision_config"], &cfg); err != nil {
		return cfg, fmt.Errorf("HF/GGUF adapter: vision config: %w", err)
	}
	if cfg.ModelType != repo.Identity.ModelType || (cfg.ModelType != "qwen3_vl" && len(cfg.DeepstackIndexes) != 0) {
		return cfg, errors.New("HF/GGUF adapter: incompatible vision configuration")
	}
	for i, layer := range cfg.DeepstackIndexes {
		if layer < 0 || layer >= int(cfg.Depth) || (i > 0 && layer <= cfg.DeepstackIndexes[i-1]) {
			return cfg, fmt.Errorf("HF/GGUF adapter: invalid deepstack layer %d", layer)
		}
	}
	return cfg, nil
}
