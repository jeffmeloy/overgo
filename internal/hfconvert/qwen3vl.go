package hfconvert

import (
	"encoding/json"
	"errors"
	"path/filepath"

	"overgo/internal/gguf"
	"overgo/internal/hfgguf"
	"overgo/internal/hfrepo"
	"overgo/internal/jsonfile"
)

const qwen3VLModelType = "qwen3_vl"

// embeddingTerminal checks the single-sequence template. The last pooled token
// is the processor's appended special token, distinct from the chat EOS.
func embeddingTerminal(file tokenizerFile) (string, error) {
	var chain postProcessorNode
	if err := json.Unmarshal(file.PostProcessor, &chain); err != nil {
		return "", err
	}
	if chain.Type == "Sequence" && len(chain.Processors) == 2 && chain.Processors[0].Type == "ByteLevel" {
		template := chain.Processors[1]
		if template.Type == "TemplateProcessing" && len(template.Single) == 2 {
			var first struct{ Sequence struct{ ID string } }
			var last struct{ SpecialToken struct{ ID string } }
			if err := json.Unmarshal(template.Single[0], &first); err != nil {
				return "", err
			}
			if err := json.Unmarshal(template.Single[1], &last); err != nil {
				return "", err
			}
			for _, token := range file.Added {
				if first.Sequence.ID == "A" && token.Special && token.Content != "" && token.Content == last.SpecialToken.ID {
					return token.Content, nil
				}
			}
		}
	}
	return "", errors.New("HF converter: unsupported embedding token template")
}

// qwen3VLEmbeddingView binds the Sentence Transformers prompt and pooling contract to the model view.
func qwen3VLEmbeddingView(directory string, repo *hfrepo.Repository, name string) (*gguf.File, error) {
	var prompts struct {
		Default string            `json:"default_prompt_name"`
		Prompts map[string]string `json:"prompts"`
	}
	if err := jsonfile.Decode(filepath.Join(directory, "config_sentence_transformers.json"), &prompts); err != nil {
		return nil, err
	}
	var pooling struct {
		Width         uint32 `json:"embedding_dimension"`
		Mode          string `json:"pooling_mode"`
		IncludePrompt bool   `json:"include_prompt"`
	}
	if err := jsonfile.Decode(filepath.Join(directory, "1_Pooling", "config.json"), &pooling); err != nil {
		return nil, err
	}
	instruction := prompts.Prompts[prompts.Default]
	metadata, tensors, err := hfgguf.Qwen3VLView(repo)
	if err != nil {
		return nil, err
	}
	if instruction == "" || pooling.Mode != "lasttoken" || !pooling.IncludePrompt || pooling.Width == 0 {
		return nil, errors.New("HF converter: unsupported embedding prompt or pooling policy")
	}
	for _, item := range metadata {
		if item.Key == "qwen3vl.embedding_length" && item.Value.Data != pooling.Width {
			return nil, errors.New("HF converter: pooling width differs from the decoder")
		}
	}
	metadata, _, err = qwen35ModelMetadata(directory, repo, metadata, name)
	if err != nil {
		return nil, err
	}
	metadata = append(metadata, gguf.StringMetadata("embedding.instruction", instruction))
	return viewed(directory, metadata, tensors, repo)
}
