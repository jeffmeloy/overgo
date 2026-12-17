package hfconvert

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"

	"overgo/internal/gguf"
	"overgo/internal/hfgguf"
	"overgo/internal/hfrepo"
	"overgo/internal/modelartifact"
)

// convertDeepSeekOCR writes a DeepSeek-OCR family checkpoint: the decoder as
// the model and the document encoder as the mmproj.
func convertDeepSeekOCR(directory string, options Options) (Report, error) {
	repository, err := hfrepo.Open(directory)
	if err != nil {
		return Report{}, err
	}
	defer repository.Close()
	report := Report{}
	if options.OutputPath != "" {
		modelReport, modelErr := writeDeepSeekOCRModel(directory, repository, options)
		if modelErr != nil {
			return report, modelErr
		}
		report = modelReport
	}
	if options.ProjectorPath != "" {
		metadata, tensors, projectorErr := hfgguf.DeepSeekOCRProjectorConversion(repository)
		if projectorErr != nil {
			return report, projectorErr
		}
		slices.SortFunc(tensors, func(left, right gguf.TensorData) int { return strings.Compare(left.Name, right.Name) })
		if err := gguf.WriteFileExclusive(options.ProjectorPath, metadata, tensors, gguf.WriteOptions{}); err != nil {
			return report, err
		}
		report.ProjectorTensors = len(tensors)
	}
	return report, nil
}

func writeDeepSeekOCRModel(directory string, repository *hfrepo.Repository, options Options) (Report, error) {
	metadata, tensors, err := hfgguf.DeepSeekOCRConversion(repository)
	if err != nil {
		return Report{}, err
	}
	if name := strings.TrimSpace(options.Name); name != "" {
		for index := range metadata {
			if metadata[index].Key == "general.name" {
				metadata[index] = gguf.StringMetadata("general.name", name)
			}
		}
	}
	language, err := hfgguf.DeepSeekOCRLanguageConfig(repository)
	if err != nil {
		return Report{}, err
	}
	var vocabulary uint32
	if raw, ok := language["vocab_size"]; ok {
		if err := json.Unmarshal(raw, &vocabulary); err != nil {
			return Report{}, fmt.Errorf("HF converter: parse language config: %w", err)
		}
	}
	if vocabulary == 0 {
		return Report{}, errors.New("HF converter: DeepSeek-OCR vocabulary size is missing")
	}
	tokenizerItems, err := tokenizerMetadata(directory, vocabulary, language["eos_token_id"], false)
	if err != nil {
		return Report{}, err
	}
	metadata = append(metadata, tokenizerItems...)
	template, err := chatTemplateMetadata(directory)
	if err != nil {
		return Report{}, err
	}
	metadata = append(metadata, template...)
	slices.SortFunc(tensors, func(left, right gguf.TensorData) int { return strings.Compare(left.Name, right.Name) })
	if err := modelartifact.ValidateGeneratedCatalog(metadata, tensors); err != nil {
		return Report{}, err
	}
	if err := gguf.WriteFileExclusive(options.OutputPath, metadata, tensors, gguf.WriteOptions{}); err != nil {
		return Report{}, err
	}
	written, err := os.Stat(options.OutputPath)
	if err != nil {
		return Report{}, err
	}
	return Report{Tensors: len(tensors), VocabSize: int(vocabulary), OutputBytes: written.Size()}, nil
}
