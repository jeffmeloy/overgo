package hfconvert

// qwen3_5: metadata and tensor mapping delegate to the hfgguf serving adapter
// (one owner per mapping fact); this file adds tokenizer + chat template
// metadata, catalog self-check, and the GGUF write.

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"overgo/internal/gemma4convert"
	"overgo/internal/gguf"
	"overgo/internal/hfgguf"
	"overgo/internal/hfrepo"
	"overgo/internal/jsonfile"
	"overgo/internal/modelartifact"
)

type qwen35TokenConfig struct {
	Vocabulary uint32          `json:"vocab_size"`
	EOS        json.RawMessage `json:"eos_token_id"`
}

func convertQwen35(directory string, options Options) (Report, error) {
	repository, err := hfrepo.Open(directory)
	if err != nil {
		return Report{}, err
	}
	defer repository.Close()
	report := Report{}
	if options.OutputPath != "" {
		modelReport, modelErr := writeQwen35Model(directory, repository, options)
		if modelErr != nil {
			return report, modelErr
		}
		report = modelReport
	}
	if options.ProjectorPath != "" {
		metadata, tensors, projectorErr := hfgguf.Qwen35ProjectorConversion(repository)
		if projectorErr != nil {
			return report, projectorErr
		}
		if err := gguf.WriteFileExclusive(options.ProjectorPath, metadata, tensors, gguf.WriteOptions{}); err != nil {
			return report, err
		}
		written, statErr := os.Stat(options.ProjectorPath)
		if statErr != nil {
			return report, statErr
		}
		report.ProjectorTensors = len(tensors)
		report.OutputBytes += written.Size()
	}
	return report, nil
}

func writeQwen35Model(directory string, repository *hfrepo.Repository, options Options) (Report, error) {
	metadata, tensors, err := hfgguf.Qwen35Conversion(repository)
	if err != nil {
		return Report{}, err
	}
	metadata, vocabulary, err := qwen35ModelMetadata(directory, repository, metadata, options.Name)
	if err != nil {
		return Report{}, err
	}
	sort.Slice(tensors, func(i, j int) bool { return tensors[i].Name < tensors[j].Name })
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
	return Report{
		Tensors: len(tensors), VocabSize: int(vocabulary), OutputBytes: written.Size(),
	}, nil
}

// qwen35ModelType is the model_type of a Qwen 3.5 checkpoint's config.json.
const qwen35ModelType = "qwen3_5"

// gemma4ModelType is the model type of a Gemma 4 directory, which its converter serves as a view.
const gemma4ModelType = "gemma4_unified"

// View opens a Hugging Face directory of a text architecture the converter
// writes, a Qwen 3.5 checkpoint or one of a profile (archProfiles), as the
// GGUF Convert would write from it, named name where one is given: the same
// metadata and tensors, their bytes read from the directory's files when
// read, and nothing written (gguf.View). The file's Close closes the
// directory's files.
func View(directory, name string) (*gguf.File, error) {
	directory, err := filepath.Abs(directory)
	if err != nil {
		return nil, err
	}
	var config modelConfig
	if err := jsonfile.Decode(filepath.Join(directory, "config.json"), &config); err != nil {
		return nil, fmt.Errorf("HF converter: config: %w", err)
	}
	if _, profiled := archProfiles[config.ModelType]; profiled {
		return viewProfile(directory, name, config)
	}
	if config.ModelType == gemma4ModelType {
		// The FP8 feed-forward stays as it is stored, as the served conversion holds it.
		return gemma4convert.ModelView(directory, name, true)
	}
	if config.ModelType != qwen35ModelType && config.ModelType != qwen3VLModelType {
		return nil, fmt.Errorf("HF converter: model type %q has no mapping from its files to a prototype", config.ModelType)
	}
	repository, err := hfrepo.Open(directory)
	if err != nil {
		return nil, err
	}
	open := viewQwen35
	if config.ModelType == qwen3VLModelType {
		open = qwen3VLEmbeddingView
	}
	file, err := open(directory, repository, name)
	if err != nil {
		return nil, errors.Join(err, repository.Close())
	}
	return file, nil
}

// Viewed reports whether View serves directory as it is, so its model is
// served from its own files and never converted: a Qwen 3.5 checkpoint, or one
// of a text architecture the converter writes by profile. A directory with no config.json is not served; one whose
// config.json cannot be read is an error, never a model the converter would rewrite.
func Viewed(directory string) (bool, error) {
	var config modelConfig
	if kept, err := jsonfile.DecodeKept(filepath.Join(directory, "config.json"), &config); !kept {
		return false, err
	}
	_, profiled := archProfiles[config.ModelType]
	return config.ModelType == qwen3VLModelType || config.ModelType == qwen35ModelType || config.ModelType == gemma4ModelType || profiled, nil
}

// OpenDirectory is the gguf.DirectoryOpener for a model directory's language model, its View under no name: a model
// registered from its own files opens as a converted one does (gguf.OpenThrough(path, hfconvert.OpenDirectory)).
func OpenDirectory(directory string) (*gguf.File, error) { return View(directory, "") }

// OpenProjectorDirectory is the gguf.DirectoryOpener for a model directory's media projector: the GGUF its conversion
// would write, nothing written, a Gemma 4 directory's vision and audio projector read from the checkpoint as
// published. A directory's model view is not its projector: OpenDirectory gives the language model, this the projector.
func OpenProjectorDirectory(directory string) (*gguf.File, error) {
	var config modelConfig
	if err := jsonfile.Decode(filepath.Join(directory, "config.json"), &config); err != nil {
		return nil, fmt.Errorf("HF converter: config: %w", err)
	}
	if config.ModelType == qwen3VLModelType {
		repo, err := hfrepo.Open(directory)
		if err != nil {
			return nil, err
		}
		metadata, tensors, err := hfgguf.QwenProjectorView(repo)
		if err == nil {
			var file *gguf.File
			file, err = gguf.View(metadata, tensors, gguf.WriteOptions{}, directory, repo)
			if err == nil {
				return file, nil
			}
		}
		return nil, errors.Join(err, repo.Close())
	}
	if config.ModelType != gemma4ModelType {
		return nil, fmt.Errorf("HF converter: model type %q has no projector served from its files", config.ModelType)
	}
	return gemma4convert.ProjectorView(directory, "")
}

func viewQwen35(directory string, repository *hfrepo.Repository, name string) (*gguf.File, error) {
	metadata, tensors, err := hfgguf.Qwen35View(repository)
	if err != nil {
		return nil, err
	}
	metadata, _, err = qwen35ModelMetadata(directory, repository, metadata, name)
	if err != nil {
		return nil, err
	}
	return viewed(directory, metadata, tensors, repository)
}

// viewed is the GGUF a view of directory serves from metadata and tensors, its tensors ordered by name and held to
// the catalog a conversion is held to, closing closer with it.
func viewed(directory string, metadata []gguf.Metadata, tensors []gguf.ViewTensor, closer io.Closer) (*gguf.File, error) {
	slices.SortFunc(tensors, func(left, right gguf.ViewTensor) int { return strings.Compare(left.Name, right.Name) })
	declared := make([]gguf.TensorData, len(tensors))
	for index, tensor := range tensors {
		declared[index] = gguf.TensorData{Name: tensor.Name, Shape: tensor.Shape, Type: tensor.Type}
	}
	if err := modelartifact.ValidateGeneratedCatalog(metadata, declared); err != nil {
		return nil, err
	}
	return gguf.View(metadata, tensors, gguf.WriteOptions{}, directory, closer)
}

// qwen35ModelMetadata is a converted Qwen 3.5 model's metadata, its language
// model's named name where one is given, then its tokenizer's and its chat
// template's, and its vocabulary's size.
func qwen35ModelMetadata(directory string, repository *hfrepo.Repository, metadata []gguf.Metadata, name string) ([]gguf.Metadata, uint32, error) {
	if name := strings.TrimSpace(name); name != "" {
		for index := range metadata {
			if metadata[index].Key == "general.name" {
				metadata[index] = gguf.StringMetadata("general.name", name)
			}
		}
	}
	var text qwen35TokenConfig
	if err := json.Unmarshal(repository.Config["text_config"], &text); err != nil {
		return nil, 0, fmt.Errorf("HF converter: parse text config: %w", err)
	}
	if text.Vocabulary == 0 {
		return nil, 0, errors.New("HF converter: qwen3_5 vocabulary size is missing")
	}
	tokenizerItems, err := tokenizerMetadata(directory, text.Vocabulary, text.EOS, repository.Identity.ModelType == qwen3VLModelType)
	if err != nil {
		return nil, 0, err
	}
	metadata = append(metadata, tokenizerItems...)
	template, err := chatTemplateMetadata(directory)
	if err != nil {
		return nil, 0, err
	}
	return append(metadata, template...), text.Vocabulary, nil
}
