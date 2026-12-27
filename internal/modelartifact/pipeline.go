package modelartifact

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/pathidentity"
	"overgo/internal/strictjson"
)

// pipelineComponentFields is the library/class pair in Diffusers model_index.json.
// Reconsider it if the upstream component declaration format changes.
const pipelineComponentFields = 2

// PipelineComponent names an upstream library and class without executing source.
type PipelineComponent struct {
	Name    string `json:"name"`
	Library string `json:"library"`
	Class   string `json:"class"`
}

// ReadPipelineComponents validates and sorts the present component declarations.
// Optional null pairs are absent and component paths must remain inside the root.
func ReadPipelineComponents(directory string) ([]PipelineComponent, error) {
	_, components, err := readPipeline(directory)
	return components, err
}

func readPipeline(directory string) (string, []PipelineComponent, error) {
	index, err := pipelineConfig(filepath.Join(directory, "model_index.json"))
	if err != nil {
		return "", nil, err
	}
	var class string
	if err := strictjson.DecodeBytes(index["_class_name"], &class); err != nil || class == "" {
		return "", nil, errors.Join(err, errors.New("model artifact: pipeline requires a nonempty _class_name"))
	}
	components, err := pipelineComponents(directory, index)
	return class, components, err
}

func pipelineComponents(directory string, index map[string]json.RawMessage) ([]PipelineComponent, error) {
	var components []PipelineComponent
	for name, encoded := range index {
		if strings.HasPrefix(name, "_") {
			continue
		}
		var value any
		if err := strictjson.DecodeBytes(encoded, &value); err != nil {
			return nil, err
		}
		parameters, isArray := value.([]any)
		if !isArray {
			continue
		}
		componentPair := false
		for _, parameter := range parameters {
			if parameter == nil {
				componentPair = true
			}
			if _, ok := parameter.(string); ok {
				componentPair = true
			}
		}
		if !componentPair {
			continue
		}
		if name == "" || name == "." || name == ".." || strings.ContainsAny(name, "/\\") || !filepath.IsLocal(name) {
			return nil, fmt.Errorf("model artifact: invalid pipeline component %q", name)
		}
		var pair []*string
		if err := strictjson.DecodeBytes(encoded, &pair); err != nil || len(pair) != pipelineComponentFields {
			return nil, errors.Join(err, fmt.Errorf("model artifact: pipeline component %q requires a library/class pair", name))
		}
		if pair[0] == nil && pair[1] == nil {
			continue
		}
		if pair[0] == nil || pair[1] == nil || *pair[0] == "" || *pair[1] == "" {
			return nil, fmt.Errorf("model artifact: incomplete pipeline component %q", name)
		}
		componentDir := filepath.Join(directory, name)
		contained, err := pathidentity.Contains(directory, componentDir)
		if err != nil || !contained {
			return nil, errors.Join(err, fmt.Errorf("model artifact: pipeline component %q escapes its root", name))
		}
		if strings.ContainsAny(*pair[0], "/\\") || strings.HasPrefix(*pair[0], ".") {
			return nil, fmt.Errorf("model artifact: invalid component module %q", *pair[0])
		}
		components = append(components, PipelineComponent{Name: name, Library: *pair[0], Class: *pair[1]})
	}
	if len(components) == 0 {
		return nil, errors.New("model artifact: pipeline declares no present components")
	}
	slices.SortFunc(components, func(a, b PipelineComponent) int { return strings.Compare(a.Name, b.Name) })
	return components, nil
}

// fromHFPipeline inventories declared components without importing their source.
// A config.json component normally requires safetensors. Kandinsky SR
// publishes the transformer at the root alongside its Diffusers components.
func fromHFPipeline(ctx context.Context, directory string, identify Identifier) (Inventory, error) {
	class, components, err := readPipeline(directory)
	if err != nil {
		return Inventory{}, err
	}
	if class == "KandinskyImageSRPipeline" || class == "Kandinsky6SRPipeline" {
		if inventory, found, err := kandinskyGGUF(ctx, directory, class, components, identify); found || err != nil {
			return inventory, err
		}
	}
	files := map[string]artifact.ComponentRole{"model_index.json": artifact.ComponentConfig}
	for _, component := range components {
		name := component.Name
		componentDir := filepath.Join(directory, name)
		entries, err := os.ReadDir(readnotes.Path(componentDir))
		if err != nil {
			return Inventory{}, err
		}
		var weights []string
		hasConfig, hasPolicy := false, false
		for _, entry := range entries {
			base := entry.Name()
			relative := filepath.ToSlash(filepath.Join(name, base))
			role, _, _ := companionContract(base)
			switch {
			case base == "config.json" || base == "scheduler_config.json" || base == "tokenizer_config.json":
				if _, err := pipelineConfig(filepath.Join(componentDir, base)); err != nil {
					return Inventory{}, err
				}
				hasConfig = hasConfig || base == "config.json"
				hasPolicy = true
				if base != "tokenizer_config.json" {
					role = artifact.ComponentConfig
				}
			case strings.HasSuffix(base, ".safetensors.index.json"):
				role = artifact.ComponentShardIndex
			case strings.HasSuffix(base, ".safetensors"):
				weights = append(weights, relative)
				continue
			case role == artifact.ComponentCompanion:
				continue
			}
			files[relative] = role
		}
		if !hasPolicy || (hasConfig && len(weights) == 0) {
			return Inventory{}, fmt.Errorf("model artifact: component %q requires configuration and model components require safetensors weights", name)
		}
		for _, weight := range weights {
			role := artifact.ComponentWeights
			if len(weights) > 1 {
				role = artifact.ComponentWeightsShard
			}
			files[weight] = role
		}
		source := component.Library + ".py"
		if info, err := os.Stat(readnotes.Path(filepath.Join(directory, source))); err == nil && !info.IsDir() {
			files[source] = artifact.ComponentCompanion
		} else if err != nil && !errors.Is(err, os.ErrNotExist) {
			return Inventory{}, err
		}
	}
	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	slices.Sort(names)
	specs := make([]FileSpec, 0, len(names))
	for _, name := range names {
		specs = append(specs, FileSpec{Path: filepath.Join(directory, filepath.FromSlash(name)), Name: name, Role: files[name]})
	}
	return FromFiles(ctx, directory, specs, identify)
}

func pipelineConfig(path string) (map[string]json.RawMessage, error) {
	data, err := artifact.ReadContentFile(path)
	if err != nil {
		return nil, err
	}
	var config map[string]json.RawMessage
	if err := strictjson.DecodeBytes(data, &config); err != nil {
		return nil, fmt.Errorf("model artifact: pipeline config %s: %w", path, err)
	}
	if config == nil {
		return nil, fmt.Errorf("model artifact: pipeline config %s must be an object", path)
	}
	return config, nil
}
