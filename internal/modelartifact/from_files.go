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
	"overgo/internal/checked"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/gguf"
	"overgo/internal/pathidentity"
	"overgo/internal/pytorchzip"
	"overgo/internal/safetensors"
)

// FileSpec: one explicit inventory component.
type FileSpec struct {
	Path                  string // component file path
	Name                  string // logical component name; also the tensor-fact namespace for weights
	Role                  artifact.ComponentRole
	GGUFArchitecture      string                     `json:"-"` // optional general.architecture constraint
	GGUFTransformerConfig map[string]json.RawMessage `json:"-"` // optional external transformer configuration
}

// FromFiles builds an Inventory from an explicit component list, for
// artifacts whose directory layout no repository walker owns (e.g. a
// multi-sub-model directory holding one safetensors file per head), each
// file identified by identify (Identifier), with cancellation between reads.
// Safetensors, single-file GGUF and PyTorch ZIP weights get tensor facts
// namespaced "<name>/<tensor>" so identical tensor names stay distinct.
func FromFiles(ctx context.Context, directory string, specs []FileSpec, identify Identifier) (inventory Inventory, err error) {
	if directory == "" || len(specs) == 0 {
		return Inventory{}, errors.New("model artifact: file inventory requires a directory and components")
	}
	absoluteRoot, err := pathidentity.Canonical(directory)
	if err != nil {
		return Inventory{}, fmt.Errorf("model artifact: inventory root: %w", err)
	}
	shardedDirs := map[string]bool{}
	for _, spec := range specs {
		if spec.Role == artifact.ComponentShardIndex || spec.Role == artifact.ComponentWeightsShard {
			abs, err := pathidentity.Canonical(spec.Path)
			if err != nil {
				return Inventory{}, fmt.Errorf("model artifact: shard %s: %w", spec.Path, err)
			}
			shardedDirs[filepath.Dir(abs)] = true
		}
	}
	roleOrdinals := map[artifact.ComponentRole]uint32{}
	components := make([]artifact.Component, 0, len(specs))
	descriptors := make([]artifact.Descriptor, 0, len(specs))
	locations := make([]artifact.Location, 0, len(specs)+1)
	sources := make(map[string]*safetensors.Source)
	defer func() {
		for _, source := range sources {
			err = errors.Join(err, source.Close())
		}
	}()
	var facts []TensorFact
	var format TensorFormat
	for _, spec := range specs {
		kind, mediaType := fileContract(spec.Role, spec.Path)
		if spec.GGUFTransformerConfig != nil && spec.GGUFArchitecture == "" {
			return Inventory{}, fmt.Errorf("model artifact: component %s needs an architecture for its transformer configuration", spec.Name)
		}
		if spec.GGUFArchitecture != "" && mediaType != ggufMediaType {
			return Inventory{}, fmt.Errorf("model artifact: component %s requires GGUF weights", spec.Name)
		}
		descriptor, absolute, err := identifyFileContext(ctx, spec.Path, kind, mediaType, identify)
		if err != nil {
			return Inventory{}, fmt.Errorf("model artifact: component %s: %w", spec.Name, err)
		}
		contained, err := pathidentity.Contains(absoluteRoot, absolute)
		if err != nil || !contained {
			return Inventory{}, errors.Join(err, fmt.Errorf("model artifact: component %s escapes inventory root", spec.Name))
		}
		ordinal := roleOrdinals[spec.Role]
		roleOrdinals[spec.Role]++
		components = append(components, artifact.Component{
			Role: spec.Role, Ordinal: ordinal, Name: spec.Name, Artifact: descriptor.ID,
		})
		descriptors = append(descriptors, descriptor)
		locations = append(locations, artifact.Location{Artifact: descriptor.ID, Kind: artifact.LocationFile, Value: absolute})
		var weightFacts []TensorFact
		var current TensorFormat
		switch mediaType {
		case safetensorsMediaType:
			current = TensorFormatSafetensors
			sourceDir := filepath.Dir(absolute)
			if shardedDirs[sourceDir] {
				source := sources[sourceDir]
				if source == nil {
					source, err = safetensors.OpenSource(sourceDir)
					if err != nil {
						return Inventory{}, err
					}
					sources[sourceDir] = source
				}
				weightFacts, err = namespacedTensorFacts(source, absolute, spec.Name)
			} else {
				weightFacts, err = singleFileSafetensorsFacts(absolute, spec.Name)
			}
		case pytorchZipMediaType:
			current = TensorFormatPyTorch
			weightFacts, err = pytorchTensorFacts(absolute, spec.Name)
		case ggufMediaType:
			current = TensorFormatGGUF
			weightFacts, err = singleFileGGUFFacts(absolute, spec)
		default:
			continue
		}
		if err != nil {
			return Inventory{}, fmt.Errorf("model artifact: component %s: %w", spec.Name, err)
		}
		if format == "" {
			format = current
		} else if format != current {
			format = TensorFormatMixed
		}
		facts = append(facts, weightFacts...)
	}
	manifest, err := artifact.NewManifest(artifact.KindModel, components)
	if err != nil {
		return Inventory{}, err
	}
	manifestLocation, err := artifact.CanonicalLocalLocation(manifest.ID, artifact.LocationDirectory, absoluteRoot)
	if err != nil {
		return Inventory{}, err
	}
	locations = append(locations, manifestLocation)
	slices.SortFunc(facts, func(left, right TensorFact) int { return strings.Compare(left.Name, right.Name) })
	tensors, err := NewTensorInventoryDocument(manifest.ID, format, facts)
	if err != nil {
		return Inventory{}, err
	}
	return Inventory{Manifest: manifest, TensorInventory: tensors, Components: descriptors, Locations: locations}, nil
}

func singleFileGGUFFacts(path string, spec FileSpec) ([]TensorFact, error) {
	// Only this file is identified. Never follow a split into an unlisted sibling.
	file, err := gguf.OpenWithOptions(path, gguf.Options{MaxSplitFiles: 1})
	if err != nil {
		return nil, err
	}
	if err := file.Close(); err != nil {
		return nil, err
	}
	if arch, _ := file.MetadataValue("general.architecture"); spec.GGUFArchitecture != "" && arch.Data != spec.GGUFArchitecture {
		return nil, fmt.Errorf("expected GGUF architecture %q", spec.GGUFArchitecture)
	}
	if spec.GGUFTransformerConfig != nil {
		stored, _ := file.MetadataValue(spec.GGUFArchitecture + ".transformer_config")
		raw, _ := stored.Data.(string)
		if err := checkTransformerConfig(raw, spec.GGUFTransformerConfig); err != nil {
			return nil, err
		}
	}
	if len(file.Tensors) == 0 {
		return nil, errors.New("empty GGUF weights")
	}
	return ggufTensorFacts(file, spec.Name+"/"), nil
}

func pytorchTensorFacts(filename, namespace string) ([]TensorFact, error) {
	catalog, err := pytorchzip.ReadCatalog(filename)
	if err != nil {
		return nil, err
	}
	facts := make([]TensorFact, len(catalog.Tensors))
	for index, tensor := range catalog.Tensors {
		storage, err := pytorchzip.StorageType(tensor.DType)
		if err != nil {
			return nil, fmt.Errorf("tensor %s: %w", tensor.Name, err)
		}
		elements, ok := checked.Uint64(tensor.Numel)
		if !ok {
			return nil, fmt.Errorf("tensor %s: negative element count", tensor.Name)
		}
		traits, _ := storage.Traits()
		bytes, ok := checked.Bytes(elements, traits.TypeSize)
		if !ok {
			return nil, fmt.Errorf("tensor %s: byte size overflows", tensor.Name)
		}
		shape := make([]uint64, len(tensor.Shape))
		for dimension, size := range tensor.Shape {
			extent, ok := checked.Uint64(size)
			if !ok {
				return nil, fmt.Errorf("tensor %s: negative dimension", tensor.Name)
			}
			shape[dimension] = extent
		}
		facts[index] = TensorFact{
			Name: namespace + "/" + tensor.Name, Shape: shape,
			Storage: storage.String(), Bytes: bytes,
		}
	}
	return facts, nil
}

func fileContract(role artifact.ComponentRole, path string) (artifact.Kind, string) {
	switch role {
	case artifact.ComponentConfig, artifact.ComponentShardIndex:
		return artifact.KindFile, jsonMediaType
	case artifact.ComponentWeights, artifact.ComponentWeightsShard:
		// PyTorch convention also uses .pth.tar for ZIP checkpoints. The
		// selected reader validates the actual container and tensor metadata.
		switch filepath.Ext(strings.TrimSuffix(strings.ToLower(path), ".tar")) {
		case ".gguf":
			return artifact.KindTensorSet, ggufMediaType
		case ".pth", ".pt":
			return artifact.KindTensorSet, pytorchZipMediaType
		}
		return artifact.KindTensorSet, safetensorsMediaType
	default:
		if role == artifact.ComponentCompanion && strings.EqualFold(filepath.Ext(path), ".py") {
			return artifact.KindFile, "text/x-python"
		}
		return artifact.KindFile, binaryMediaType
	}
}

// singleFileSafetensorsFacts opens exactly one declared safetensors file so
// sibling safetensors in the same directory can neither smuggle facts nor
// collide on tensor names.
func singleFileSafetensorsFacts(path, namespace string) (facts []TensorFact, err error) {
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	return shardTensorFacts(source, filepath.Base(path), namespace), nil
}

// namespacedTensorFacts reads one indexed shard's logical facts from a
// directory-scoped safetensors source.
func namespacedTensorFacts(source *safetensors.Source, path, namespace string) ([]TensorFact, error) {
	base := filepath.Base(path)
	if !source.Indexed() || !source.ContainsShard(base) {
		return nil, fmt.Errorf("weights shard %s is not indexed in its directory (shards %v)", base, source.Shards())
	}
	return shardTensorFacts(source, base, namespace), nil
}

func shardTensorFacts(source *safetensors.Source, base, namespace string) []TensorFact {
	var names []string
	for _, name := range source.Names() {
		t := source.Tensors[name]
		// ComfyUI marks scaled FP8 files with an empty format tag. Its
		// header is covered by the file digest, but it stores no weights.
		if name == "scaled_fp8" && t.DType == "F8_E4M3" && len(t.Shape) == 1 && t.Shape[0] == 0 && t.Size() == 0 {
			continue
		}
		if t.Shard == base {
			names = append(names, name)
		}
	}
	facts := make([]TensorFact, len(names))
	for index, name := range names {
		tensor := source.Tensors[name]
		facts[index] = TensorFact{
			Name: namespace + "/" + name, Shape: slices.Clone(tensor.Shape),
			Storage: strings.ToLower(tensor.DType), Bytes: uint64(tensor.Size()),
		}
	}
	return facts
}

// FromSafetensorsDirectory inventories one weight file and its declared companions, each identified by identify
// (Identifier).
func FromSafetensorsDirectory(ctx context.Context, label, path, config string, identify Identifier, companions ...FileSpec) (Inventory, error) {
	entries, err := os.ReadDir(readnotes.Path(path))
	if err != nil {
		return Inventory{}, err
	}
	weights := ""
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(strings.ToLower(entry.Name()), ".safetensors") {
			continue
		}
		if weights != "" {
			return Inventory{}, fmt.Errorf("%s Inventory: multiple safetensors files in %s", label, path)
		}
		weights = entry.Name()
	}
	if weights == "" {
		return Inventory{}, fmt.Errorf("%s Inventory: no safetensors weights in %s", label, path)
	}
	specs := []FileSpec{
		{Path: filepath.Join(path, config), Name: "config", Role: artifact.ComponentConfig},
		{Path: filepath.Join(path, weights), Name: "weights", Role: artifact.ComponentWeights},
	}
	for _, companion := range companions {
		companion.Path = filepath.Join(path, companion.Path)
		specs = append(specs, companion)
	}
	return FromFiles(ctx, path, specs, identify)
}
