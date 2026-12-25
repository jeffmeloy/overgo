package modelartifact

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/fsatomic"
	"overgo/internal/gguf"
	"overgo/internal/hfrepo"
	"overgo/internal/pathidentity"
	"overgo/internal/tensor"
)

const (
	ggufMediaType        = "application/vnd.gguf"
	safetensorsMediaType = "application/vnd.safetensors"
	pytorchZipMediaType  = "application/vnd.pytorch.zip"
	jsonMediaType        = artifact.JSONMediaType
	textMediaType        = "text/plain"
	binaryMediaType      = "application/octet-stream"
	componentDigits      = 5
)

// Inventory: logical model plus physical component facts
type Inventory struct {
	Manifest        artifact.Manifest
	TensorInventory TensorInventoryDocument
	Components      []artifact.Descriptor
	Locations       []artifact.Location
}

// FromHFPath inventories one Hugging Face repository directory, reading each file whole.
func FromHFPath(path string) (Inventory, error) {
	return FromHFPathContext(context.Background(), path, nil)
}

// FromHFPathContext inventories an HF source with cancellation between hash reads, each file identified by identify
// (Identifier).
func FromHFPathContext(ctx context.Context, path string, identify Identifier) (Inventory, error) {
	if ctx == nil {
		return Inventory{}, errors.New("model artifact: inventory requires a context")
	}
	if err := ctx.Err(); err != nil {
		return Inventory{}, err
	}
	if _, err := os.Stat(readnotes.Path(filepath.Join(path, "model_index.json"))); err == nil {
		return fromHFPipeline(ctx, path, identify)
	} else if !errors.Is(err, os.ErrNotExist) {
		return Inventory{}, err
	}
	repository, err := hfrepo.Open(path)
	if err != nil {
		return Inventory{}, err
	}
	inventory, inventoryErr := fromHFRepository(ctx, repository, identify)
	return inventory, errors.Join(inventoryErr, repository.Close())
}

func (i Inventory) Batch(key string) (artifact.Batch, error) {
	tensors, err := i.TensorInventory.Content()
	if err != nil {
		return artifact.Batch{}, err
	}
	locations := make([]artifact.LocationEvent, len(i.Locations))
	for index, location := range i.Locations {
		locations[index] = artifact.LocationEvent{Location: location, Action: artifact.LocationAdd}
	}
	return artifact.Batch{
		Key: key, Artifacts: i.Components, Contents: []artifact.Content{tensors},
		Manifests: []artifact.Manifest{i.Manifest}, Locations: locations,
		Lineage: i.TensorInventory.Lineage(),
	}, nil
}

// FromGGUFPath inventories all physical shards declared by a GGUF input, with cancellation between hash reads; a model
// directory opens through directory.
func FromGGUFPath(ctx context.Context, path string, directory gguf.DirectoryOpener) (Inventory, error) {
	file, err := gguf.OpenThrough(path, directory)
	if err != nil {
		return Inventory{}, err
	}
	inventory, inventoryErr := FromGGUFContext(ctx, file, artifact.KindModel)
	return inventory, errors.Join(inventoryErr, file.Close())
}

// FromGGUFContext inventories GGUF sources with cancellation between hash reads.
// An optional claimer supplies previously checked file identities for intake.
// Serving must still prove those identities when opening the model.
func FromGGUFContext(ctx context.Context, file *gguf.File, kind artifact.Kind, claims ...Claimer) (Inventory, error) {
	if ctx == nil {
		return Inventory{}, errors.New("model artifact: inventory requires a context")
	}
	if err := ctx.Err(); err != nil {
		return Inventory{}, err
	}
	var claim Claimer
	switch len(claims) {
	case 0:
	case 1:
		claim = claims[0]
	default:
		return Inventory{}, errors.New("model artifact: expected one GGUF claimer")
	}
	inventory, _, err := FromGGUFClaimedContext(ctx, file, kind, claim)
	return inventory, err
}

// Claimer reports the identity remembered for the file at an absolute path and
// the size it had, without reading the file.
type Claimer func(path string) (artifact.ID, uint64, bool)

// Claim is a Claimer over the inventory: the identity and size it recorded
// for the component file or directory view at an absolute path. Its reader
// must prove the claim before serving.
func (i Inventory) Claim(path string) (artifact.ID, uint64, bool) {
	for _, location := range i.Locations {
		if location.Value != path || (location.Kind != artifact.LocationFile && location.Kind != artifact.LocationDirectory) {
			continue
		}
		for _, component := range i.Components {
			if component.ID == location.Artifact {
				return component.ID, component.Size, true
			}
		}
	}
	return artifact.ID{}, 0, false
}

// describeShard names a shard's identity from the claimer when it has one of
// the size the parsed file has, and by hashing the file otherwise.
func describeShard(ctx context.Context, path string, size uint64, claimer Claimer) (descriptor artifact.Descriptor, absolute string, claimed bool, err error) {
	if claimer != nil {
		if absolute, err = pathidentity.Canonical(path); err == nil {
			if id, remembered, ok := claimer(absolute); ok && remembered == size && id.Kind() == artifact.KindTensorSet {
				return artifact.Descriptor{ID: id, Size: size, MediaType: ggufMediaType}, absolute, true, nil
			}
		}
	}
	descriptor, absolute, err = identifyFileContext(ctx, path, artifact.KindTensorSet, ggufMediaType, nil)
	return descriptor, absolute, false, err
}

// FromGGUFClaimed is FromGGUFContext where a shard the claimer knows is not read: its
// identity is a claim, and when any shard is claimed the shard identities are
// returned in shard order as claims the bytes have not yet proved. The caller
// must prove them before the model serves, by VerifyClaims or by a pass that
// hashes the bytes it uploads. The claims are nil when every shard was hashed.
func FromGGUFClaimed(file *gguf.File, kind artifact.Kind, claimer Claimer) (Inventory, []artifact.ID, error) {
	return FromGGUFClaimedContext(context.Background(), file, kind, claimer)
}

// FromGGUFClaimedContext is FromGGUFClaimed with cancellation between hash reads.
func FromGGUFClaimedContext(ctx context.Context, file *gguf.File, kind artifact.Kind, claimer Claimer) (Inventory, []artifact.ID, error) {
	if file == nil {
		return Inventory{}, nil, errors.New("model artifact: nil GGUF")
	}
	if !tensorBearingKind(kind) {
		return Inventory{}, nil, errors.New("model artifact: GGUF logical kind must be model or projector")
	}
	paths := file.SourcePaths()
	if len(paths) == 0 && file.ViewDirectory() != "" {
		return fromView(ctx, file, kind, claimer)
	}
	if len(paths) == 0 {
		return Inventory{}, nil, errors.New("model artifact: GGUF has no physical source paths")
	}
	components := make([]artifact.Component, 0, len(paths))
	descriptors := make([]artifact.Descriptor, 0, len(paths))
	locations := make([]artifact.Location, 0, len(paths)+1)
	sharded := len(paths) > tensor.SingletonExtent
	role := artifact.ComponentWeights
	if sharded {
		role = artifact.ComponentWeightsShard
	}
	shards := file.Shards()
	var claims []artifact.ID
	anyClaimed := false
	for index, path := range paths {
		descriptor, absolute, claimed, err := describeShard(ctx, path, shards[index].Size, claimer)
		if err != nil {
			return Inventory{}, nil, fmt.Errorf("model artifact: GGUF component %d: %w", index, err)
		}
		anyClaimed = anyClaimed || claimed
		claims = append(claims, descriptor.ID)
		name := "weights"
		if sharded {
			name = indexedName("weights", index)
		}
		components = append(components, artifact.Component{
			Role: role, Ordinal: uint32(index), Name: name, Artifact: descriptor.ID,
		})
		descriptors = append(descriptors, descriptor)
		locations = append(locations, artifact.Location{Artifact: descriptor.ID, Kind: artifact.LocationFile, Value: absolute})
	}
	manifest, err := artifact.NewManifest(kind, components)
	if err != nil {
		return Inventory{}, nil, err
	}
	root := filepath.Dir(locations[0].Value)
	for _, location := range locations[1:] {
		if filepath.Dir(location.Value) != root {
			return Inventory{}, nil, errors.New("model artifact: GGUF shards span directories")
		}
	}
	manifestLocation, err := artifact.CanonicalLocalLocation(manifest.ID, artifact.LocationDirectory, root)
	if err != nil {
		return Inventory{}, nil, err
	}
	locations = append(locations, manifestLocation)
	tensors, err := NewGGUFTensorInventory(manifest.ID, file)
	if err != nil {
		return Inventory{}, nil, err
	}
	if !anyClaimed {
		claims = nil
	}
	return Inventory{Manifest: manifest, TensorInventory: tensors, Components: descriptors, Locations: locations}, claims, nil
}

// fromView is FromGGUFClaimed for a view (gguf.View), a model served from the
// files it was converted from: one component, the image the view serves,
// identified as a written conversion's bytes are and located at the directory
// it reads from, which locates the manifest too. A claimer's identity for the
// directory, of the image's size, is a claim as a shard's is. The image's hash
// stops between reads once ctx ends.
func fromView(ctx context.Context, file *gguf.File, kind artifact.Kind, claimer Claimer) (Inventory, []artifact.ID, error) {
	directory := file.ViewDirectory()
	size := file.Shards()[0].Size
	descriptor := artifact.Descriptor{Size: size, MediaType: ggufMediaType}
	var claims []artifact.ID
	if claimer != nil {
		if id, remembered, ok := claimer(directory); ok && remembered == size && id.Kind() == artifact.KindTensorSet {
			descriptor.ID, claims = id, []artifact.ID{id}
		}
	}
	if claims == nil {
		id, err := identifyView(ctx, file)
		if err != nil {
			return Inventory{}, nil, err
		}
		descriptor.ID = id
	}
	manifest, err := artifact.NewManifest(kind, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: descriptor.ID}})
	if err != nil {
		return Inventory{}, nil, err
	}
	var locations []artifact.Location
	for _, id := range []artifact.ID{descriptor.ID, manifest.ID} {
		location, err := artifact.CanonicalLocalLocation(id, artifact.LocationDirectory, directory)
		if err != nil {
			return Inventory{}, nil, err
		}
		locations = append(locations, location)
	}
	tensors, err := NewGGUFTensorInventory(manifest.ID, file)
	if err != nil {
		return Inventory{}, nil, err
	}
	return Inventory{Manifest: manifest, TensorInventory: tensors, Components: []artifact.Descriptor{descriptor}, Locations: locations}, claims, nil
}

// identifyView is the identity of the image a view serves, as a component of
// a model, hashed with cancellation between reads.
func identifyView(ctx context.Context, file *gguf.File) (artifact.ID, error) {
	shard := file.Shards()[0]
	id, _, err := artifact.Identify(artifact.KindTensorSet, inventoryReader{ctx: ctx, reader: io.NewSectionReader(shard.Source, 0, int64(shard.Size))})
	return id, err
}

// VerifyClaims proves claimed shard identities the way FromGGUFContext would have
// found them: by hashing each file, or a view's image. It is the whole-file
// pass a claim is spared when a load hashes the bytes it uploads.
func VerifyClaims(ctx context.Context, file *gguf.File, claims []artifact.ID) error {
	if file.ViewDirectory() != "" && len(file.SourcePaths()) == 0 {
		id, err := identifyView(ctx, file)
		if err != nil {
			return err
		}
		if len(claims) != 1 || id != claims[0] {
			return fmt.Errorf("%w: %s is %s, claimed %v", artifact.ErrContentMismatch, file.ViewDirectory(), id, claims)
		}
		return nil
	}
	paths := file.SourcePaths()
	if len(paths) != len(claims) {
		return fmt.Errorf("model artifact: %d claimed identities for %d shards", len(claims), len(paths))
	}
	for index, path := range paths {
		descriptor, _, err := identifyFileContext(ctx, path, claims[index].Kind(), ggufMediaType, nil)
		if err != nil {
			return fmt.Errorf("model artifact: GGUF component %d: %w", index, err)
		}
		if descriptor.ID != claims[index] {
			return fmt.Errorf("%w: %s is %s, claimed %s", artifact.ErrContentMismatch, path, descriptor.ID, claims[index])
		}
	}
	return nil
}

func tensorBearingKind(kind artifact.Kind) bool {
	return kind == artifact.KindModel || kind == artifact.KindProjector || kind == artifact.KindDraft
}

// FromHFRepository: inventory from an already-validated Safetensors repository
func FromHFRepository(repository *hfrepo.Repository) (Inventory, error) {
	return fromHFRepository(context.Background(), repository, nil)
}

func fromHFRepository(ctx context.Context, repository *hfrepo.Repository, identify Identifier) (Inventory, error) {
	if repository == nil || repository.Tensors == nil || repository.Directory == "" {
		return Inventory{}, errors.New("model artifact: incomplete Hugging Face repository")
	}
	type fileSpec struct {
		path      string
		name      string
		role      artifact.ComponentRole
		kind      artifact.Kind
		mediaType string
	}
	specs := []fileSpec{{
		path: filepath.Join(repository.Directory, "config.json"), name: "config",
		role: artifact.ComponentConfig, kind: artifact.KindFile, mediaType: jsonMediaType,
	}}
	indexPath := filepath.Join(repository.Directory, "model.safetensors.index.json")
	if info, err := os.Stat(readnotes.Path(indexPath)); err == nil && !info.IsDir() {
		specs = append(specs, fileSpec{
			path: indexPath, name: "shard-index", role: artifact.ComponentShardIndex,
			kind: artifact.KindFile, mediaType: jsonMediaType,
		})
	} else if err != nil && !errors.Is(err, os.ErrNotExist) {
		return Inventory{}, fmt.Errorf("model artifact: inspect shard index: %w", err)
	}
	shards := repository.Tensors.Shards()
	sharded := len(shards) > tensor.SingletonExtent
	weightRole := artifact.ComponentWeights
	if sharded {
		weightRole = artifact.ComponentWeightsShard
	}
	for index, name := range shards {
		logicalName := "weights"
		if sharded {
			logicalName = indexedName("weights", index)
		}
		specs = append(specs, fileSpec{
			path: filepath.Join(repository.Directory, name), name: logicalName,
			role: weightRole, kind: artifact.KindTensorSet, mediaType: safetensorsMediaType,
		})
	}
	for _, name := range repository.Companions {
		role, kind, mediaType := companionContract(name)
		specs = append(specs, fileSpec{
			path: filepath.Join(repository.Directory, name), name: name,
			role: role, kind: kind, mediaType: mediaType,
		})
	}
	roleOrdinals := map[artifact.ComponentRole]uint32{}
	components := make([]artifact.Component, 0, len(specs))
	descriptors := make([]artifact.Descriptor, 0, len(specs))
	locations := make([]artifact.Location, 0, len(specs)+1)
	for _, spec := range specs {
		descriptor, absolute, err := identifyFileContext(ctx, spec.path, spec.kind, spec.mediaType, identify)
		if err != nil {
			return Inventory{}, fmt.Errorf("model artifact: component %s: %w", spec.name, err)
		}
		ordinal := roleOrdinals[spec.role]
		roleOrdinals[spec.role]++
		components = append(components, artifact.Component{
			Role: spec.role, Ordinal: ordinal, Name: spec.name, Artifact: descriptor.ID,
		})
		descriptors = append(descriptors, descriptor)
		locations = append(locations, artifact.Location{Artifact: descriptor.ID, Kind: artifact.LocationFile, Value: absolute})
	}
	manifest, err := artifact.NewManifest(artifact.KindModel, components)
	if err != nil {
		return Inventory{}, err
	}
	manifestLocation, err := artifact.CanonicalLocalLocation(manifest.ID, artifact.LocationDirectory, repository.Directory)
	if err != nil {
		return Inventory{}, err
	}
	locations = append(locations, manifestLocation)
	tensors, err := NewSafetensorsTensorInventory(manifest.ID, repository.Tensors)
	if err != nil {
		return Inventory{}, err
	}
	return Inventory{Manifest: manifest, TensorInventory: tensors, Components: descriptors, Locations: locations}, nil
}

func identifyFile(path string, kind artifact.Kind, mediaType string) (artifact.Descriptor, string, error) {
	return identifyFileContext(context.Background(), path, kind, mediaType, nil)
}

// Identifier is the identity of kind of the regular file at an absolute path, and its size: its bytes read whole
// (ReadIdentity), or the identity a stat-validated memo of them remembers (discovery.Memo.Identify), so unchanged
// weights are read once and not at every inventory of them. A nil Identifier reads every file whole.
type Identifier func(ctx context.Context, path string, kind artifact.Kind) (artifact.ID, uint64, error)

type inventoryReader struct {
	ctx    context.Context
	reader io.Reader
}

// Read refuses cancelled inventory work before reading more source bytes.
func (r inventoryReader) Read(data []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	return r.reader.Read(data)
}

// ReadIdentity is the identity of kind of the regular file at path, its bytes read whole with cancellation between
// reads, and the stat it held while they were read: a directory is none, and bytes whose size or modification time
// changed while they were read are none.
func ReadIdentity(ctx context.Context, path string, kind artifact.Kind) (artifact.ID, os.FileInfo, error) {
	if err := ctx.Err(); err != nil {
		return artifact.ID{}, nil, err
	}
	before, err := os.Stat(readnotes.Path(path))
	if err != nil {
		return artifact.ID{}, nil, err
	}
	if before.IsDir() {
		return artifact.ID{}, nil, errors.New("component is a directory")
	}
	file, err := os.Open(path)
	if err != nil {
		return artifact.ID{}, nil, err
	}
	id, size, hashErr := artifact.Identify(kind, inventoryReader{ctx: ctx, reader: file})
	if err := errors.Join(hashErr, file.Close()); err != nil {
		return artifact.ID{}, nil, err
	}
	after, err := os.Stat(path)
	if err != nil {
		return artifact.ID{}, nil, err
	}
	if !fsatomic.SameFileVersion(before, after) || size != uint64(after.Size()) {
		return artifact.ID{}, nil, errors.New("component changed while hashing")
	}
	return id, after, nil
}

// readWhole is the Identifier that remembers nothing: every file read whole (ReadIdentity).
func readWhole(ctx context.Context, path string, kind artifact.Kind) (artifact.ID, uint64, error) {
	id, info, err := ReadIdentity(ctx, path, kind)
	if err != nil {
		return artifact.ID{}, 0, err
	}
	return id, uint64(info.Size()), nil
}

// identifyFileContext describes the file at path, canonical, as identify names it (Identifier), its bytes read whole
// where identify is nil.
func identifyFileContext(ctx context.Context, path string, kind artifact.Kind, mediaType string, identify Identifier) (artifact.Descriptor, string, error) {
	if err := ctx.Err(); err != nil {
		return artifact.Descriptor{}, "", err
	}
	absolute, err := pathidentity.Canonical(path)
	if err != nil {
		return artifact.Descriptor{}, "", err
	}
	if identify == nil {
		identify = readWhole
	}
	id, size, err := identify(ctx, absolute, kind)
	if err != nil {
		return artifact.Descriptor{}, "", err
	}
	return artifact.Descriptor{ID: id, Size: size, MediaType: mediaType}, absolute, nil
}

func companionContract(name string) (artifact.ComponentRole, artifact.Kind, string) {
	switch name {
	case "chat_template.jinja":
		return artifact.ComponentChatTemplate, artifact.KindFile, textMediaType
	case "generation_config.json":
		return artifact.ComponentGenerationConfig, artifact.KindFile, jsonMediaType
	case "merges.txt":
		return artifact.ComponentMerges, artifact.KindTokenizer, textMediaType
	case "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json":
		return artifact.ComponentPreprocessor, artifact.KindFile, jsonMediaType
	case "vocab.json":
		return artifact.ComponentVocabulary, artifact.KindTokenizer, jsonMediaType
	case "added_tokens.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json":
		return artifact.ComponentTokenizer, artifact.KindTokenizer, jsonMediaType
	case "spiece.model", "tokenizer.model":
		return artifact.ComponentTokenizer, artifact.KindTokenizer, binaryMediaType
	default:
		return artifact.ComponentCompanion, artifact.KindFile, binaryMediaType
	}
}

func indexedName(prefix string, index int) string {
	return fmt.Sprintf("%s/%0*d", prefix, componentDigits, index+1)
}
