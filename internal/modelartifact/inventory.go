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
	// Claims name the files of a GGUF in shard order, or the directory it is viewed from.
	Claims []SourceClaim
}

// SourceClaim is the identity and size of the file or directory view at an absolute path, while it stands at the
// version (ModelVersion) it was named under.
type SourceClaim struct {
	Path, Version string
	ID            artifact.ID
	Size          uint64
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
// An optional claimer supplies the identities of files it knows.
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
// the size it had, without reading the file, while the file's version is the
// one that was hashed (ModelVersion).
type Claimer func(path string) (artifact.ID, uint64, bool)

// Claim is a Claimer over the inventory. A file whose version cannot be read
// is not claimed, and the read of its bytes that follows says why.
func (i Inventory) Claim(path string) (artifact.ID, uint64, bool) {
	for _, claim := range i.Claims {
		if claim.Path != path {
			continue
		}
		version, err := ModelVersion(path)
		return claim.ID, claim.Size, err == nil && version == claim.Version
	}
	return artifact.ID{}, 0, false
}

// claimSource names the source at path, of the size the parsed file has: as
// the claimer does where it knows it, and by hashing it (identify) otherwise.
func claimSource(path string, size uint64, claimer Claimer, identify func() (artifact.ID, error)) (claim SourceClaim, hashed bool, err error) {
	claim = SourceClaim{Path: path, Size: size}
	if claim.Version, err = ModelVersion(path); err != nil {
		return claim, false, err
	}
	if claimer != nil {
		if id, remembered, ok := claimer(path); ok && remembered == size && id.Kind() == artifact.KindTensorSet {
			claim.ID = id
			return claim, false, nil
		}
	}
	claim.ID, err = identify()
	return claim, true, err
}

// FromGGUFClaimed is FromGGUFContext where a shard the claimer knows is not
// read; hashed says that a shard it does not know was.
func FromGGUFClaimed(file *gguf.File, kind artifact.Kind, claimer Claimer) (inventory Inventory, hashed bool, err error) {
	return FromGGUFClaimedContext(context.Background(), file, kind, claimer)
}

// FromGGUFClaimedContext is FromGGUFClaimed with cancellation between hash reads.
func FromGGUFClaimedContext(ctx context.Context, file *gguf.File, kind artifact.Kind, claimer Claimer) (inventory Inventory, hashed bool, err error) {
	if file == nil {
		return Inventory{}, false, errors.New("model artifact: nil GGUF")
	}
	if !tensorBearingKind(kind) {
		return Inventory{}, false, errors.New("model artifact: GGUF logical kind must be model or projector")
	}
	paths := file.SourcePaths()
	if len(paths) == 0 && file.ViewDirectory() != "" {
		return fromView(ctx, file, kind, claimer)
	}
	if len(paths) == 0 {
		return Inventory{}, false, errors.New("model artifact: GGUF has no physical source paths")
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
	claims := make([]SourceClaim, 0, len(paths))
	for index, path := range paths {
		absolute, err := pathidentity.Canonical(path)
		if err != nil {
			return Inventory{}, false, fmt.Errorf("model artifact: GGUF component %d: %w", index, err)
		}
		claim, read, err := claimSource(absolute, shards[index].Size, claimer, func() (artifact.ID, error) { return identifyShard(ctx, absolute) })
		if err != nil {
			return Inventory{}, false, fmt.Errorf("model artifact: GGUF component %d: %w", index, err)
		}
		claims, hashed = append(claims, claim), hashed || read
		descriptor := artifact.Descriptor{ID: claim.ID, Size: claim.Size, MediaType: ggufMediaType}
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
		return Inventory{}, false, err
	}
	root := filepath.Dir(locations[0].Value)
	for _, location := range locations[1:] {
		if filepath.Dir(location.Value) != root {
			return Inventory{}, false, errors.New("model artifact: GGUF shards span directories")
		}
	}
	manifestLocation, err := artifact.CanonicalLocalLocation(manifest.ID, artifact.LocationDirectory, root)
	if err != nil {
		return Inventory{}, false, err
	}
	locations = append(locations, manifestLocation)
	tensors, err := NewGGUFTensorInventory(manifest.ID, file)
	if err != nil {
		return Inventory{}, false, err
	}
	return Inventory{Manifest: manifest, TensorInventory: tensors, Components: descriptors, Locations: locations, Claims: claims}, hashed, nil
}

// fromView is FromGGUFClaimed for a view (gguf.View), a model served from the
// files it was converted from: one component, the image the view serves,
// identified as a written conversion's bytes are and located at the directory
// it reads from, which locates the manifest too. A claimer's identity for the
// directory, of the image's size, names it unread, as a shard's does. The
// image's hash stops between reads once ctx ends.
func fromView(ctx context.Context, file *gguf.File, kind artifact.Kind, claimer Claimer) (Inventory, bool, error) {
	directory := file.ViewDirectory()
	size := file.Shards()[0].Size
	claim, hashed, err := claimSource(directory, size, claimer, func() (artifact.ID, error) { return identifyView(ctx, file) })
	if err != nil {
		return Inventory{}, false, err
	}
	descriptor := artifact.Descriptor{ID: claim.ID, Size: size, MediaType: ggufMediaType}
	manifest, err := artifact.NewManifest(kind, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: descriptor.ID}})
	if err != nil {
		return Inventory{}, false, err
	}
	var locations []artifact.Location
	for _, id := range []artifact.ID{descriptor.ID, manifest.ID} {
		location, err := artifact.CanonicalLocalLocation(id, artifact.LocationDirectory, directory)
		if err != nil {
			return Inventory{}, false, err
		}
		locations = append(locations, location)
	}
	tensors, err := NewGGUFTensorInventory(manifest.ID, file)
	if err != nil {
		return Inventory{}, false, err
	}
	return Inventory{Manifest: manifest, TensorInventory: tensors, Components: []artifact.Descriptor{descriptor}, Locations: locations,
		Claims: []SourceClaim{claim}}, hashed, nil
}

// identifyView is the identity of the image a view serves, as a component of
// a model, hashed with cancellation between reads.
func identifyView(ctx context.Context, file *gguf.File) (artifact.ID, error) {
	shard := file.Shards()[0]
	id, _, err := artifact.Identify(artifact.KindTensorSet, inventoryReader{ctx: ctx, reader: io.NewSectionReader(shard.Source, 0, int64(shard.Size))})
	return id, err
}

// identifyShard is the identity of the GGUF file at path, hashed with
// cancellation between reads.
func identifyShard(ctx context.Context, path string) (artifact.ID, error) {
	descriptor, _, err := identifyFileContext(ctx, path, artifact.KindTensorSet, ggufMediaType, nil)
	return descriptor.ID, err
}

// VerifyClaims hashes each source of file that no longer stands at the version
// it was named under, as one another process links to does not, and refuses a
// source that holds other bytes: what was read of it may be neither model's.
func VerifyClaims(ctx context.Context, file *gguf.File, claims []SourceClaim) error {
	for _, claim := range claims {
		version, err := ModelVersion(claim.Path)
		if err != nil {
			return err
		}
		if version == claim.Version {
			continue
		}
		id := artifact.ID{}
		if file.ViewDirectory() != "" {
			id, err = identifyView(ctx, file)
		} else {
			id, err = identifyShard(ctx, claim.Path)
		}
		if err != nil {
			return err
		}
		if id != claim.ID {
			return fmt.Errorf("%w: %s holds %s, and was named %s", artifact.ErrContentMismatch, claim.Path, id, claim.ID)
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
