package dataset

import (
	"cmp"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
)

// modalityByExtension maps file formats to their modality class; a
// format outside the table reports unknown rather than a
// guess. Format knowledge is generic -- no dataset names appear here.
var modalityByExtension = map[string]string{
	".mp4": "video", ".webm": "video", ".mov": "video", ".mkv": "video",
	".jpg": "image", ".jpeg": "image", ".png": "image", ".gif": "image",
	".wav": "audio", ".mp3": "audio", ".flac": "audio", ".ogg": "audio",
	".json": "structured", ".jsonl": "structured", ".csv": "structured", ".parquet": "structured",
	".txt": "text", ".md": "text",
}

// RegisteredDataset reports one completed registration.
type RegisteredDataset struct {
	Commit  artifact.CommitID `json:"commit"`
	Dataset artifact.ID       `json:"dataset"`
	Catalog artifact.ID       `json:"catalog"`
	Files   uint64            `json:"files"`
	Bytes   uint64            `json:"bytes"`
	Changed bool              `json:"changed"`
}

// RegisterDirectoryDatasetAs compiles one on-disk directory into store
// authority: a file inventory, a version document, a location fact,
// and an updated active catalog carrying the new entry beside every
// existing one, with the declared primary modality; an empty declaration
// derives the primary from the modality set: the sole class, or "mixed".
// Registration is idempotent -- re-registering an unchanged directory
// leaves the store untouched -- and supersession is explicit: a changed
// directory re-registers under the same name with compare-and-set aliases.
func RegisterDirectoryDatasetAs(
	ctx context.Context,
	repository artifact.Repository,
	name, root, declaredModality string,
) (RegisteredDataset, error) {
	if ctx == nil || repository == nil {
		return RegisteredDataset{}, errors.New("dataset: nil register context or repository")
	}
	if strings.TrimSpace(name) == "" {
		return RegisteredDataset{}, errors.New("dataset: register requires a dataset name")
	}
	absolute, err := filepath.Abs(root)
	if err != nil {
		return RegisteredDataset{}, err
	}
	inventory, formats, totalBytes, err := directoryInventory(absolute)
	if err != nil {
		return RegisteredDataset{}, err
	}
	return registerInventory(ctx, repository, name, absolute, inventory, formats, totalBytes, declaredModality)
}

// VerifiedDirectory returns only an active registration whose entire
// inventory still matches the files on disk.
func VerifiedDirectory(ctx context.Context, reader artifact.Reader, name string, expected artifact.ID) (string, error) {
	catalog, ok, err := ResolveCatalog(ctx, reader)
	if err != nil || !ok {
		return "", errors.Join(err, errors.New("dataset: missing catalog"))
	}
	for _, entry := range catalog.Catalog {
		if entry.Name != name || entry.Dataset != expected {
			continue
		}
		inv, status, detail := validateCatalogEntry(ctx, reader, entry)
		if status != CatalogEntryPublished {
			return "", fmt.Errorf("dataset: invalid inventory: %s", detail)
		}
		path, err := artifact.AvailablePath(ctx, reader, expected, artifact.LocationDirectory)
		if err != nil {
			return "", err
		}
		var audit SourceAudit
		if err := audit.inspectFiles(ctx, CatalogCoverageEntry{Entry: entry, Available: true, Location: path}, inv, false, nil); err != nil {
			return "", err
		}
		if !audit.Files.matches(entry) {
			return "", fmt.Errorf("dataset: %s inventory differs: %+v", name, audit.Files)
		}
		return path, nil
	}
	return "", errors.New("dataset: registered version changed")
}

// PinDirectory binds a legacy catalog entry to the bytes now present,
// only if every file still matches its recorded metadata. Preserve the
// source, modality and file attributes when upgrading the inventory.
func PinDirectory(ctx context.Context, store artifact.Repository, name string, expected artifact.ID) (artifact.ID, error) {
	head, _ := store.Head()
	catalog, ok, err := ResolveCatalog(ctx, store)
	if err != nil || !ok {
		return artifact.ID{}, errors.Join(err, errors.New("dataset: missing catalog"))
	}
	i := slices.IndexFunc(catalog.Catalog, func(e CatalogEntry) bool { return e.Name == name })
	if i < 0 || catalog.Catalog[i].Dataset != expected {
		return artifact.ID{}, errors.New("dataset: registered version changed")
	}
	entry := catalog.Catalog[i]
	target, found, err := store.ResolveAlias(ctx, registeredAlias(name))
	if err != nil || !found || target != expected {
		return artifact.ID{}, errors.Join(err, errors.New("dataset: registration differs from catalog"))
	}
	locations, err := store.Locations(ctx, expected)
	if err != nil {
		return artifact.ID{}, err
	}
	if len(locations) != 1 || locations[0].Kind != artifact.LocationDirectory {
		return artifact.ID{}, errors.New("dataset: pinning requires one registered directory")
	}
	root := locations[0].Value
	inventory, status, detail := validateCatalogEntry(ctx, store, entry)
	if status != CatalogEntryPublished {
		return artifact.ID{}, fmt.Errorf("dataset: invalid inventory: %s", detail)
	}
	current, _, _, err := walkDirectoryInventory(root)
	if err != nil {
		return artifact.ID{}, err
	}
	if len(current) != len(inventory.Files) {
		return artifact.ID{}, errors.New("dataset: directory membership changed")
	}
	for i, file := range inventory.Files {
		live := current[i]
		if live.Path != file.Path || live.Bytes != file.Bytes || file.Digest != "" && file.Digest != live.Digest {
			return artifact.ID{}, fmt.Errorf("dataset: %s changed", file.Path)
		}
		if file.Digest == "" {
			info, err := os.Stat(dataroot.ReadPath(filepath.Join(root, file.Path)))
			if err != nil {
				return artifact.ID{}, err
			}
			if file.ModifiedUnix == 0 || file.ModifiedUnix != info.ModTime().Unix() {
				return artifact.ID{}, fmt.Errorf("dataset: %s modification time differs", file.Path)
			}
			inventory.Files[i].ModifiedUnix = 0
			inventory.Files[i].Digest = live.Digest
		}
	}
	pinned, err := NewInventory(inventory.Files)
	if err != nil {
		return artifact.ID{}, err
	}
	if pinned.ID == entry.Inventory {
		return expected, nil
	}
	version, err := NewVersion([]Asset{{Name: InventoryAssetName, Artifact: pinned.ID, Records: entry.Files}})
	if err != nil {
		return artifact.ID{}, err
	}
	entry.Inventory, entry.Dataset = pinned.ID, version.ID
	catalog.Catalog[i] = entry
	updated, err := NewCatalog(catalog.Catalog)
	if err != nil {
		return artifact.ID{}, err
	}
	batch, _, err := registerBatch(ctx, store, name, root, pinned, version, updated)
	if err != nil {
		return artifact.ID{}, err
	}
	batch.ExpectedHead = &head
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		return artifact.ID{}, err
	}
	return version.ID, nil
}

// directoryInventory inventories the files under directory (walkDirectoryInventory) and refuses a directory that
// holds none.
func directoryInventory(directory string) (Inventory, []string, uint64, error) {
	files, formats, totalBytes, err := walkDirectoryInventory(directory)
	if err != nil {
		return Inventory{}, nil, 0, err
	}
	if len(files) == 0 {
		return Inventory{}, nil, 0, fmt.Errorf("dataset: %q holds no files to register", directory)
	}
	inventory, err := NewInventory(files)
	return inventory, formats, totalBytes, err
}

// registerInventory registers the inventory of the files under directory as the version name resolves to, with the
// declared primary modality (empty derives it from the modality set).
func registerInventory(
	ctx context.Context,
	repository artifact.Repository,
	name, directory string,
	inventory Inventory,
	formats []string,
	totalBytes uint64,
	declaredModality string,
) (RegisteredDataset, error) {
	version, entry, err := directoryEntry(name, inventory, formats, totalBytes, declaredModality)
	if err != nil {
		return RegisteredDataset{}, err
	}
	catalog, err := replacedCatalog(ctx, repository, entry)
	if err != nil {
		return RegisteredDataset{}, err
	}
	batch, changed, err := registerBatch(ctx, repository, name, directory, inventory, version, catalog)
	if err != nil {
		return RegisteredDataset{}, err
	}
	result := RegisteredDataset{
		Dataset: version.ID, Catalog: catalog.ID,
		Files: entry.Files, Bytes: totalBytes, Changed: changed,
	}
	if !changed {
		result.Commit, _ = repository.Head()
		return result, nil
	}
	commit, err := artifact.CommitBatch(ctx, repository, batch)
	if err != nil {
		return RegisteredDataset{}, err
	}
	result.Commit = commit
	return result, nil
}

// directoryEntry compiles the same version and catalog facts for registration and read-only previews.
func directoryEntry(name string, inventory Inventory, formats []string, totalBytes uint64, declaredModality string) (Document, CatalogEntry, error) {
	files := inventory.Files
	version, err := NewVersion([]Asset{{Name: "inventory", Artifact: inventory.ID, Records: uint64(len(files))}})
	if err != nil {
		return Document{}, CatalogEntry{}, err
	}
	modalities := modalitySet(files)
	primary, err := primaryModality(strings.TrimSpace(declaredModality), modalities)
	if err != nil {
		return Document{}, CatalogEntry{}, err
	}
	entry := CatalogEntry{
		Name: name, Dataset: version.ID, Inventory: inventory.ID,
		StorageKind: "directory", Source: "local",
		Modality: primary, Modalities: modalities, Formats: formats,
		Files: uint64(len(files)), Bytes: totalBytes,
	}
	return version, entry, nil
}

// walkDirectoryInventory inventories every file under root, by its path beneath it, its modality, format, size and
// digest, its checkout's administration left out (dataroot.WalkData): .git and .cache are no files of the dataset, and
// registered as its own they had made a fetch another version of it (SQA-752).
func walkDirectoryInventory(root string) ([]InventoryFile, []string, uint64, error) {
	var files []InventoryFile
	formats := map[string]bool{}
	var total uint64
	err := dataroot.WalkData(dataroot.ReadPath(root), func(path string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() {
			return err
		}
		info, err := entry.Info()
		if err != nil {
			return err
		}
		relative, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		extension := strings.ToLower(filepath.Ext(entry.Name()))
		modality, known := modalityByExtension[extension]
		if !known {
			modality = legacyUnknownFact
		}
		format := strings.TrimPrefix(extension, ".")
		format = cmp.Or(format, legacyUnknownFact)
		digest, err := HashFile(path)
		if err != nil {
			return err
		}
		formats[format] = true
		total += uint64(info.Size())
		files = append(files, InventoryFile{
			Path: filepath.ToSlash(relative), OriginalName: entry.Name(), Extension: extension,
			Modality: modality, Format: format, Bytes: uint64(info.Size()),
			Digest: digest, Structured: modality == "structured",
		})
		return nil
	})
	if err != nil {
		return nil, nil, 0, err
	}
	slices.SortFunc(files, func(left, right InventoryFile) int { return strings.Compare(left.Path, right.Path) })
	names := slices.Sorted(maps.Keys(formats))
	switch {
	case names == nil:
		names = []string{}
	}
	return files, names, total, nil
}

// fileDigest streams the file's bytes through sha256 so dataset
// identity binds to content, bounded by the file, never the whole
// directory in memory.
// modalitySet returns the distinct modalities present in the corpus,
// sorted. It is the exact description of a mixed dataset -- every
// class that appears, none discarded by a volume heuristic.
func modalitySet(files []InventoryFile) []string {
	present := map[string]bool{}
	for _, file := range files {
		present[file.Modality] = true
	}
	set := slices.Sorted(maps.Keys(present))
	switch {
	case set == nil:
		set = []string{}
	}
	return set
}

// primaryModality resolves the entry's single primary class: an
// explicit declaration when one is given (and actually present), the
// sole modality when the set has one, or "mixed" -- never a guess at
// which of several a dataset is "really" for.
func primaryModality(declared string, set []string) (string, error) {
	if declared != "" {
		if !slices.Contains(set, declared) {
			return "", fmt.Errorf("dataset: declared modality %q is absent from the corpus %v", declared, set)
		}
		return declared, nil
	}
	switch len(set) {
	case 0:
		return legacyUnknownFact, nil
	case 1:
		return set[0], nil
	default:
		return MixedModality, nil
	}
}

// replacedCatalog returns the active catalog with the entry replacing
// any same-named predecessor, or appended when the name is new.
func replacedCatalog(ctx context.Context, reader artifact.Reader, entry CatalogEntry) (Document, error) {
	current, found, err := ResolveCatalog(ctx, reader)
	if err != nil {
		return Document{}, err
	}
	var entries []CatalogEntry
	if found {
		entries = slices.Clone(current.Catalog)
	}
	replaced := false
	for index := range entries {
		if entries[index].Name == entry.Name {
			entries[index], replaced = entry, true
			break
		}
	}
	if !replaced {
		entries = append(entries, entry)
	}
	return NewCatalog(entries)
}

func registerBatch(
	ctx context.Context,
	repository artifact.Repository,
	name, root string,
	inventory Inventory,
	version, catalog Document,
) (artifact.Batch, bool, error) {
	batch := artifact.Batch{}
	inventoryContent, err := inventoryCodec().Content(inventory)
	if err != nil {
		return artifact.Batch{}, false, err
	}
	versionContent, err := version.Content()
	if err != nil {
		return artifact.Batch{}, false, err
	}
	catalogContent, err := catalog.Content()
	if err != nil {
		return artifact.Batch{}, false, err
	}
	batch.Contents = append(batch.Contents, inventoryContent, versionContent, catalogContent)
	batch.Lineage = append(batch.Lineage, version.Lineage()...)
	batch.Lineage = append(batch.Lineage, catalog.Lineage()...)
	location, err := artifact.CanonicalManagedFor(repository, version.ID, artifact.LocationDirectory, root)
	if err != nil {
		return artifact.Batch{}, false, err
	}
	batch.Locations = append(batch.Locations, artifact.LocationEvent{Location: location, Action: artifact.LocationAdd})
	digest := sha256.New()
	changed := false
	for _, binding := range []struct {
		alias  string
		target artifact.ID
	}{
		{registeredAlias(name), version.ID},
		{CatalogAlias, catalog.ID},
	} {
		aliasBinding, moved, err := artifact.MoveAlias(ctx, repository, binding.alias, binding.target)
		if err != nil {
			return artifact.Batch{}, false, err
		}
		fmt.Fprintf(digest, "%s\x00%s\x00", binding.alias, binding.target)
		if !moved {
			continue
		}
		changed = true
		if aliasBinding.Previous != nil {
			fmt.Fprintf(digest, "previous=%s\x00", *aliasBinding.Previous)
		}
		batch.Aliases = append(batch.Aliases, aliasBinding)
	}
	if err := ensureRegisteredLocation(ctx, repository, version.ID, location, root, &changed); err != nil {
		return artifact.Batch{}, false, err
	}
	batch.Key = fmt.Sprintf("dataset/register/%s/%x", name, digest.Sum(nil))
	return batch, changed, nil
}

// ensureRegisteredLocation keeps registration idempotent while letting
// a re-registration record a location the store has not seen yet.
func ensureRegisteredLocation(
	ctx context.Context,
	reader artifact.Reader,
	dataset artifact.ID,
	location artifact.Location,
	localRoot string,
	changed *bool,
) error {
	if *changed {
		return nil
	}
	recorded, err := reader.Locations(ctx, dataset)
	if err != nil {
		// The dataset document may not exist yet on first registration.
		if _, statErr := os.Stat(dataroot.ReadPath(localRoot)); statErr != nil {
			return statErr
		}
		*changed = true
		return nil
	}
	comparable := location
	if provider, ok := reader.(artifact.DataRootProvider); ok {
		resolved, resolveErr := artifact.ResolveLocationsFor(provider.DataRoots(), []artifact.Location{location})
		if resolveErr != nil {
			return resolveErr
		}
		comparable = resolved[0]
	}
	if !slices.Contains(recorded, comparable) {
		*changed = true
	}
	return nil
}
