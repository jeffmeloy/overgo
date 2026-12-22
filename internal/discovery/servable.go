// Package discovery owns the servable predicate (floor component 9): a
// servable model is a model manifest with an ACTIVE inference recipe whose
// bytes are PRESENT at a recorded location. The smoke lane, the discovery
// query, and the evidence tier all consume this one predicate, so discovery
// cannot drift from recipe truth.
package discovery

import (
	"cmp"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/fsatomic"
	"overgo/internal/gguf"
	"overgo/internal/hfconvert"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/recipe"
	"overgo/internal/remoteprovider"
)

type Entry struct {
	Model    artifact.ID
	Recipe   artifact.ID
	Tier     recipe.EvidenceTier
	Location string
	Present  bool
	// State is the model's verification as the store records it.
	State modelrecipe.ModelState
	// Stale carries the activation defect when the active recipe cannot be
	// trusted. A stale entry is reported and never measured, and it runs when
	// asked: one broken activation must not blind discovery to every healthy
	// model.
	Stale string
	// Trained says a training run produced the model: it has its one measurement, and joins no denominator a person accepted.
	Trained bool
}

// CatalogBound is the listing bound of a reader of the whole servable catalog: the catalog is read whole and never
// sampled, so the bound only refuses a truncated read, and it stands far above the store's models (258 on 2026-10-31,
// past the 256 the long-form guard and the evaluator bounded it to, which refused every read).
const CatalogBound = 10_000

// Servable lists models with active inference recipes; presence is a stat of
// recorded locations (manifest first, then components; recorded-but-missing
// or unrecorded reports Present=false).
func Servable(ctx context.Context, store *overgodb.Store, limit int) ([]Entry, error) {
	return ServableWithMemo(ctx, store, limit, nil)
}

// ServableWithMemo is Servable over memo, a caller's own kept across its
// calls; given none, it runs over the store's memo and keeps it (Remembered).
// Exact model identities or locations filter metadata before any file hashing
// or active-recipe resolution. An empty selection retains full-catalog discovery.
func ServableWithMemo(ctx context.Context, store *overgodb.Store, limit int, memo *Memo, selectedInputs ...string) (entries []Entry, err error) {
	if memo != nil {
		return servable(ctx, store, limit, memo, selectedInputs...)
	}
	err = Remembered(ctx, store, func(memo *Memo) (err error) {
		entries, err = servable(ctx, store, limit, memo, selectedInputs...)
		return err
	})
	return entries, err
}

// servable lists the servable models over memo (ServableWithMemo).
func servable(ctx context.Context, store *overgodb.Store, limit int, memo *Memo, selectedInputs ...string) ([]Entry, error) {
	result, err := store.Query(ctx, overgodb.Query{
		Kind: artifact.KindModel, MaxResults: limit, Projection: overgodb.ProjectManifests,
	})
	if err != nil {
		return nil, err
	}
	if result.Truncated {
		return nil, fmt.Errorf("discovery: model catalog exceeds listing bound %d", limit)
	}
	var entries []Entry
	identities := map[string]fileIdentity{}
	for _, manifest := range result.Manifests {
		selected, err := matchesSelectedInput(ctx, store, manifest, selectedInputs)
		if err != nil {
			return nil, err
		}
		if !selected {
			continue
		}
		declared, err := modelrecipe.HasActiveRecipe(ctx, store, manifest.ID, recipe.TaskInference)
		if err != nil {
			return nil, err
		}
		if !declared {
			continue
		}
		location, present, err := presence(ctx, store, store.DataRoots(), manifest, identities, memo)
		if err != nil {
			return nil, err
		}
		if !present {
			continue
		}
		activation, state, err := modelrecipe.ReadModelState(ctx, store, manifest.ID, recipe.TaskInference)
		if err != nil {
			return nil, err
		}
		if state.Verification == modelrecipe.StateBroken {
			entries = append(entries, Entry{
				Model: manifest.ID, Location: location, Present: present, State: state,
				Stale: fmt.Sprintf("activation cannot be trusted: %s", state.Reason),
			})
			continue
		}
		if state.Verification == modelrecipe.StateNotVerified {
			continue
		}
		entry := Entry{
			Model: manifest.ID, Recipe: activation.Definition.ID, Tier: activation.Tier,
			Location: location, Present: present, State: state,
		}
		if entry.Trained, err = modelrecipe.IsTrained(ctx, store, manifest.ID, recipe.TaskInference); err != nil {
			return nil, err
		}
		// A measurement holds to the policy its recipe binds, so the listing
		// reports a recipe without one stale exactly as the capability catalog
		// does -- eval targets derived from this listing never include it.
		if _, err := modelrecipe.BoundRuntimePolicy(ctx, store, activation.Definition); err != nil {
			entry.Stale = fmt.Sprintf("not measured: %v (recipe policy <model> binds it)", err)
		}
		// A remote model lists with its provider's refusal: the key its
		// declaration names is absent from the environment.
		if provider, remote, err := remoteprovider.Resolve(ctx, store, manifest); err != nil {
			entry.Stale = fmt.Sprintf("not servable: %v", err)
		} else if refusal := remoteprovider.Refusal(provider); remote && refusal != "" {
			entry.Stale = "not servable: " + refusal
		}
		entries = append(entries, entry)
	}
	return entries, nil
}

func matchesSelectedInput(ctx context.Context, store artifact.Reader, manifest artifact.Manifest, selected []string) (bool, error) {
	if len(selected) == 0 {
		return true, nil
	}
	if slices.Contains(selected, manifest.ID.String()) {
		return true, nil
	}
	for _, component := range manifest.Components {
		locations, err := store.Locations(ctx, component.Artifact)
		if err != nil {
			return false, err
		}
		for _, location := range locations {
			// A model served from its own files is selected by its directory.
			if location.Kind != artifact.LocationFile && location.Kind != artifact.LocationDirectory {
				continue
			}
			for _, path := range selected {
				if strings.EqualFold(filepath.ToSlash(filepath.Clean(location.Value)), filepath.ToSlash(filepath.Clean(path))) {
					return true, nil
				}
			}
		}
	}
	return false, nil
}

type fileIdentity struct {
	id      artifact.ID
	size    uint64
	present bool
}

// presence requires recorded bytes, not a path that now names replacement bytes.
// When the manifest records directory locations of its own, component files
// residing inside those directories are preferred over identically-hashed files
// registered under sibling model directories.
//
// Bytes moved since they were recorded are looked for under roots' model roots (moved). A store that cannot say what
// it records, or bytes that cannot be read, are an error, never an absence.
func presence(
	ctx context.Context,
	store artifact.Reader,
	roots dataroot.Roots,
	manifest artifact.Manifest,
	identities map[string]fileIdentity,
	memo *Memo,
) (string, bool, error) {
	var manifestDirs []string
	ownLocations, err := store.Locations(ctx, manifest.ID)
	if err != nil {
		return "", false, err
	}
	for _, location := range ownLocations {
		if location.Kind == artifact.LocationDirectory && location.Value != "" {
			manifestDirs = append(manifestDirs, location.Value)
		}
	}
	search := &bytesSearch{identities: identities, memo: memo}
	held := search.holds
	recorded, servingLocation := "", ""
	for _, component := range manifest.Components {
		descriptor, ok, err := store.Artifact(ctx, component.Artifact)
		if err != nil {
			return "", false, err
		}
		if !ok {
			return recorded, false, nil
		}
		locations, err := store.Locations(ctx, component.Artifact)
		if err != nil {
			return "", false, err
		}
		found, componentRecorded := "", ""
		// A directory that serves the component's bytes is served from ahead of a file holding the same bytes: a model
		// is served from its own files, and a conversion whose image its directory's view is (Carbon-500M's, to the
		// byte) is the same model, its file a duplicate.
		for _, location := range locations {
			if location.Kind == artifact.LocationDirectory && held(location.Value, descriptor) {
				found = location.Value
				break
			}
		}
		// Prefer a component file located inside this manifest's own registered
		// directory ahead of identically-hashed copies in another model directory.
		if found == "" && len(manifestDirs) > 0 {
			for _, location := range locations {
				if location.Kind != artifact.LocationFile {
					continue
				}
				if !withinDirectories(location.Value, manifestDirs) {
					continue
				}
				componentRecorded = cmp.Or(componentRecorded, location.Value)
				if held(location.Value, descriptor) {
					found = location.Value
					break
				}
			}
		}
		for _, location := range locations {
			if found != "" {
				break
			}
			// A remote model's bytes live with its provider: the remote
			// location is its serving location and its presence.
			if location.Kind == artifact.LocationRemote {
				return location.Value, true, search.failed
			}
			if location.Kind != artifact.LocationFile {
				continue
			}
			componentRecorded = cmp.Or(componentRecorded, location.Value)
			if held(location.Value, descriptor) {
				found = location.Value
				break
			}
		}
		if search.failed != nil {
			return "", false, search.failed
		}
		recorded = cmp.Or(recorded, componentRecorded)
		if found == "" && componentRecorded != "" {
			if found, err = moved(componentRecorded, roots, descriptor, search); err != nil {
				return "", false, err
			}
		}
		// A component with no file names the directory recorded for it, which the
		// first pass found not serving its bytes.
		for _, location := range locations {
			if found == "" && componentRecorded == "" && location.Kind == artifact.LocationDirectory {
				recorded = cmp.Or(recorded, location.Value)
			}
		}
		if found == "" {
			return recorded, false, nil
		}
		servingLocation = cmp.Or(servingLocation, found)
	}
	if servingLocation != "" {
		return servingLocation, true, nil
	}
	if recorded != "" {
		return recorded, false, nil
	}
	for _, location := range ownLocations {
		if location.Kind == artifact.LocationDirectory {
			return location.Value, false, nil
		}
	}
	return "", false, nil
}

// bytesSearch looks for a component's bytes through the identities a listing read and the memo, and stops at its first
// reading that fails, kept in failed.
type bytesSearch struct {
	identities map[string]fileIdentity
	memo       *Memo
	failed     error
}

// holds says whether path holds descriptor's bytes (holds); once a reading has failed, none holds.
func (search *bytesSearch) holds(path string, descriptor artifact.Descriptor) bool {
	if search.failed != nil {
		return false
	}
	held, err := holds(path, descriptor, search.identities, search.memo)
	search.failed = err
	return held
}

// holds says whether path holds descriptor's bytes through any of the images it serves (directoryViews): a view the
// converter does not serve of it is none (errNoView), and a reading that fails is an error.
func holds(path string, descriptor artifact.Descriptor, identities map[string]fileIdentity, memo *Memo) (bool, error) {
	for _, view := range directoryViews {
		identity, err := identifyLocation(path, descriptor.ID.Kind(), view, identities, memo)
		if errors.Is(err, errNoView) {
			continue
		}
		if err != nil {
			return false, err
		}
		if identity.present && identity.id == descriptor.ID && identity.size == descriptor.Size {
			return true, nil
		}
	}
	return false, nil
}

// directoryView is one image a model directory serves as a GGUF, named for the memo.
type directoryView struct {
	name string
	open gguf.DirectoryOpener
}

// directoryViews are the images a model directory serves: its language model (hfconvert.OpenDirectory), and the
// projector its checkpoint carries, as convert-gemma4 -mmproj would write it (hfconvert.OpenProjectorDirectory). A
// location holds a component's bytes through any of them: read as the language model alone, gemma-4-12B-it's directory
// held no projector, and its active projection recipe was refused as having no bytes on disk (2026-12-09). A file has
// one image, whichever view asks.
var directoryViews = []directoryView{{"", hfconvert.OpenDirectory}, {"projector", hfconvert.OpenProjectorDirectory}}

// withinDirectories says path lies in one of dirs (pathidentity.Within): a directory a model was registered from on
// Windows (C:\Users\jeffm) holds none of its Linux files, and fails nothing.
func withinDirectories(path string, dirs []string) bool {
	return slices.ContainsFunc(dirs, func(dir string) bool { return pathidentity.Within(dir, path) })
}

// moved finds bytes whose recorded file is gone by their identity, under the model roots of the data root the store
// lies in (underModelRoots), so a model directory moved between roots keeps resolving; a candidate that cannot be read
// is an error.
func moved(recorded string, roots dataroot.Roots, descriptor artifact.Descriptor, search *bytesSearch) (string, error) {
	if _, held, err := pathidentity.Present(dataroot.ReadPath(recorded)); held || err != nil {
		return "", err
	}
	found := underModelRoots(recorded, roots, func(candidate string) bool { return search.holds(candidate, descriptor) })
	return found, search.failed
}

// underModelRoots is the first place found accepts where the bytes recorded at recorded may be now: the recorded path's
// trailing components, longest first, under the data root's models and then its checkpoints, so a model directory moved
// between roots, or recorded on Windows, resolves (moved, LoadMemo). The recorded path's root, a slash or a Windows
// drive such as C:, is no component: joined under a root it names no place a model is kept, and each LoadMemo had
// stat'ed such a join for every Windows row under each root (SQA-735).
func underModelRoots(recorded string, roots dataroot.Roots, found func(candidate string) bool) string {
	trimmed := artifact.NormalizeSlashes(recorded)
	if artifact.IsWindowsDrivePath(trimmed) {
		_, trimmed, _ = strings.Cut(trimmed, ":")
	}
	parts := strings.FieldsFunc(path.Clean("/"+trimmed), func(r rune) bool { return r == '/' })
	for first := range parts {
		tail := filepath.Join(parts[first:]...)
		for _, root := range []string{roots.Models, roots.Checkpoints} {
			if root == "" {
				continue
			}
			if candidate := filepath.Join(root, tail); found(candidate) {
				return candidate
			}
		}
	}
	return ""
}

// WeightsIdentity is the model identity of the weights file at path,
// the digest a capability claim binds to (catalogs identify manifests;
// claims identify the bytes they measured, exactly as the benchmark
// publisher does), through the memo so a file hashed for the listing
// is not hashed again. A path that does not name present bytes returns
// an error.
func WeightsIdentity(path string, memo *Memo) (artifact.ID, error) {
	identity, err := identifyLocation(path, artifact.KindTensorSet, directoryViews[0], map[string]fileIdentity{}, memo)
	if err != nil {
		return artifact.ID{}, fmt.Errorf("discovery: %s's weights: %w", path, err)
	}
	if !identity.present {
		return artifact.ID{}, fmt.Errorf("discovery: %s does not name present weights", path)
	}
	// Artifact kinds share the byte digest. Reuse discovery's stat-validated
	// tensor identity and retain the model kind required by verification claims.
	_, digest, _ := strings.Cut(identity.id.String(), ":")
	return artifact.ParseID(artifact.KindModel.String() + ":" + digest)
}

// identifyLocation is the identity of the bytes at path as view reads a directory, through the identities this
// listing read and the memo; an absent path names no present bytes, and a directory view the converter does not serve
// is errNoView.
func identifyLocation(path string, kind artifact.Kind, view directoryView, identities map[string]fileIdentity, memo *Memo) (fileIdentity, error) {
	key := path + "\x00" + kind.String()
	before, err := os.Stat(path)
	if err == nil && before.IsDir() && view.name != "" {
		key += "\x00" + view.name
	}
	if identity, ok := identities[key]; ok {
		return identity, nil
	}
	identity := fileIdentity{}
	if err == nil && before.IsDir() {
		if identity, err = identifyDirectory(path, key, kind, view, memo); err != nil {
			return fileIdentity{}, err
		}
		identities[key] = identity
		return identity, nil
	}
	if err == nil {
		// A file absent, unreadable or changed while read names no present bytes.
		identity, _ = memo.identify(context.Background(), path, kind)
	}
	identities[key] = identity
	return identity, nil
}

// errNoView is a view of a directory the converter does not serve: a directory no conversion reads, or one whose
// model carries no such image (a projector of a model that has none). It names no bytes, and is no failure to read.
var errNoView = errors.New("discovery: the converter serves no such view of the directory")

// identifyDirectory names a model directory as the image it serves as a GGUF of kind (hfconvert.OpenDirectory's view of
// it, or hfconvert.OpenProjectorDirectory's for a projector), through the memo under the signature of the files
// it holds (directorySignature), hashing the image only when they changed. A
// directory the converter does not serve as a view names nothing (errNoView), one gone names no present bytes, and one
// that changed while it was read names none either; a reading that fails is an error.
func identifyDirectory(path, key string, kind artifact.Kind, view directoryView, memo *Memo) (fileIdentity, error) {
	before, err := directorySignature(path)
	if errors.Is(err, fs.ErrNotExist) {
		return fileIdentity{}, nil
	}
	if err != nil {
		return fileIdentity{}, err
	}
	if remembered, ok := memo.lookup(key, before); ok {
		return remembered, nil
	}
	file, err := view.open(path)
	if err != nil {
		return fileIdentity{}, fmt.Errorf("%w: %s: %w", errNoView, path, err)
	}
	shard := file.Shards()[0]
	id, size, identifyErr := artifact.Identify(kind, io.NewSectionReader(shard.Source, 0, int64(shard.Size)))
	viewed := file.ViewDirectory() != ""
	closeErr := file.Close()
	after, statErr := directorySignature(path)
	if err := errors.Join(identifyErr, closeErr, statErr); err != nil {
		return fileIdentity{}, fmt.Errorf("discovery: the directory %s read as its image: %w", path, err)
	}
	if !viewed {
		return fileIdentity{}, fmt.Errorf("%w: %s opened as no view", errNoView, path)
	}
	if version(before) != version(after) || size != shard.Size {
		return fileIdentity{}, nil
	}
	identity := fileIdentity{id: id, size: size, present: true}
	memo.record(key, after, identity)
	return identity, nil
}

// ModelVersion is the version a served tensor inventory can reuse. A
// directory view changes with any component, including older files.
func ModelVersion(path string) (string, error) {
	info, err := os.Stat(path)
	if err == nil && info.IsDir() {
		info, err = directorySignature(path)
	}
	if err != nil {
		return "", err
	}
	return version(info), nil
}

// directorySignature includes each member name and version in ReadDir order.
func directorySignature(path string) (os.FileInfo, error) {
	entries, err := os.ReadDir(path)
	if err != nil {
		return nil, err
	}
	hash := sha256.New()
	signature := directoryInfo{name: filepath.Base(path)}
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		info, present, err := pathidentity.Present(filepath.Join(path, entry.Name()))
		if err != nil {
			return nil, err
		}
		if !present || !info.Mode().IsRegular() {
			continue
		}
		fmt.Fprintf(hash, "%s\x00%s\x00", entry.Name(), fsatomic.FileVersion(info))
		signature.size += info.Size()
		if info.ModTime().After(signature.modified) {
			signature.modified = info.ModTime()
		}
	}
	signature.version = fmt.Sprintf("dir:%x", hash.Sum(nil))
	return signature, nil
}

// directoryInfo is a directory's signature as a file stat (directorySignature).
type directoryInfo struct {
	version  string
	name     string
	size     int64
	modified time.Time
}

// Name is the directory's base name.
func (info directoryInfo) Name() string { return info.name }

// Size is the sum of its files' sizes.
func (info directoryInfo) Size() int64 { return info.size }

// Mode says it is a directory.
func (info directoryInfo) Mode() fs.FileMode { return fs.ModeDir }

// ModTime is its newest file's time.
func (info directoryInfo) ModTime() time.Time { return info.modified }

// IsDir is true.
func (info directoryInfo) IsDir() bool { return true }

// Sys is nil: the signature has no system stat.
func (info directoryInfo) Sys() any { return nil }

// SizedEntry reports the total bytes of a local model's distinct weight artifacts.
type SizedEntry struct {
	Entry
	Bytes int64
}

// LocalServable lists the whole servable catalog's present, fresh entries
// with local weights, smallest first by total weight bytes and then by location.
// Split models include every shard rather than only their entry file.
// Both quick measurements and benchmark reports consume this ordering.
func LocalServable(ctx context.Context, store *overgodb.Store) ([]SizedEntry, error) {
	// The denominator is the whole catalog: the listing bound is the
	// widest the query accepts, never a sample.
	entries, err := ServableWithMemo(ctx, store, math.MaxInt, nil)
	if err != nil {
		return nil, err
	}
	var sized []SizedEntry
	for _, entry := range entries {
		// A hosted model is present when its key is set, but has no weights here.
		if !entry.Present || entry.Stale != "" || entry.Location == "" || remoteprovider.IsRemoteLocation(entry.Location) {
			continue
		}
		manifest, found, err := store.Manifest(ctx, entry.Model)
		if err != nil || !found {
			return nil, errors.Join(err, fmt.Errorf("discovery: missing weight inventory for %s", entry.Model))
		}
		var total uint64
		seen := make(map[artifact.ID]bool)
		for _, component := range manifest.Components {
			if seen[component.Artifact] || component.Role != artifact.ComponentWeights && component.Role != artifact.ComponentWeightsShard {
				continue
			}
			descriptor, found, err := store.Artifact(ctx, component.Artifact)
			if err != nil || !found {
				return nil, errors.Join(err, fmt.Errorf("discovery: missing weights %s", component.Artifact))
			}
			if descriptor.Size > math.MaxInt64-total {
				return nil, fmt.Errorf("discovery: total weight bytes exceed int64 for %s", entry.Model)
			}
			total += descriptor.Size
			seen[component.Artifact] = true
		}
		if total == 0 {
			return nil, fmt.Errorf("discovery: no weight bytes declared for %s", entry.Model)
		}
		sized = append(sized, SizedEntry{Entry: entry, Bytes: int64(total)})
	}
	slices.SortFunc(sized, func(left, right SizedEntry) int {
		return cmp.Or(cmp.Compare(left.Bytes, right.Bytes), strings.Compare(left.Location, right.Location))
	})
	return sized, nil
}
