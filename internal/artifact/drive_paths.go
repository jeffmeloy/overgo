package artifact

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/pathidentity"
)

// managedLocationPrefix spells a location in the store's own data root, sourceLocationPrefix one in the data root it
// reads from, read-only (dataroot.Roots.Source).
const (
	managedLocationPrefix = "managed:"
	sourceLocationPrefix  = "source:"
)

// ManagedLocation addresses a managed file or directory by its dataroot.Role
// and slash-normalized relative path (serialized as "managed:<role>/<relative>"
// or "managed:<role>" for the root itself). It is portable across hosts and
// resolves strictly through the store's own data root, or, where Source is set
// (serialized as "source:<role>/<relative>"), through the data root that one
// reads from, read-only: a test's private store records the live models it
// reads where they lie (store-pins/staging).
type ManagedLocation struct {
	Role     dataroot.Role `json:"role"`
	Relative string        `json:"relative"`
	Source   bool          `json:"source,omitempty"`
}

// IsWindowsDrivePath reports whether raw starts with an ASCII Windows drive
// letter followed by ':' and a slash or backslash (e.g. "C:\..." or "c:/...").
func IsWindowsDrivePath(raw string) bool {
	if len(raw) < 3 || raw[1] != ':' || (raw[2] != '\\' && raw[2] != '/') {
		return false
	}
	letter := raw[0]
	return (letter >= 'A' && letter <= 'Z') || (letter >= 'a' && letter <= 'z')
}

// NormalizeSlashes converts both host path separators and Windows backslashes
// in raw into forward slashes.
func NormalizeSlashes(raw string) string {
	return strings.ReplaceAll(filepath.ToSlash(raw), "\\", "/")
}

// NewManagedLocation constructs and validates a portable managed location.
func NewManagedLocation(role dataroot.Role, relative string) (ManagedLocation, error) {
	if !dataroot.ValidRole(role) {
		return ManagedLocation{}, fmt.Errorf("%w: unsupported managed root role %q", ErrInvalidManagedLocation, role)
	}
	normalized := NormalizeSlashes(strings.TrimSpace(relative))
	if normalized == "" || normalized == "." {
		return ManagedLocation{Role: role}, nil
	}
	if strings.HasPrefix(normalized, "/") || IsWindowsDrivePath(normalized) || strings.ContainsAny(normalized, "\x00\r\n") {
		return ManagedLocation{}, fmt.Errorf("%w: invalid managed relative path %q", ErrInvalidManagedLocation, relative)
	}
	for segment := range strings.SplitSeq(normalized, "/") {
		if segment == ".." {
			return ManagedLocation{}, fmt.Errorf("%w: managed relative path %q escapes its root", ErrInvalidManagedLocation, relative)
		}
	}
	cleaned := path.Clean(normalized)
	if cleaned == "." {
		cleaned = ""
	}
	if cleaned == ".." || strings.HasPrefix(cleaned, "../") || strings.HasPrefix(cleaned, "/") {
		return ManagedLocation{}, fmt.Errorf("%w: managed relative path %q escapes its root", ErrInvalidManagedLocation, relative)
	}
	loc := ManagedLocation{Role: role, Relative: cleaned}
	if err := loc.Validate(); err != nil {
		return ManagedLocation{}, err
	}
	return loc, nil
}

// Validate checks that m names a valid managed role and non-escaping relative path.
func (m ManagedLocation) Validate() error {
	if !dataroot.ValidRole(m.Role) {
		return fmt.Errorf("%w: unsupported managed root role %q", ErrInvalidManagedLocation, m.Role)
	}
	if m.Relative == "" {
		return nil
	}
	if strings.ContainsAny(m.Relative, "\\\x00\r\n") || strings.HasPrefix(m.Relative, "/") || IsWindowsDrivePath(m.Relative) {
		return fmt.Errorf("%w: invalid managed relative path %q", ErrInvalidManagedLocation, m.Relative)
	}
	if m.Relative != path.Clean(m.Relative) || m.Relative == "." || m.Relative == ".." || strings.HasPrefix(m.Relative, "../") {
		return fmt.Errorf("%w: unnormalized or escaping managed relative path %q", ErrInvalidManagedLocation, m.Relative)
	}
	return nil
}

// String encodes m in its portable "managed:<role>/<relative>" form, or "source:<role>/<relative>" for a file of the
// data root its store reads from.
func (m ManagedLocation) String() string {
	prefix := managedLocationPrefix
	if m.Source {
		prefix = sourceLocationPrefix
	}
	if m.Relative == "" {
		return prefix + string(m.Role)
	}
	return prefix + string(m.Role) + "/" + m.Relative
}

// ParseManagedLocation parses a serialized "managed:<role>[/<relative>]" or "source:<role>[/<relative>]" value.
func ParseManagedLocation(raw string) (ManagedLocation, bool) {
	rest, ok := strings.CutPrefix(raw, managedLocationPrefix)
	source := false
	if !ok {
		rest, source = strings.CutPrefix(raw, sourceLocationPrefix)
	}
	if !ok && !source || rest == "" {
		return ManagedLocation{}, false
	}
	roleName, rel, hasSlash := strings.Cut(rest, "/")
	if hasSlash && rel == "" || source && dataroot.Role(roleName) == dataroot.RoleStore {
		return ManagedLocation{}, false
	}
	// A role or path no managed location holds makes the value no managed location (ErrInvalidManagedLocation).
	loc, err := NewManagedLocation(dataroot.Role(roleName), rel)
	if errors.Is(err, ErrInvalidManagedLocation) {
		return ManagedLocation{}, false
	}
	loc.Source = source
	return loc, true
}

// ErrUnmanagedLocation is a local path no managed role folder of the data root holds, so no managed location names it.
var ErrUnmanagedLocation = errors.New("artifact: unmanaged location")

// ErrInvalidManagedLocation is a managed root role or relative path no managed location holds (NewManagedLocation).
var ErrInvalidManagedLocation = errors.New("artifact: invalid managed location")

// EncodeManagedLocation converts a local path that lies under one of roots'
// managed directories into its portable ManagedLocation, or, where it lies under
// none, under one of the directories of the data root roots read from
// (dataroot.Roots.SourceRoot) into its source location. A path or a root nothing
// holds is compared as it is spelled; one that cannot be resolved otherwise is an
// error.
func EncodeManagedLocation(roots dataroot.Roots, localPath string) (ManagedLocation, bool, error) {
	if managed, ok := ParseManagedLocation(localPath); ok {
		return managed, true, nil
	}
	cleanedPath := filepath.Clean(localPath)
	canonicalPath, err := pathidentity.Canonical(localPath)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return ManagedLocation{}, false, err
	}
	for _, source := range []bool{false, true} {
		for _, role := range dataroot.ManagedRoles() {
			root := roots.RoleRoot(role)
			if source {
				root = roots.SourceRoot(role)
			}
			if root == "" {
				continue
			}
			rel, ok := relativeWithinRoot(root, cleanedPath)
			if !ok && canonicalPath != "" {
				canonicalRoot, err := pathidentity.Canonical(root)
				if err != nil && !errors.Is(err, fs.ErrNotExist) {
					return ManagedLocation{}, false, err
				}
				if canonicalRoot != "" {
					rel, ok = relativeWithinRoot(canonicalRoot, canonicalPath)
				}
			}
			if !ok {
				continue
			}
			// A relative path no managed location holds is under the root and managed by none.
			loc, err := NewManagedLocation(role, rel)
			if errors.Is(err, ErrInvalidManagedLocation) {
				continue
			}
			loc.Source = source
			return loc, true, err
		}
	}
	return ManagedLocation{}, false, nil
}

func relativeWithinRoot(root, target string) (string, bool) {
	if root == "" || target == "" {
		return "", false
	}
	rel, within := pathidentity.Relative(root, target)
	if !within {
		return "", false
	}
	slashed := NormalizeSlashes(rel)
	if slashed == "." {
		return "", true
	}
	return slashed, true
}

// Path returns the local filesystem path for m under roots without probing disk.
func (m ManagedLocation) Path(roots dataroot.Roots) (string, error) {
	if err := m.Validate(); err != nil {
		return "", err
	}
	roleRoot := roots.RoleRoot(m.Role)
	if m.Source {
		roleRoot = roots.SourceRoot(m.Role)
	}
	if roleRoot == "" {
		return "", fmt.Errorf("artifact: managed location %q has no root for role %q", m.String(), m.Role)
	}
	local := joinManagedPath(roleRoot, m.Relative)
	if m.Role == dataroot.RoleDatasets || m.Role == dataroot.RoleReferences {
		dataroot.ReadPath(local)
	}
	return local, nil
}

// Resolve returns the local filesystem path for m under roots and verifies that
// it exists on disk.
func (m ManagedLocation) Resolve(roots dataroot.Roots) (string, error) {
	candidate, err := m.Path(roots)
	if err != nil {
		return "", err
	}
	if _, err := os.Stat(dataroot.ReadPath(candidate)); err != nil {
		return "", fmt.Errorf("artifact: managed location %q not found at %s: %w", m.String(), candidate, err)
	}
	return candidate, nil
}

// DataRootProvider is implemented by repositories (such as *overgodb.Store)
// that know the fixed single-root layout they belong to.
type DataRootProvider interface {
	DataRoots() dataroot.Roots
}

// ManagedBatch encodes every local file or directory LocationAdd in batch into
// its portable managed:<role>/<relative> spelling relative to repository's data
// roots, refusing any path outside those managed role folders.
func ManagedBatch(repository Repository, batch Batch) (Batch, error) {
	if len(batch.Locations) == 0 {
		return batch, nil
	}
	provider, ok := repository.(DataRootProvider)
	if !ok {
		return batch, nil
	}
	roots := provider.DataRoots()
	encoded := make([]LocationEvent, len(batch.Locations))
	for i, event := range batch.Locations {
		loc := event.Location
		if event.Action == LocationAdd && (loc.Kind == LocationFile || loc.Kind == LocationDirectory) {
			if _, already := ParseManagedLocation(loc.Value); !already {
				managed, inRoot, err := EncodeManagedLocation(roots, loc.Value)
				if err != nil {
					return Batch{}, err
				}
				if !inRoot {
					return Batch{}, fmt.Errorf("%w: local path %q lies outside data root %q managed role folders", ErrUnmanagedLocation, loc.Value, filepath.Dir(roots.Store))
				}
				loc.Value = managed.String()
			}
		}
		encoded[i] = LocationEvent{Location: loc, Action: event.Action}
	}
	batch.Locations = encoded
	return batch, nil
}

// CanonicalManagedFor validates a live local file or directory and encodes it
// as a portable ManagedLocation under repository's data roots.
func CanonicalManagedFor(repository Repository, id ID, kind LocationKind, localPath string) (Location, error) {
	if provider, ok := repository.(DataRootProvider); ok {
		return CanonicalManagedLocation(provider.DataRoots(), id, kind, localPath)
	}
	return CanonicalLocalLocation(id, kind, localPath)
}

// CanonicalManagedLocation validates a live local file or directory and encodes
// it as a portable ManagedLocation under roots, refusing any path outside
// roots' managed role directories.
func CanonicalManagedLocation(roots dataroot.Roots, id ID, kind LocationKind, localPath string) (Location, error) {
	canonical, err := CanonicalLocalLocation(id, kind, localPath)
	if err != nil {
		return Location{}, err
	}
	managed, ok, err := EncodeManagedLocation(roots, canonical.Value)
	if err != nil {
		return Location{}, err
	}
	if !ok {
		return Location{}, fmt.Errorf("%w: local path %q lies outside data root %q managed role folders", ErrUnmanagedLocation, canonical.Value, filepath.Dir(roots.Store))
	}
	loc := Location{Artifact: id, Kind: kind, Value: managed.String()}
	if err := loc.Validate(); err != nil {
		return Location{}, err
	}
	return loc, nil
}

// ResolveLocationsFor resolves managed file and directory locations through
// roots once at the store read boundary, failing if any managed location cannot
// resolve under roots.
func ResolveLocationsFor(roots dataroot.Roots, recorded []Location) ([]Location, error) {
	if len(recorded) == 0 {
		return nil, nil
	}
	resolved := make([]Location, len(recorded))
	for index, loc := range recorded {
		if loc.Kind == LocationFile || loc.Kind == LocationDirectory {
			if managed, ok := ParseManagedLocation(loc.Value); ok {
				localPath, err := managed.Path(roots)
				if err != nil {
					return nil, err
				}
				loc.Value = localPath
			}
		}
		resolved[index] = loc
	}
	return resolved, nil
}

func joinManagedPath(root, relative string) string {
	if relative == "" {
		return root
	}
	return filepath.Join(root, filepath.FromSlash(relative))
}
