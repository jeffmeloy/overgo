package artifact

import (
	"fmt"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"unicode"

	"overgo/internal/dataroot"
	"overgo/internal/pathidentity"
)

const managedLocationPrefix = "managed:"

// ManagedLocation addresses a managed file or directory by its dataroot.Role
// and slash-normalized relative path (serialized as "managed:<role>/<relative>"
// or "managed:<role>" for the root itself). It is portable across hosts and
// resolves strictly through bound dataroot.Roots.
type ManagedLocation struct {
	Role     dataroot.Role `json:"role"`
	Relative string        `json:"relative"`
}

// LegacyPathMapping maps a legacy path prefix onto a managed dataroot.Role
// (and optional target Relative prefix under that role) so historical host
// paths migrate explicitly without guessing mount points.
type LegacyPathMapping struct {
	Prefix   string        `json:"prefix"`
	Role     dataroot.Role `json:"role"`
	Relative string        `json:"relative,omitempty"`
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

// POSIXDriveToWindows rewrites a POSIX shell spelling of a Windows drive path
// (such as "/c/Users/...") into its Windows drive form ("c:/Users/...") when
// running on Windows; other paths and non-Windows hosts are returned unchanged.
func POSIXDriveToWindows(raw string) string {
	rest, rooted := strings.CutPrefix(raw, "/")
	drive, after, nested := strings.Cut(rest, "/")
	if runtime.GOOS != "windows" || !rooted || !nested || len(drive) != 1 || !unicode.IsLetter(rune(drive[0])) {
		return raw
	}
	return drive + ":/" + after
}

// NewManagedLocation constructs and validates a portable managed location.
func NewManagedLocation(role dataroot.Role, relative string) (ManagedLocation, error) {
	if !dataroot.ValidRole(role) {
		return ManagedLocation{}, fmt.Errorf("artifact: unsupported managed root role %q", role)
	}
	normalized := NormalizeSlashes(strings.TrimSpace(relative))
	if normalized == "" || normalized == "." {
		return ManagedLocation{Role: role}, nil
	}
	if strings.HasPrefix(normalized, "/") || IsWindowsDrivePath(normalized) || strings.ContainsAny(normalized, "\x00\r\n") {
		return ManagedLocation{}, fmt.Errorf("artifact: invalid managed relative path %q", relative)
	}
	for segment := range strings.SplitSeq(normalized, "/") {
		if segment == ".." {
			return ManagedLocation{}, fmt.Errorf("artifact: managed relative path %q escapes its root", relative)
		}
	}
	cleaned := path.Clean(normalized)
	if cleaned == "." {
		cleaned = ""
	}
	if cleaned == ".." || strings.HasPrefix(cleaned, "../") || strings.HasPrefix(cleaned, "/") {
		return ManagedLocation{}, fmt.Errorf("artifact: managed relative path %q escapes its root", relative)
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
		return fmt.Errorf("artifact: unsupported managed root role %q", m.Role)
	}
	if m.Relative == "" {
		return nil
	}
	if strings.ContainsAny(m.Relative, "\\\x00\r\n") || strings.HasPrefix(m.Relative, "/") || IsWindowsDrivePath(m.Relative) {
		return fmt.Errorf("artifact: invalid managed relative path %q", m.Relative)
	}
	if m.Relative != path.Clean(m.Relative) || m.Relative == "." || m.Relative == ".." || strings.HasPrefix(m.Relative, "../") {
		return fmt.Errorf("artifact: unnormalized or escaping managed relative path %q", m.Relative)
	}
	return nil
}

// String encodes m in its portable "managed:<role>/<relative>" form.
func (m ManagedLocation) String() string {
	if m.Relative == "" {
		return managedLocationPrefix + string(m.Role)
	}
	return managedLocationPrefix + string(m.Role) + "/" + m.Relative
}

// ParseManagedLocation parses a serialized "managed:<role>[/<relative>]" value.
func ParseManagedLocation(raw string) (ManagedLocation, bool) {
	rest, ok := strings.CutPrefix(raw, managedLocationPrefix)
	if !ok || rest == "" {
		return ManagedLocation{}, false
	}
	roleName, rel, hasSlash := strings.Cut(rest, "/")
	if hasSlash && rel == "" {
		return ManagedLocation{}, false
	}
	loc, err := NewManagedLocation(dataroot.Role(roleName), rel)
	if err != nil {
		return ManagedLocation{}, false
	}
	return loc, true
}

// EncodeManagedLocation converts a local path that lies under one of roots'
// managed directories into its portable ManagedLocation.
func EncodeManagedLocation(roots dataroot.Roots, localPath string) (ManagedLocation, bool) {
	if managed, ok := ParseManagedLocation(localPath); ok {
		return managed, true
	}
	cleanedPath := filepath.Clean(localPath)
	canonicalPath, _ := pathidentity.Canonical(localPath)
	for _, role := range dataroot.ManagedRoles() {
		for _, root := range roots.RoleRoots(role) {
			if rel, ok := relativeWithinRoot(root, cleanedPath); ok {
				if loc, err := NewManagedLocation(role, rel); err == nil {
					return loc, true
				}
			}
			if canonicalPath != "" {
				canonicalRoot, err := pathidentity.Canonical(root)
				if err == nil {
					if rel, ok := relativeWithinRoot(canonicalRoot, canonicalPath); ok {
						if loc, err := NewManagedLocation(role, rel); err == nil {
							return loc, true
						}
					}
				}
			}
		}
	}
	return ManagedLocation{}, false
}

func relativeWithinRoot(root, target string) (string, bool) {
	if root == "" || target == "" {
		return "", false
	}
	rel, err := filepath.Rel(filepath.Clean(root), filepath.Clean(target))
	if err != nil || filepath.IsAbs(rel) {
		return "", false
	}
	slashed := NormalizeSlashes(rel)
	if slashed == ".." || strings.HasPrefix(slashed, "../") {
		return "", false
	}
	if slashed == "." {
		return "", true
	}
	return slashed, true
}

// Candidates returns the ordered local filesystem paths bound for m under roots.
func (m ManagedLocation) Candidates(roots dataroot.Roots) []string {
	if err := m.Validate(); err != nil {
		return nil
	}
	roleRoots := roots.RoleRoots(m.Role)
	candidates := make([]string, 0, len(roleRoots))
	for _, root := range roleRoots {
		candidate := root
		if m.Relative != "" {
			candidate = filepath.Join(root, filepath.FromSlash(m.Relative))
		}
		if !slices.Contains(candidates, candidate) {
			candidates = append(candidates, candidate)
		}
	}
	return candidates
}

// Resolve returns the first existing local path for m under roots.
func (m ManagedLocation) Resolve(roots dataroot.Roots) (string, error) {
	candidates := m.Candidates(roots)
	if len(candidates) == 0 {
		return "", fmt.Errorf("artifact: managed location %q has no bound root for role %q", m.String(), m.Role)
	}
	for _, candidate := range candidates {
		if _, err := os.Stat(candidate); err == nil {
			return candidate, nil
		}
	}
	return "", fmt.Errorf("artifact: managed location %q not found under bound %s roots (%s)", m.String(), m.Role, strings.Join(candidates, ", "))
}

// CanonicalManagedLocation validates a live local file or directory and records
// its portable ManagedLocation when it lies inside roots; otherwise it records
// its canonical local path.
func CanonicalManagedLocation(roots dataroot.Roots, id ID, kind LocationKind, localPath string) (Location, error) {
	canonical, err := CanonicalLocalLocation(id, kind, localPath)
	if err != nil {
		return Location{}, err
	}
	if managed, ok := EncodeManagedLocation(roots, canonical.Value); ok {
		loc := Location{Artifact: id, Kind: kind, Value: managed.String()}
		if err := loc.Validate(); err != nil {
			return Location{}, err
		}
		return loc, nil
	}
	return canonical, nil
}

// MapLegacyPath maps raw through explicit legacy prefix mappings (longest prefix
// wins) into a portable ManagedLocation.
func MapLegacyPath(raw string, mappings []LegacyPathMapping) (ManagedLocation, bool) {
	normalized := strings.TrimRight(NormalizeSlashes(strings.TrimSpace(raw)), "/")
	if normalized == "" {
		return ManagedLocation{}, false
	}
	var bestLen int
	var bestRole dataroot.Role
	var bestRel string
	found := false
	for _, mapping := range mappings {
		if !dataroot.ValidRole(mapping.Role) {
			continue
		}
		prefix := strings.TrimRight(NormalizeSlashes(strings.TrimSpace(mapping.Prefix)), "/")
		if prefix == "" || len(normalized) < len(prefix) {
			continue
		}
		caseFold := IsWindowsDrivePath(prefix) || IsWindowsDrivePath(normalized)
		head := normalized[:len(prefix)]
		matched := head == prefix || (caseFold && strings.EqualFold(head, prefix))
		if !matched {
			continue
		}
		rest := normalized[len(prefix):]
		if rest != "" && !strings.HasPrefix(rest, "/") {
			continue
		}
		if len(prefix) > bestLen {
			bestLen = len(prefix)
			bestRole = mapping.Role
			bestRel = strings.TrimPrefix(rest, "/")
			if baseRel := strings.Trim(NormalizeSlashes(strings.TrimSpace(mapping.Relative)), "/"); baseRel != "" {
				if bestRel == "" {
					bestRel = baseRel
				} else {
					bestRel = baseRel + "/" + bestRel
				}
			}
			found = true
		}
	}
	if !found {
		return ManagedLocation{}, false
	}
	loc, err := NewManagedLocation(bestRole, bestRel)
	if err != nil {
		return ManagedLocation{}, false
	}
	return loc, true
}

// MigrateLegacyLocation maps a legacy recorded Location through explicit prefix
// mappings, resolves it under roots, and verifies the target's kind and content
// identity before returning the portable managed Location.
func MigrateLegacyLocation(roots dataroot.Roots, loc Location, mappings []LegacyPathMapping) (Location, error) {
	if err := loc.Validate(); err != nil {
		return Location{}, err
	}
	if loc.Kind != LocationFile && loc.Kind != LocationDirectory {
		return Location{}, fmt.Errorf("artifact: cannot migrate %s location %q", loc.Kind, loc.Value)
	}
	var managed ManagedLocation
	if parsed, ok := ParseManagedLocation(loc.Value); ok {
		managed = parsed
	} else if mapped, ok := MapLegacyPath(loc.Value, mappings); ok {
		managed = mapped
	} else {
		return Location{}, fmt.Errorf("artifact: legacy location %q does not match any explicit mapping", loc.Value)
	}
	resolved, err := managed.Resolve(roots)
	if err != nil {
		return Location{}, fmt.Errorf("artifact: migrate %q: %w", loc.Value, err)
	}
	info, err := os.Stat(resolved)
	if err != nil {
		return Location{}, fmt.Errorf("artifact: inspect migrated location %q -> %q: %w", loc.Value, resolved, err)
	}
	if info.IsDir() != (loc.Kind == LocationDirectory) {
		return Location{}, fmt.Errorf("artifact: migrated location %q -> %q kind differs from %s", loc.Value, resolved, loc.Kind)
	}
	if loc.Kind == LocationFile {
		actualID, err := IdentifyFile(loc.Artifact.Kind(), resolved)
		if err != nil {
			return Location{}, fmt.Errorf("artifact: verify migrated location %q -> %q: %w", loc.Value, resolved, err)
		}
		if actualID != loc.Artifact {
			return Location{}, fmt.Errorf("artifact: migrated location %q -> %q identity mismatch: have %s want %s", loc.Value, resolved, actualID, loc.Artifact)
		}
	}
	migrated := Location{Artifact: loc.Artifact, Kind: loc.Kind, Value: managed.String()}
	if err := migrated.Validate(); err != nil {
		return Location{}, err
	}
	return migrated, nil
}

// legacyManagedLocation extracts a ManagedLocation from a historical path that
// contains a managed role directory segment (/models, /checkpoints, /datasets,
// /references). It does not guess mount points.
func legacyManagedLocation(raw string) (ManagedLocation, bool) {
	slashed := strings.TrimRight(NormalizeSlashes(strings.TrimSpace(raw)), "/")
	if slashed == "" {
		return ManagedLocation{}, false
	}
	lower := strings.ToLower(slashed)
	bestIndex := -1
	var bestRole dataroot.Role
	var bestRel string
	for _, role := range dataroot.ManagedRoles() {
		segment := "/" + string(role)
		if idx := strings.Index(lower, segment+"/"); idx >= 0 {
			if bestIndex < 0 || idx < bestIndex {
				bestIndex = idx
				bestRole = role
				bestRel = slashed[idx+len(segment)+1:]
			}
		} else if strings.HasSuffix(lower, segment) {
			idx := len(lower) - len(segment)
			if bestIndex < 0 || idx < bestIndex {
				bestIndex = idx
				bestRole = role
				bestRel = ""
			}
		}
	}
	if bestIndex < 0 {
		return ManagedLocation{}, false
	}
	loc, err := NewManagedLocation(bestRole, bestRel)
	if err != nil {
		return ManagedLocation{}, false
	}
	return loc, true
}

func managedIdentityFor(roots dataroot.Roots, raw string) (ManagedLocation, bool) {
	if managed, ok := ParseManagedLocation(raw); ok {
		return managed, true
	}
	if managed, ok := EncodeManagedLocation(roots, raw); ok {
		return managed, true
	}
	return legacyManagedLocation(raw)
}

// SameRecordedLocation reports whether two recorded model locations name the
// same file or directory across hosts and bound data roots.
func SameRecordedLocation(expected, actual string) bool {
	if expected == actual {
		return true
	}
	roots, _ := dataroot.ResolveCurrent()
	return SameRecordedLocationFor(roots, expected, actual)
}

// SameRecordedLocationFor reports whether expected and actual identify the same
// recorded location under roots.
func SameRecordedLocationFor(roots dataroot.Roots, expected, actual string) bool {
	if expected == actual {
		return true
	}
	expectedManaged, okE := managedIdentityFor(roots, expected)
	actualManaged, okA := managedIdentityFor(roots, actual)
	if !okE || !okA || expectedManaged.Role != actualManaged.Role {
		return false
	}
	if IsWindowsDrivePath(expected) || IsWindowsDrivePath(actual) || runtime.GOOS == "windows" {
		return strings.EqualFold(expectedManaged.Relative, actualManaged.Relative)
	}
	return expectedManaged.Relative == actualManaged.Relative
}

// LocalLocationCandidatesFor returns local filesystem paths to probe for a
// recorded location using bound dataroot.Roots, with no mount-point guesses.
func LocalLocationCandidatesFor(roots dataroot.Roots, raw string) []string {
	if managed, ok := ParseManagedLocation(raw); ok {
		return managed.Candidates(roots)
	}
	if runtime.GOOS != "windows" && IsWindowsDrivePath(raw) {
		if managed, ok := legacyManagedLocation(raw); ok {
			return managed.Candidates(roots)
		}
		return nil
	}
	candidates := []string{raw}
	if managed, ok := legacyManagedLocation(raw); ok {
		for _, candidate := range managed.Candidates(roots) {
			if !slices.Contains(candidates, candidate) {
				candidates = append(candidates, candidate)
			}
		}
	}
	return candidates
}

// LocalLocationCandidates returns local filesystem paths to probe for a
// recorded location value through the current process's resolved dataroot.Roots.
func LocalLocationCandidates(raw string) []string {
	roots, err := dataroot.ResolveCurrent()
	if err != nil {
		if _, managed := ParseManagedLocation(raw); managed {
			return nil
		}
		if runtime.GOOS != "windows" && IsWindowsDrivePath(raw) {
			return nil
		}
		return []string{raw}
	}
	return LocalLocationCandidatesFor(roots, raw)
}

// ResolveRecordedLocation resolves a recorded location through bound roots,
// refusing with its path when no bound root covers it.
func ResolveRecordedLocation(roots dataroot.Roots, raw string) (string, error) {
	candidates := LocalLocationCandidatesFor(roots, raw)
	if len(candidates) == 0 {
		return "", fmt.Errorf("artifact: location %s is not covered by any bound data root", raw)
	}
	for _, candidate := range candidates {
		if _, err := os.Stat(candidate); err == nil {
			return candidate, nil
		}
	}
	return "", fmt.Errorf("artifact: location %s not found under bound data roots (%s)", raw, strings.Join(candidates, ", "))
}

// ResolveLocations resolves managed and legacy recorded file/directory
// locations through the current process's bound dataroot.Roots so store
// readers receive local filesystem paths at the read boundary (SQA-622).
func ResolveLocations(recorded []Location) []Location {
	if len(recorded) == 0 {
		return nil
	}
	needsResolve := false
	for _, loc := range recorded {
		if loc.Kind != LocationFile && loc.Kind != LocationDirectory {
			continue
		}
		if _, managed := ParseManagedLocation(loc.Value); managed || IsWindowsDrivePath(loc.Value) {
			needsResolve = true
			break
		}
	}
	if !needsResolve {
		return slices.Clone(recorded)
	}
	roots, err := dataroot.ResolveCurrent()
	if err != nil {
		return slices.Clone(recorded)
	}
	return ResolveLocationsFor(roots, recorded)
}

// ResolveLocationsFor resolves managed and legacy file/directory locations
// through roots. When an artifact records both a role root (e.g. managed:models)
// and a nested path under the same role (e.g. managed:models/LiveEdit), the
// root hosting the live nested path is preferred so parent/child containment
// holds across split roots.
func ResolveLocationsFor(roots dataroot.Roots, recorded []Location) []Location {
	if len(recorded) == 0 {
		return nil
	}
	preferredRoot := map[dataroot.Role]string{}
	for _, loc := range recorded {
		if loc.Kind != LocationFile && loc.Kind != LocationDirectory {
			continue
		}
		managed, ok := managedForRead(loc.Value)
		if !ok || managed.Relative == "" {
			continue
		}
		if _, set := preferredRoot[managed.Role]; set {
			continue
		}
		for _, root := range roots.RoleRoots(managed.Role) {
			if _, statErr := os.Stat(joinManagedPath(root, managed.Relative)); statErr == nil {
				preferredRoot[managed.Role] = root
				break
			}
		}
	}
	resolved := make([]Location, 0, len(recorded))
	seen := make(map[Location]bool, len(recorded))
	for _, loc := range recorded {
		if loc.Kind == LocationFile || loc.Kind == LocationDirectory {
			if managed, ok := managedForRead(loc.Value); ok {
				keepRaw := false
				if runtime.GOOS == "windows" && IsWindowsDrivePath(loc.Value) {
					if _, statErr := os.Stat(loc.Value); statErr == nil {
						keepRaw = true
					}
				}
				if !keepRaw {
					candidates := managed.Candidates(roots)
					if pref := preferredRoot[managed.Role]; pref != "" {
						preferred := joinManagedPath(pref, managed.Relative)
						candidates = append([]string{preferred}, slices.DeleteFunc(slices.Clone(candidates), func(c string) bool {
							return c == preferred
						})...)
					}
					if len(candidates) > 0 {
						chosen := candidates[0]
						for _, candidate := range candidates {
							if _, statErr := os.Stat(candidate); statErr == nil {
								chosen = candidate
								break
							}
						}
						loc.Value = chosen
					}
				}
			}
		}
		if !seen[loc] {
			seen[loc] = true
			resolved = append(resolved, loc)
		}
	}
	return resolved
}

func managedForRead(raw string) (ManagedLocation, bool) {
	if managed, ok := ParseManagedLocation(raw); ok {
		return managed, true
	}
	if IsWindowsDrivePath(raw) {
		return legacyManagedLocation(raw)
	}
	return ManagedLocation{}, false
}

func joinManagedPath(root, relative string) string {
	if relative == "" {
		return root
	}
	return filepath.Join(root, filepath.FromSlash(relative))
}
