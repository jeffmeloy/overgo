package artifact

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"

	"overgo/internal/envsetting"
	"overgo/internal/pathidentity"
)

const maxLocationBytes = 32 << 10

// LocationKind defines physical artifact address class.
type LocationKind uint8

const (
	LocationInvalid LocationKind = iota
	LocationFile
	LocationDirectory
	LocationRemote
)

var locationKindNames = [...]string{
	LocationInvalid:   "invalid",
	LocationFile:      "file",
	LocationDirectory: "directory",
	LocationRemote:    "remote",
}

func (k LocationKind) String() string {
	if int(k) >= len(locationKindNames) {
		return locationKindNames[LocationInvalid]
	}
	return locationKindNames[k]
}

func (k LocationKind) MarshalJSON() ([]byte, error) {
	return marshalEnumJSON(int(k), locationKindNames[:], "location kind")
}

func (k *LocationKind) UnmarshalJSON(data []byte) error {
	return unmarshalEnumInto(k, data, locationKindNames[:], "location kind")
}

// LocationAction defines append-only availability transition.
type LocationAction uint8

const (
	_ LocationAction = iota
	LocationAdd
	LocationRemove
)

var locationActionNames = [...]string{"invalid", "add", "remove"}

func (a LocationAction) MarshalJSON() ([]byte, error) {
	return marshalEnumJSON(int(a), locationActionNames[:], "location action")
}

func (a *LocationAction) UnmarshalJSON(data []byte) error {
	return unmarshalEnumInto(a, data, locationActionNames[:], "location action")
}

// Location defines current physical artifact address.
type Location struct {
	Artifact ID           `json:"artifact"`
	Kind     LocationKind `json:"kind"`
	Value    string       `json:"value"`
}

func (l Location) Validate() error {
	if !l.Artifact.Valid() || l.Kind == LocationInvalid || int(l.Kind) >= len(locationKindNames) {
		return errors.New("artifact: invalid location identity or kind")
	}
	if l.Value == "" || len(l.Value) > maxLocationBytes || strings.TrimSpace(l.Value) != l.Value || strings.ContainsAny(l.Value, "\r\n") {
		return errors.New("artifact: invalid location value")
	}
	return nil
}

// LocationEvent defines availability set mutation.
type LocationEvent struct {
	Location
	Action LocationAction `json:"action"`
}

func (e LocationEvent) Validate() error {
	if err := e.Location.Validate(); err != nil {
		return err
	}
	if e.Action != LocationAdd && e.Action != LocationRemove {
		return errors.New("artifact: invalid location action")
	}
	return nil
}

// CanonicalLocalLocation validates a live local file or directory and records
// its absolute link-resolved spelling. Construction is intentionally separate
// from Location.Validate: historical removal events must remain readable after
// their files disappear.
func CanonicalLocalLocation(id ID, kind LocationKind, path string) (Location, error) {
	if !id.Valid() || kind != LocationFile && kind != LocationDirectory {
		return Location{}, errors.New("artifact: invalid canonical local location request")
	}
	canonical, err := pathidentity.Canonical(path)
	if err != nil {
		return Location{}, fmt.Errorf("artifact: canonical local location: %w", err)
	}
	info, err := os.Stat(canonical)
	if err != nil {
		return Location{}, fmt.Errorf("artifact: inspect canonical local location: %w", err)
	}
	if info.IsDir() != (kind == LocationDirectory) {
		return Location{}, errors.New("artifact: canonical local location kind differs")
	}
	location := Location{Artifact: id, Kind: kind, Value: canonical}
	if err := location.Validate(); err != nil {
		return Location{}, err
	}
	return location, nil
}

// AvailablePath returns the first recorded live file or directory.
func AvailablePath(ctx context.Context, reader Reader, id ID, kind LocationKind) (string, error) {
	if ctx == nil || reader == nil || !id.Valid() || kind != LocationFile && kind != LocationDirectory {
		return "", errors.New("artifact: invalid available-path query")
	}
	locations, err := reader.Locations(ctx, id)
	if err != nil {
		return "", err
	}
	for _, location := range locations {
		raw := location.Value
		if kind == LocationDirectory && location.Kind == LocationFile {
			raw = parentLocationPath(raw)
		} else if location.Kind != kind {
			continue
		}
		for _, candidate := range LocalLocationCandidates(raw) {
			canonical, canonicalErr := CanonicalLocalLocation(id, kind, candidate)
			if canonicalErr == nil {
				return canonical.Value, nil
			}
		}
	}
	return "", fmt.Errorf("artifact: %s has no available %s", id, kind)
}

// parentLocationPath returns the parent directory of raw, splitting Windows backslashes even on Unix hosts.
func parentLocationPath(raw string) string {
	if runtime.GOOS != "windows" && len(raw) >= 3 && raw[1] == ':' && (raw[2] == '\\' || raw[2] == '/') {
		return path.Dir(strings.ReplaceAll(raw, "\\", "/"))
	}
	return filepath.Dir(raw)
}

// LocalLocationCandidates returns local filesystem paths to probe for a recorded location value, mapping Windows
// drive-rooted store locations to this host's data root or mounted Windows volume when running off Windows.
func LocalLocationCandidates(raw string) []string {
	candidates := []string{raw}
	if runtime.GOOS == "windows" || len(raw) < 3 || raw[1] != ':' || (raw[2] != '\\' && raw[2] != '/') {
		return candidates
	}
	slashed := strings.ReplaceAll(raw, "\\", "/")
	lower := strings.ToLower(slashed)
	if dataRoot := strings.TrimSpace(envsetting.Neutral("OVERGO_DATA_ROOT", "maps recorded store locations onto this host's data root")); dataRoot != "" {
		if _, after, ok := strings.Cut(lower, "/overgo_data/"); ok {
			rel := slashed[len(slashed)-len(after):]
			candidates = append(candidates, filepath.Join(dataRoot, filepath.FromSlash(rel)))
		}
	}
	// Check standard Linux mount point for the Windows system drive when present.
	if rest := strings.TrimPrefix(slashed[2:], "/"); rest != "" {
		candidates = append(candidates, filepath.Join("/mnt/windows", filepath.FromSlash(rest)))
	}
	return candidates
}
