// Package dataroot is the single owner of where overgo's data lives: one
// configurable OVERGO_DATA_ROOT folder holding fixed role directories
// (overgodb-store, models, checkpoints, datasets, references, libraries,
// runtimes and scratch). Commands whose OVERGO_DATA_ROOT is unset or names a folder without
// overgodb-store stop at start, naming OVERGO_DATA_ROOT.
package dataroot

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot/readnotes"
	"overgo/internal/envsetting"
	"overgo/internal/pathidentity"
)

// Env names the single base directory holding all overgo data roots.
const Env = "OVERGO_DATA_ROOT"

// ConversionDirectory is the folder under the checkpoints root holding the converter's GGUF conversions of Hugging Face
// directories, each named for its source.
const ConversionDirectory = "overgo-hfconvert"

// Roots holds the fixed role directories under one OVERGO_DATA_ROOT folder.
type Roots struct {
	Store       string `json:"store"`
	Models      string `json:"models"`
	Datasets    string `json:"datasets"`
	Checkpoints string `json:"checkpoints"`
	// Source is the data root these read files from, read-only, where their base declares one (SourceDeclaration): a store
	// under them records such a file where it lies, as source:<role>/<relative> (SourceRoot).
	Source string `json:"source,omitempty"`
}

// Role names a managed bulk root under Roots.
type Role string

const (
	// RoleModels names the managed models root role.
	RoleModels Role = readnotes.Models
	// RoleCheckpoints names the managed checkpoints root role.
	RoleCheckpoints Role = readnotes.Checkpoints
	// RoleDatasets names the managed datasets root role.
	RoleDatasets Role = readnotes.Datasets
	// RoleReferences names the managed references root role.
	RoleReferences Role = readnotes.References
	// RoleExperiments names the managed experiments root role.
	RoleExperiments Role = "experiments"
	// RoleStore names the store's own directory (for store-managed objects).
	RoleStore Role = "overgodb-store"
)

// ManagedRoles returns every managed root role in canonical order.
func ManagedRoles() []Role {
	return []Role{RoleModels, RoleCheckpoints, RoleDatasets, RoleReferences, RoleExperiments, RoleStore}
}

// ValidRole reports whether role is a recognized managed root role.
func ValidRole(role Role) bool {
	switch role {
	case RoleModels, RoleCheckpoints, RoleDatasets, RoleReferences, RoleExperiments, RoleStore:
		return true
	default:
		return false
	}
}

// ForBase constructs the fixed role layout rooted at base without consulting
// the environment or disk, but that a test binary is withheld the store of the
// data root it was started with (withheldStore): the live root's layout built
// from its base names no store a test opens (store-pins/no-live-path).
func ForBase(base string) Roots {
	clean := filepath.Clean(base)
	roots := Roots{
		Store:       filepath.Join(clean, string(RoleStore)),
		Models:      filepath.Join(clean, string(RoleModels)),
		Datasets:    filepath.Join(clean, string(RoleDatasets)),
		Checkpoints: filepath.Join(clean, string(RoleCheckpoints)),
	}
	// A live root that cannot be told a fixture is withheld as one that is no fixture is.
	if testing.Testing() && liveRoot != "" && clean == filepath.Clean(liveRoot) {
		if fixture, err := within(liveRoot, os.TempDir()); err != nil || !fixture {
			roots.Store = filepath.Join(clean, withheldStore)
		}
	}
	return roots
}

// OpenBase validates that base is an existing directory holding an
// overgodb-store directory and returns its fixed role layout, as this process
// may hold it: a test binary holds the live data root without its store, or
// not at all (reach).
func OpenBase(base string) (Roots, error) {
	trimmed := strings.TrimSpace(base)
	if trimmed == "" {
		return Roots{}, fmt.Errorf("%w; set %s to the overgo_data folder", ErrUnset, Env)
	}
	abs, err := filepath.Abs(trimmed)
	if err != nil {
		return Roots{}, fmt.Errorf("dataroot: resolve %s=%q: %w", Env, trimmed, err)
	}
	roots := ForBase(abs)
	held, err := reach(roots, testing.Testing(), RealDataTests, liveRoot)
	if err != nil {
		return Roots{}, err
	}
	info, err := os.Stat(abs)
	if err != nil || !info.IsDir() {
		return Roots{}, errors.Join(err, fmt.Errorf("dataroot: %s=%q is not a directory", Env, abs))
	}
	storeInfo, err := os.Stat(filepath.Join(abs, string(RoleStore)))
	if err != nil || !storeInfo.IsDir() {
		return Roots{}, errors.Join(err, fmt.Errorf("dataroot: %s=%q holds no overgodb-store directory", Env, abs))
	}
	return held, nil
}

// ErrUnset is OpenBase's and Resolve's refusal where no data root is named: OVERGO_DATA_ROOT is unset, which a caller
// that runs without a data root takes as none (Held), and any other refusal as the error it is.
var ErrUnset = errors.New("dataroot: " + Env + " is unset")

// Held resolves the data root this process may hold (Resolve) for a caller that runs without one: false, and no error,
// where none is named (ErrUnset) and where a test binary built without the real-data tags is refused the live one
// (ErrLiveRootRefused), which that binary holds as none, as a card's cudatest binary started with the live root in its
// environment does; a root that cannot be read otherwise is an error.
func Held() (Roots, bool, error) {
	roots, err := Resolve()
	if errors.Is(err, ErrUnset) || errors.Is(err, ErrLiveRootRefused) {
		return Roots{}, false, nil
	}
	if err != nil {
		return Roots{}, false, err
	}
	return roots, true, nil
}

// Resolve reads OVERGO_DATA_ROOT and returns its validated fixed role layout,
// failing when OVERGO_DATA_ROOT is unset or names a folder without a store. It
// had read a digest of the data so Go's test cache keyed a cached real-model
// pass on it (SQA-640); no test go caches reads the live data now (testReach),
// and the cycle's lanes, whose tests do, run with -count=1, so the digest went
// with its last writers (SQA-744).
func Resolve() (Roots, error) {
	base := strings.TrimSpace(envsetting.Neutral(Env, "says where overgo's data is: the libraries found there are counted as libraries"))
	return OpenBase(base)
}

// ResolveEnvironment resolves OVERGO_DATA_ROOT and returns the single absolute
// environment binding to pass into child processes.
func ResolveEnvironment() (Roots, []string, error) {
	roots, err := Resolve()
	if err != nil {
		return Roots{}, nil, err
	}
	return roots, []string{Env + "=" + filepath.Dir(roots.Store)}, nil
}

// EnvWith returns a copy of env with OVERGO_DATA_ROOT set to base, replacing
// any existing OVERGO_DATA_ROOT entry.
func EnvWith(env []string, base string) []string {
	prefix := Env + "="
	out := make([]string, 0, len(env)+1)
	for _, entry := range env {
		if strings.HasPrefix(entry, prefix) {
			continue
		}
		out = append(out, entry)
	}
	return append(out, prefix+base)
}

// RoleRoot returns the single local directory bound to role, or empty when
// role is unrecognized or r is uninitialized.
func (r Roots) RoleRoot(role Role) string {
	switch role {
	case RoleModels:
		return r.Models
	case RoleCheckpoints:
		return r.Checkpoints
	case RoleDatasets:
		return r.Datasets
	case RoleReferences:
		if r.Store == "" {
			return ""
		}
		return filepath.Join(filepath.Dir(r.Store), string(RoleReferences))
	case RoleExperiments:
		if r.Store == "" {
			return ""
		}
		return filepath.Join(filepath.Dir(r.Store), string(RoleExperiments))
	case RoleStore:
		return r.Store
	default:
		return ""
	}
}

// Dataset returns the selected dataset path and notes the read, or the entire tree if no path is given.
func (r Roots) Dataset(parts ...string) string {
	return r.input(RoleDatasets, parts)
}

// References returns the selected reference path and notes the read, or the entire tree if no path is given.
func (r Roots) References(parts ...string) string {
	return r.input(RoleReferences, parts)
}

// input notes a reader's choice without counting RoleRoot calls that only classify locations.
func (r Roots) input(role Role, parts []string) string {
	return ReadPath(filepath.Join(r.RoleRoot(role), filepath.Join(parts...)))
}

// Libraries returns the libraries directory beside the store.
func (r Roots) Libraries() string {
	return filepath.Join(filepath.Dir(r.Store), librariesTree)
}

// Scratch returns the scratch directory beside the store where tests create
// same-volume temporary folders and runs clear leftovers at start.
func (r Roots) Scratch() string {
	return filepath.Join(filepath.Dir(r.Store), scratchTree)
}

// Films returns the directory beside the store where BookStudio puts films together, one folder for each.
func (r Roots) Films() string {
	return filepath.Join(filepath.Dir(r.Store), filmsTree)
}

// ResolveModelPath maps a model reference to a filesystem path: an absolute
// path wins unchanged; otherwise a relative reference resolves under Models
// then Checkpoints without consulting the working directory.
func (r Roots) ResolveModelPath(reference string) string {
	reference = strings.TrimSpace(reference)
	if reference == "" || filepath.IsAbs(reference) {
		return reference
	}
	for _, root := range []string{r.Models, r.Checkpoints} {
		if root == "" {
			continue
		}
		// A candidate that cannot be stated is returned too, for its opener to say why.
		candidate := filepath.Join(root, reference)
		if _, present, err := pathidentity.Present(ReadPath(candidate)); present || err != nil {
			return candidate
		}
	}
	return reference
}
