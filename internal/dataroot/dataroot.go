// Package dataroot is the single owner of where the data roots live (floor
// component 9): the OvergoDB store and the three bulk roots — models (vendor
// inputs, irreplaceable), datasets (training data), checkpoints (trained
// outputs, lineage-bearing). Every command resolves through here so discovery
// cannot drift per-tool; explicit flags stay authoritative overrides.
//
// Resolution order:
//  1. OVERGO_DATA_ROOT env — one base directory holding overgodb-store/,
//     models/, datasets/, checkpoints/, or a local-models.json of its own
//     that names where those live.
//  2. local-models.json in the working directory — explicit per-root paths,
//     which is how overgo points at data that lives in another repository's
//     home without moving a byte (data never moves; code comes to the data).
//  3. Working-directory defaults (overgodb-store, models, datasets,
//     checkpoints) — the pre-contract behavior, preserved.
package dataroot

import (
	"cmp"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/envsetting"
	"overgo/internal/strictjson"
)

const (
	// Env names the base directory for all roots (resolution step 1).
	Env = "OVERGO_DATA_ROOT"
	// ConfigFile is the per-checkout root override file (resolution step 2);
	// gitignored, machine-local by design.
	ConfigFile       = "local-models.json"
	boundEnvironment = "OVERGO_BOUND_DATA_ROOTS"
)

type environmentBinding struct {
	Base  string `json:"base"`
	Roots Roots  `json:"roots"`
}

// ResolveEnvironment freezes resolved roots for child processes while keeping
// DATA_ROOT's directory semantics. An explicit base override starts a new scope.
func ResolveEnvironment(workingDirectory string) (Roots, []string, error) {
	roots, err := Resolve(workingDirectory)
	if err != nil {
		return Roots{}, nil, err
	}
	base := cmp.Or(strings.TrimSpace(envsetting.Neutral(Env, "says where overgo's data is: the libraries found there are counted as libraries")), workingDirectory)
	base, err = filepath.Abs(base)
	if err != nil {
		return Roots{}, nil, err
	}
	for _, value := range []*string{&roots.Store, &roots.Models, &roots.Datasets, &roots.Checkpoints, &roots.AudioReference} {
		*value, err = filepath.Abs(*value)
		if err != nil {
			return Roots{}, nil, err
		}
	}
	for _, value := range []*string{&roots.StoreModels, &roots.StoreCheckpoints} {
		if *value == "" {
			continue
		}
		*value, err = filepath.Abs(*value)
		if err != nil {
			return Roots{}, nil, err
		}
	}
	data, err := json.Marshal(environmentBinding{Base: base, Roots: roots})
	if err != nil {
		return Roots{}, nil, err
	}
	return roots, []string{Env + "=" + base, boundEnvironment + "=" + string(data)}, nil
}

// Roots: resolved data locations. Source names which resolution step won.
type Roots struct {
	Store       string `json:"store"`
	Models      string `json:"models"`
	Datasets    string `json:"datasets"`
	Checkpoints string `json:"checkpoints"`
	// AudioReference is the store the audio parity acceptances read their
	// reference records from, whose own directory holds the audio models
	// beside it; a checkout that keeps those in another checkout's home
	// declares that store here. Unset, it is the checkout's own store.
	AudioReference string `json:"audio_reference_store,omitzero"`
	// StoreModels is the models directory beside the store when
	// local-models.json points Models elsewhere: models are found there
	// first, as the audio acceptances find theirs beside the reference store,
	// so a model copied beside the store resolves there without editing the
	// configuration, whether or not the copy it came from is still in place.
	StoreModels string `json:"store_models,omitzero"`
	// StoreCheckpoints is the checkpoints directory beside the store when
	// local-models.json points Checkpoints elsewhere, mirroring StoreModels.
	StoreCheckpoints string `json:"store_checkpoints,omitzero"`
	Source           string `json:"-"`
}

// Role names a managed bulk root under Roots.
type Role string

const (
	// RoleModels names the managed models root role.
	RoleModels Role = "models"
	// RoleCheckpoints names the managed checkpoints root role.
	RoleCheckpoints Role = "checkpoints"
	// RoleDatasets names the managed datasets root role.
	RoleDatasets Role = "datasets"
	// RoleReferences names the managed references root role.
	RoleReferences Role = "references"
)

// ManagedRoles returns every managed root role in canonical order.
func ManagedRoles() []Role {
	return []Role{RoleModels, RoleCheckpoints, RoleDatasets, RoleReferences}
}

// ValidRole reports whether role is a recognized managed root role.
func ValidRole(role Role) bool {
	switch role {
	case RoleModels, RoleCheckpoints, RoleDatasets, RoleReferences:
		return true
	default:
		return false
	}
}

// ModelRoots lists every directory a model is found under, the one beside the
// store first: a model the store's own home holds is the one to read, and the
// configured root holds the models that have not come there.
func (r Roots) ModelRoots() []string {
	return nonEmptyUnique(r.StoreModels, r.Models)
}

// CheckpointRoots lists every directory a checkpoint is found under, the one
// beside the store first, mirroring ModelRoots.
func (r Roots) CheckpointRoots() []string {
	return nonEmptyUnique(r.StoreCheckpoints, r.Checkpoints)
}

// RoleRoots lists the local directories bound to role, most preferred first.
func (r Roots) RoleRoots(role Role) []string {
	switch role {
	case RoleModels:
		return r.ModelRoots()
	case RoleCheckpoints:
		return r.CheckpointRoots()
	case RoleDatasets:
		return nonEmptyUnique(r.Datasets)
	case RoleReferences:
		if r.Store == "" {
			return nil
		}
		return nonEmptyUnique(r.References())
	default:
		return nil
	}
}

func nonEmptyUnique(values ...string) []string {
	out := make([]string, 0, len(values))
	for _, value := range values {
		if value == "" {
			continue
		}
		duplicate := slices.Contains(out, value)
		if !duplicate {
			out = append(out, value)
		}
	}
	return out
}

// References is the directory beside the store that holds what overgo is
// compared against and git is too small for: the reference fixtures a parity
// ladder reads and the pictures a render is measured against.
func (r Roots) References() string {
	return filepath.Join(filepath.Dir(r.Store), "references")
}

// Libraries is the directory beside the store that holds a native library
// overgo loads when it is there and serves without when it is not, and that
// the machine has on no search path: cuDNN (internal/cuda/cudnn).
func (r Roots) Libraries() string {
	return filepath.Join(filepath.Dir(r.Store), "libraries")
}

// ResolveCurrent returns roots for the process working directory.
func ResolveCurrent() (Roots, error) {
	working, err := os.Getwd()
	if err != nil {
		return Roots{}, err
	}
	return Resolve(working)
}

// StoreRoot resolves the OvergoDB store root from a -repo flag value: a
// non-empty flag is the authoritative override, an empty one falls back to the
// current data-root contract. Commands share this instead of each re-deriving
// it from ResolveCurrent.
func StoreRoot(flag string) (string, error) {
	if root := strings.TrimSpace(flag); root != "" {
		return root, nil
	}
	roots, err := ResolveCurrent()
	if err != nil {
		return "", err
	}
	return roots.Store, nil
}

// ResolveStore replaces a parsed store flag's value with the store it names, so
// every read of the flag after parsing holds a real root.
func ResolveStore(flag *string) error {
	root, err := StoreRoot(*flag)
	if err != nil {
		return err
	}
	*flag = root
	return nil
}

// Resolve returns the data roots for the given working directory. The
// OVERGO_DATA_ROOT base is itself resolved as a working directory: its own
// local-models.json, when present, redirects the bulk roots the way a
// checkout's does, so a base that keeps its store beside a config pointing
// at data in another home resolves the same from any tree.
func Resolve(workingDirectory string) (Roots, error) {
	if base := strings.TrimSpace(envsetting.Neutral(Env, "says where overgo's data is: the libraries found there are counted as libraries")); base != "" {
		if raw := envsetting.Neutral(boundEnvironment, "says where overgo's data is bound: the libraries found there are counted as libraries"); raw != "" {
			var binding environmentBinding
			if err := strictjson.DecodeBytes([]byte(raw), &binding); err != nil {
				return Roots{}, fmt.Errorf("dataroot: bound roots: %w", err)
			}
			if !filepath.IsAbs(binding.Base) {
				return Roots{}, fmt.Errorf("dataroot: bound base must be absolute")
			}
			absolute, err := filepath.Abs(base)
			if err != nil {
				return Roots{}, err
			}
			if absolute == binding.Base {
				for _, value := range []string{binding.Roots.Store, binding.Roots.Models, binding.Roots.Datasets, binding.Roots.Checkpoints, binding.Roots.AudioReference} {
					if !filepath.IsAbs(value) {
						return Roots{}, fmt.Errorf("dataroot: bound roots must be absolute")
					}
				}
				for _, value := range []string{binding.Roots.StoreModels, binding.Roots.StoreCheckpoints} {
					if value != "" && !filepath.IsAbs(value) {
						return Roots{}, fmt.Errorf("dataroot: bound roots must be absolute")
					}
				}
				binding.Roots.Source = Env
				return binding.Roots, nil
			}
		}
		info, err := os.Stat(base)
		if err != nil || !info.IsDir() {
			return Roots{}, fmt.Errorf("dataroot: %s=%q is not a directory", Env, base)
		}
		roots, err := resolveIn(base)
		if err != nil {
			return Roots{}, err
		}
		roots.Source = Env
		return roots, nil
	}
	return resolveForWorkingDirectory(workingDirectory)
}

// resolveForWorkingDirectory looks for ConfigFile in workingDirectory and its
// ancestors up to a repository boundary (.git) so `go test ./sub/pkg` inherits
// the checkout's local-models.json the same way commands run at the repo root do.
func resolveForWorkingDirectory(workingDirectory string) (Roots, error) {
	dir := filepath.Clean(workingDirectory)
	for {
		configPath := filepath.Join(dir, ConfigFile)
		if _, err := os.Stat(configPath); err == nil {
			return resolveIn(dir)
		} else if !os.IsNotExist(err) {
			return Roots{}, fmt.Errorf("dataroot: stat %s: %w", ConfigFile, err)
		}
		if _, err := os.Stat(filepath.Join(dir, ".git")); err == nil {
			break
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	return fallback(workingDirectory), nil
}

// resolveIn resolves the roots a directory declares: its local-models.json
// when present, else the directory's own default layout.
func resolveIn(workingDirectory string) (Roots, error) {
	configPath := filepath.Join(workingDirectory, ConfigFile)
	raw, err := os.ReadFile(configPath)
	if os.IsNotExist(err) {
		return fallback(workingDirectory), nil
	}
	if err != nil {
		return Roots{}, fmt.Errorf("dataroot: read %s: %w", ConfigFile, err)
	}
	var roots Roots
	if err := strictjson.DecodeBytes(raw, &roots); err != nil {
		return Roots{}, fmt.Errorf("dataroot: parse %s: %w", ConfigFile, err)
	}
	defaults := fallback(workingDirectory)
	if roots.Store == "" {
		roots.Store = defaults.Store
	}
	if roots.Models == "" {
		roots.Models = defaults.Models
	}
	if roots.Datasets == "" {
		roots.Datasets = defaults.Datasets
	}
	if roots.Checkpoints == "" {
		roots.Checkpoints = defaults.Checkpoints
	}
	for _, root := range []*string{&roots.Store, &roots.Models, &roots.Datasets, &roots.Checkpoints} {
		*root = configuredRoot(workingDirectory, *root)
	}
	if roots.AudioReference == "" {
		roots.AudioReference = roots.Store
	} else {
		roots.AudioReference = configuredRoot(workingDirectory, roots.AudioReference)
	}
	if beside := filepath.Join(filepath.Dir(roots.Store), "models"); beside != roots.Models {
		roots.StoreModels = beside
	}
	if beside := filepath.Join(filepath.Dir(roots.Store), "checkpoints"); beside != roots.Checkpoints {
		roots.StoreCheckpoints = beside
	}
	roots.Source = ConfigFile
	return roots, nil
}

func configuredRoot(workingDirectory, root string) string {
	root = filepath.Clean(filepath.FromSlash(root))
	if filepath.IsAbs(root) {
		return root
	}
	return filepath.Join(workingDirectory, root)
}

func fallback(workingDirectory string) Roots {
	store := filepath.Join(workingDirectory, "overgodb-store")
	return Roots{
		Store:          store,
		Models:         filepath.Join(workingDirectory, "models"),
		Datasets:       filepath.Join(workingDirectory, "datasets"),
		Checkpoints:    filepath.Join(workingDirectory, "checkpoints"),
		AudioReference: store,
		Source:         "defaults",
	}
}

// ResolveModelPath maps a model reference to a filesystem path: an existing
// path (absolute or working-directory-relative) wins unchanged; otherwise a
// bare reference resolves under the model roots in order, then the
// checkpoints root (trained outputs are servable artifacts too). The original reference
// returns unchanged when nothing resolves, so the caller's open error names
// what the user typed.
func (r Roots) ResolveModelPath(reference string) string {
	reference = strings.TrimSpace(reference)
	if reference == "" {
		return reference
	}
	if _, err := os.Stat(reference); err == nil {
		return reference
	}
	if filepath.IsAbs(reference) {
		return reference
	}
	for _, root := range append(r.ModelRoots(), r.CheckpointRoots()...) {
		candidate := filepath.Join(root, reference)
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
	}
	return reference
}
