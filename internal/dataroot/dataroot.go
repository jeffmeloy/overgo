// Package dataroot is the single owner of where overgo's data lives: one
// configurable OVERGO_DATA_ROOT folder holding fixed role directories
// (overgodb-store, models, checkpoints, datasets, references, libraries, and
// scratch). Commands whose OVERGO_DATA_ROOT is unset or names a folder without
// overgodb-store stop at start, naming OVERGO_DATA_ROOT.
package dataroot

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/envsetting"
)

// Env names the single base directory holding all overgo data roots.
const Env = "OVERGO_DATA_ROOT"

// Roots holds the fixed role directories under one OVERGO_DATA_ROOT folder.
type Roots struct {
	Store       string `json:"store"`
	Models      string `json:"models"`
	Datasets    string `json:"datasets"`
	Checkpoints string `json:"checkpoints"`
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
// the environment or disk.
func ForBase(base string) Roots {
	clean := filepath.Clean(base)
	return Roots{
		Store:       filepath.Join(clean, "overgodb-store"),
		Models:      filepath.Join(clean, "models"),
		Datasets:    filepath.Join(clean, "datasets"),
		Checkpoints: filepath.Join(clean, "checkpoints"),
	}
}

// OpenBase validates that base is an existing directory holding an
// overgodb-store directory and returns its fixed role layout.
func OpenBase(base string) (Roots, error) {
	trimmed := strings.TrimSpace(base)
	if trimmed == "" {
		return Roots{}, fmt.Errorf("dataroot: %s is unset; set %s to the overgo_data folder", Env, Env)
	}
	abs, err := filepath.Abs(trimmed)
	if err != nil {
		return Roots{}, fmt.Errorf("dataroot: resolve %s=%q: %w", Env, trimmed, err)
	}
	info, err := os.Stat(abs)
	if err != nil || !info.IsDir() {
		return Roots{}, fmt.Errorf("dataroot: %s=%q is not a directory", Env, abs)
	}
	roots := ForBase(abs)
	storeInfo, err := os.Stat(roots.Store)
	if err != nil || !storeInfo.IsDir() {
		return Roots{}, fmt.Errorf("dataroot: %s=%q holds no overgodb-store directory", Env, abs)
	}
	return roots, nil
}

// Resolve reads OVERGO_DATA_ROOT and returns its validated fixed role layout,
// failing when OVERGO_DATA_ROOT is unset or names a folder without a store.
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

// StoreRoot resolves the OvergoDB store root from a -repo flag value: a
// non-empty flag is the authoritative override, while an empty flag resolves
// OVERGO_DATA_ROOT/overgodb-store.
func StoreRoot(flag string) (string, error) {
	if root := strings.TrimSpace(flag); root != "" {
		return root, nil
	}
	roots, err := Resolve()
	if err != nil {
		return "", err
	}
	return roots.Store, nil
}

// ResolveStore replaces a parsed store flag's value with the resolved store root.
func ResolveStore(flag *string) error {
	root, err := StoreRoot(*flag)
	if err != nil {
		return err
	}
	*flag = root
	return nil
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
		return r.References()
	case RoleExperiments:
		if r.Store == "" {
			return ""
		}
		return filepath.Join(filepath.Dir(r.Store), "experiments")
	case RoleStore:
		return r.Store
	default:
		return ""
	}
}

// References returns the references directory beside the store.
func (r Roots) References() string {
	return filepath.Join(filepath.Dir(r.Store), "references")
}

// Libraries returns the libraries directory beside the store.
func (r Roots) Libraries() string {
	return filepath.Join(filepath.Dir(r.Store), "libraries")
}

// Scratch returns the scratch directory beside the store where tests create
// same-volume temporary folders and runs clear leftovers at start.
func (r Roots) Scratch() string {
	return filepath.Join(filepath.Dir(r.Store), "scratch")
}

// ResolveModelPath maps a model reference to a filesystem path: an existing
// path or absolute path wins unchanged; otherwise a bare reference resolves
// under Models then Checkpoints.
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
	for _, root := range []string{r.Models, r.Checkpoints} {
		if root == "" {
			continue
		}
		candidate := filepath.Join(root, reference)
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
	}
	return reference
}
