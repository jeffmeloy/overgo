package dataroot

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// SourceDeclaration is the file at a data root's base naming, by its absolute path, the data root it reads files from,
// read-only: a test's private root names the live one (overgodbtest.ScratchDataRootDir), so its store records the live
// models it reads where they lie and nothing is staged under the live root (store-pins/staging).
const SourceDeclaration = "source-root"

// ReadSource is the data root the base declares it reads from (SourceDeclaration), or "" where it declares none.
func ReadSource(base string) (string, error) {
	data, err := os.ReadFile(filepath.Join(base, SourceDeclaration))
	if errors.Is(err, fs.ErrNotExist) {
		return "", nil
	}
	return strings.TrimSpace(string(data)), err
}

// SourceRoot is the folder of role in the data root r reads from (Roots.Source), read-only; "" where r reads from none,
// and for the store, which a data root never reads from another.
func (r Roots) SourceRoot(role Role) string {
	if r.Source == "" || role == RoleStore {
		return ""
	}
	return ForBase(r.Source).RoleRoot(role)
}
