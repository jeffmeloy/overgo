// Package gomodule reads the module a Go checkout declares, the one home of that reading: the landing's reach, the
// records' pruning, the inference surface's identity and processcontrol's judgement of what a go command loads all ask
// it, and none of them may import the others.
package gomodule

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/pathidentity"
)

// Declared is the module the go.mod in root declares, empty where root holds no go.mod or its go.mod declares none.
// A go.mod that cannot be read declares nothing that can be named: its bytes read as none.
func Declared(root string) string {
	return directive(root, "module")
}

// GoVersion reads the go directive, including the patch level required by a workspace.
func GoVersion(root string) string {
	return directive(root, "go")
}

func directive(root, name string) string {
	data, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if errors.Is(err, fs.ErrNotExist) {
		return ""
	}
	for line := range strings.Lines(string(data)) {
		if fields := strings.Fields(line); len(fields) >= 2 && fields[0] == name {
			return strings.Trim(fields[1], `"`)
		}
	}
	return ""
}

// Enclosing is the nearest folder at or above directory, absolute, that holds a go.mod, and the module it declares;
// found is false where no folder up to the file system's root holds one.
func Enclosing(directory string) (root, module string, found bool) {
	for root = filepath.Clean(directory); ; root = filepath.Dir(root) {
		// A go.mod that cannot be stated marks its folder too, for its reader to say why.
		if _, present, err := pathidentity.Present(filepath.Join(root, "go.mod")); present || err != nil {
			return root, Declared(root), true
		}
		if root == filepath.Dir(root) {
			return "", "", false
		}
	}
}
