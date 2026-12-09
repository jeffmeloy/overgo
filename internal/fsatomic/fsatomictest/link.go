// Package fsatomictest provides OS-specific filesystem fixture helpers for tests.
package fsatomictest

import (
	"os"
)

// LinkDirectory creates a directory link at link pointing to target.
func LinkDirectory(target, link string) error { return os.Symlink(target, link) }
