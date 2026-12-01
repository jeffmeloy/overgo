// Package fsatomictest provides OS-specific filesystem fixture helpers for tests.
package fsatomictest

import (
	"context"
	"os"
	"runtime"

	"overgo/internal/processcontrol"
)

// LinkDirectory creates a directory link at link pointing to target, falling back to a Windows junction.
func LinkDirectory(target, link string) error {
	err := os.Symlink(target, link)
	if err != nil && runtime.GOOS == "windows" {
		_, err = processcontrol.CombinedOutput(context.Background(), processcontrol.Command{Path: "cmd", Args: []string{"/c", "mklink", "/J", link, target}})
	}
	return err
}
