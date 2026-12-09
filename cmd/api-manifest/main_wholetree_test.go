//go:build wholetree

// The host-GOOS check compiles the manifest from the repository's own tree, listing its packages with go: go test would
// key this package's suite on the whole tree, so it is built apart and runs in the landing's invariants stage (SQA-721).

package main

import (
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

func TestManifestIsInvariantToHostGOOS(t *testing.T) {
	// Serial: sets GOOS to confirm compile emits the same manifest on linux and windows.
	root := filepath.Join("..", "..")
	t.Setenv("GOOS", "linux")
	linuxManifest := testcheck.Must(compile(root))(t)
	t.Setenv("GOOS", "windows")
	windowsManifest := testcheck.Must(compile(root))(t)
	if linuxManifest.ID != windowsManifest.ID {
		t.Fatalf("manifest differs by GOOS: linux=%s windows=%s", linuxManifest.ID, windowsManifest.ID)
	}
	if len(linuxManifest.BuildContexts) != 1 || linuxManifest.BuildContexts[0].ID != "linux/amd64" {
		t.Fatalf("build contexts = %+v, want linux/amd64 alone, the platform overgo runs on", linuxManifest.BuildContexts)
	}
}
