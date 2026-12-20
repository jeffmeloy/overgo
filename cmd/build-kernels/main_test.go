package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestBuildFlagsMatchTheManifest: the flags each module builds with are the ones the manifest records for it, and the table
// and the manifest name the same modules.
func TestBuildFlagsMatchTheManifest(t *testing.T) {
	t.Parallel()
	data := testcheck.Must(os.ReadFile(filepath.Join("..", "..", "kernels", "manifest.json")))(t)
	type recorded struct {
		Source        string   `json:"source"`
		CompilerFlags []string `json:"compilerFlags"`
	}
	var document struct {
		CompilerFlags []string   `json:"compilerFlags"`
		Modules       []recorded `json:"modules"`
	}
	testcheck.NoError(t, json.Unmarshal(data, &document))
	if len(document.Modules) != len(kernels) {
		t.Fatalf("the manifest holds %d modules and the build table %d", len(document.Modules), len(kernels))
	}
	for _, item := range kernels {
		at := slices.IndexFunc(document.Modules, func(module recorded) bool { return module.Source == item.source })
		if at < 0 {
			t.Fatalf("the manifest holds no module for %s", item.source)
		}
		flags := document.Modules[at].CompilerFlags
		if len(flags) == 0 {
			flags = document.CompilerFlags
		}
		if !slices.Equal(item.flags(), flags) {
			t.Errorf("%s builds with %v and the manifest records %v", item.source, item.flags(), flags)
		}
	}
}

// TestOnlyTheRecordedCompilerBuilds: the compiler taken is the one of the release the manifest records, whichever comes
// first, and where only another release is here the build refuses before it writes a module.
func TestOnlyTheRecordedCompilerBuilds(t *testing.T) {
	t.Parallel()
	const recorded = "release 13.4, V13.4.92"
	compiler := func(named string) string {
		path := filepath.Join(t.TempDir(), "nvcc")
		testcheck.NoError(t, os.WriteFile(path, []byte("#!/bin/sh\necho 'Cuda compilation tools, "+named+"'\necho Build\n"), 0o700))
		return path
	}
	newer, same := compiler("release 13.5, V13.5.37"), compiler(recorded)
	absent := filepath.Join(t.TempDir(), "nvcc")
	if got := testcheck.Must(recordedNVCC([]string{absent, newer, same}, recorded))(t); got != same {
		t.Errorf("the build takes %s, want the recorded release's %s", got, same)
	}
	if got, err := recordedNVCC([]string{newer}, recorded); err == nil || !strings.Contains(err.Error(), recorded) || !strings.Contains(err.Error(), newer) {
		t.Errorf("with another release only, got %q and %v, want a refusal naming both", got, err)
	}
	if got, err := recordedNVCC([]string{absent}, recorded); err == nil {
		t.Errorf("with no compiler, got %q and no refusal", got)
	}
}

// TestNormalizePTXRewritesLineEnds holds a generated PTX file to Unix line ends, which the pins kernel-bindings
// writes from the manifest hash whatever nvcc wrote.
func TestNormalizePTXRewritesLineEnds(t *testing.T) {
	asset := filepath.Join(t.TempDir(), "kernel.ptx")
	testcheck.NoError(t, os.WriteFile(asset, []byte("first\r\nsecond\r\n"), 0o644))
	testcheck.NoError(t, normalizePTX(asset))
	payload := testcheck.Must(os.ReadFile(asset))(t)
	if string(payload) != "first\nsecond\n" {
		t.Fatalf("payload = %q, want Unix line ends", payload)
	}
}
