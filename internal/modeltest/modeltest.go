// Package modeltest finds a model's files for a test by name, read-only: a name resolves under the data root's models
// and checkpoints roots (dataroot.Roots.ResolveModelPath) or among the converter's conversions
// (dataroot.ConversionDirectory), and nothing beside the named model is looked at. No lookup reads a store: the live
// store's registrations had said where each model was, so every real-model test opened the live store
// (store-pins/no-live-path). It lives apart from testutil so the many tests that need no model read no model root.
package modeltest

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// Directory returns the model directory or file named name: a path under the data root's models or checkpoints root
// (a directory, a GGUF file, or a relative path such as bonzai/Bonsai-27B-Q1_0.gguf), else a conversion of that name.
// Only those paths are looked at, so a test that names one model reads none of the others (SQA-745). A missing model
// fails the test rather than silently skipping.
func Directory(t testing.TB, name string) string {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	if found := roots.ResolveModelPath(name); filepath.IsAbs(found) {
		return found
	}
	converted := filepath.Join(roots.Checkpoints, dataroot.ConversionDirectory, name)
	if _, err := os.Stat(converted); err != nil {
		t.Fatalf("no model is named %s under %s or %s, nor among the conversions: %v", name, roots.Models, roots.Checkpoints, err)
	}
	return converted
}
