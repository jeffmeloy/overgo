//go:build modeltest

package seriesforecast

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/modeltest"
)

// TestLevelsOfTheModelsOnDisk reads the levels of the two forecasting models the data root holds, one in each layout
// of settings: each names levels that rise within nought and one. A model that is absent is skipped by name.
func TestLevelsOfTheModelsOnDisk(t *testing.T) {
	t.Parallel()
	for _, name := range []string{"timesfm-2.5-200m-transformers", "timesfm-3.0-pytorch"} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			directory := modeltest.Directory(t, name)
			if _, err := os.Stat(filepath.Join(directory, "config.json")); err != nil {
				t.Fatalf("UNAVAILABLE: %s has no settings at %s; its levels are NOT read", name, directory)
			}
			levels, err := Levels(directory)
			if err != nil || len(levels) == 0 {
				t.Fatalf("the levels read are %v, %v", levels, err)
			}
			for index, level := range levels {
				if level <= 0 || level >= 1 || index > 0 && level <= levels[index-1] {
					t.Fatalf("the levels %v do not rise within nought and one", levels)
				}
			}
			t.Logf("%s answers at the levels %v", name, levels)
		})
	}
}
