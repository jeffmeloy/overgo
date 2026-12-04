package seriesforecast

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/modeltest"
	"overgo/internal/testcheck"
)

// TestLevelsAreReadFromAModelsSettings holds Levels to the quantile levels a model's settings file names, read with
// no weights beside it, and to refusing a file that names none: a forecast's flat list is read in steps of one more
// than their count (page-close/real-use), so a reader given no levels could not read it.
func TestLevelsAreReadFromAModelsSettings(t *testing.T) {
	t.Parallel()
	write := func(settings string) string {
		directory := t.TempDir()
		testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "config.json"), []byte(settings), 0o600))
		return directory
	}
	levels, err := Levels(write(`{"model_type":"timesfm","quantiles":[0.1,0.5,0.9],"rms_norm_eps":0.000001,"rope_parameters":{"rope_theta":10000}}`))
	if err != nil || !slices.Equal(levels, []float64{0.1, 0.5, 0.9}) {
		t.Fatalf("the levels read are %v, %v; want 0.1, 0.5 and 0.9", levels, err)
	}
	if levels, err := Levels(write(`{"model_type":"timesfm","rms_norm_eps":0.000001,"rope_parameters":{"rope_theta":10000}}`)); err == nil {
		t.Fatalf("settings that name no levels gave %v", levels)
	}
	if levels, err := Levels(t.TempDir()); err == nil {
		t.Fatalf("a directory with no settings gave %v", levels)
	}
}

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
