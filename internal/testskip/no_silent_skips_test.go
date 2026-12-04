package testskip

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestNoPerModelFullSwitchesOrUnavailableSkips holds the cheap half of SQA-631:
// no test or lane checks the four retired per-model FULL/BASELINE switches, and
// no non-testdata test silently skips with UNAVAILABLE instead of failing.
func TestNoPerModelFullSwitchesOrUnavailableSkips(t *testing.T) {
	t.Parallel()
	root := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	switches := []string{
		"OVERGO_" + "WAN_FULL",
		"OVERGO_" + "SENSENOVA_FULL",
		"OVERGO_" + "KREA_BASELINE",
		"OVERGO_" + "FRACTALE_BASELINE",
	}
	for _, tree := range []string{"cmd", "internal"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(root, tree), func(path string, entry fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if entry.IsDir() {
				if entry.Name() == "testdata" {
					return filepath.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(path, ".go") {
				return nil
			}
			rel, err := filepath.Rel(root, path)
			if err != nil {
				return err
			}
			rel = filepath.ToSlash(rel)
			if rel == "internal/testskip/no_silent_skips_test.go" {
				return nil
			}
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			text := string(data)
			for _, name := range switches {
				if strings.Contains(text, name) {
					t.Errorf("%s references retired per-model switch %s", rel, name)
				}
			}
			if strings.HasSuffix(rel, "_test.go") {
				for line := range strings.Lines(text) {
					if strings.Contains(line, "UNAVAILABLE:") && (strings.Contains(line, "t.Skip(") || strings.Contains(line, "t.Skipf(")) {
						t.Errorf("%s silently skips UNAVAILABLE instead of failing: %s", rel, strings.TrimSpace(line))
					}
				}
			}
			return nil
		}))
	}
}
