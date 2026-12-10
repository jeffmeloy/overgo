package testutil

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/repoanalysis"
	"overgo/internal/testcheck"
)

// TestSuitesRunInParallel holds the suites every control-plane landing pays
// for to running their tests in parallel: Go runs parallel tests only after
// every serial one, so each serial test adds its whole time to its suite's
// wall. Measured 2026-09-23, serial to parallel: internal/plan 74.6 to about
// 41 s, cmd/plan 56 to about 26 s, internal/evaluation 50.3 to 11.7 s,
// internal/overgodb 66.9 to about 15 s, internal/repoanalysis 64.3 to about
// 26 s, internal/server 50.9 to about 17 s, and the media suite cmd/validate
// now holds 339.8 to about 66 s in its complete run. In the gate suite only
// the users of the shared live-checkout fixture are held, since its one-time
// build belongs in the parallel phase.
func TestSuitesRunInParallel(t *testing.T) {
	t.Parallel()
	for _, suite := range repoanalysis.ParallelSuites {
		t.Run(suite.Directory, func(t *testing.T) {
			t.Parallel()
			directory := filepath.Join("..", "..", filepath.FromSlash(suite.Directory))
			files, err := filepath.Glob(filepath.Join(directory, "*_test.go"))
			if err != nil || len(files) == 0 {
				t.Fatalf("no test files in %s: %v", directory, err)
			}
			for _, file := range files {
				if slices.Contains(suite.Bound, filepath.Base(file)) {
					continue
				}
				for _, test := range testcheck.Must(repoanalysis.SerialTests(string(testcheck.Must(os.ReadFile(file))(t)), suite.Markers...))(t) {
					t.Errorf("%s: %s runs serially; call t.Parallel() first, or open with %q and the reason", filepath.ToSlash(file), test.Name, repoanalysis.SerialMark)
				}
			}
		})
	}
}
