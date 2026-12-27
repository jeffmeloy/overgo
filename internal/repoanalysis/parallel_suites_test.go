package repoanalysis

import (
	"bytes"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/testcheck"
)

// TestSuitesRunInParallel holds the suites every control-plane landing pays
// for to running their tests in parallel: Go runs parallel tests only after
// every serial one, so each serial test adds its whole time to its suite's
// wall. Measured 2026-09-23, serial to parallel: internal/plan 74.6 to about
// 41 s, cmd/plan 56 to about 26 s, internal/evaluation 50.3 to 11.7 s,
// internal/overgodb 66.9 to about 15 s, internal/repoanalysis 64.3 to about
// 26 s, internal/server 50.9 to about 17 s, and the media suite cmd/validate
// now holds 339.8 to about 66 s in its complete run. The landing suite
// isolates checkouts and records per fixture. Its serial groups can still
// run independent cases together under one process environment.
//
// It holds the browser tests so too, which the webui lane runs side by side, each in a process of its own, and the
// serial ones one at a time after the rest (internal/landing sideBySide): every package that holds them is a parallel
// suite, and a browser test that stays serial opens with SerialMark and its reason, whatever process-wide state it
// changes (SQA-760: 18 serial browser tests, 99 s of the lane's 125 s, ran at its tail, three of them unheld in
// internal/webuilane and two that set the environment saying nothing). The rule had stood in internal/testutil, away
// from the suites it reads (ParallelSuites).
func TestSuitesRunInParallel(t *testing.T) {
	t.Parallel()
	// Cover the full suites, including new fixtures.
	for _, dir := range []string{"internal/bookstudio", "cmd/train", "internal/landing"} {
		if !slices.ContainsFunc(ParallelSuites, func(s ParallelSuite) bool {
			return s.Pattern == dir+"/*_test.go" && len(s.Markers) == 0 && len(s.Bound) == 0
		}) {
			t.Errorf("%s needs parallel coverage for the entire suite", dir)
		}
	}
	for _, suite := range ParallelSuites {
		t.Run(path.Dir(suite.Pattern), func(t *testing.T) {
			t.Parallel()
			files, err := filepath.Glob(filepath.Join("..", "..", filepath.FromSlash(suite.Pattern)))
			if err != nil || len(files) == 0 {
				t.Fatalf("no test files matching %s: %v", suite.Pattern, err)
			}
			for _, file := range files {
				if slices.Contains(suite.Bound, filepath.Base(file)) {
					continue
				}
				for _, test := range testcheck.Must(SerialTests(string(testcheck.Must(os.ReadFile(file))(t)), suite.Markers...))(t) {
					t.Errorf("%s: %s runs serially; call t.Parallel() first, or open with %q and the reason", filepath.ToSlash(file), test.Name, SerialMark)
				}
			}
		})
	}
	t.Run("browser tests", func(t *testing.T) {
		t.Parallel()
		holding := map[string]bool{}
		for _, file := range testcheck.Must(liveTree())(t).Files {
			if !file.Test || !bytes.Contains(file.Data, []byte("func "+clioptions.BrowserTestPrefix)) {
				continue
			}
			for _, test := range testcheck.Must(topLevelTests(string(file.Data)))(t) {
				if !strings.HasPrefix(test.Name, clioptions.BrowserTestPrefix) {
					continue
				}
				holding[path.Dir(file.Path)] = true
				if !test.parallel() && !strings.HasPrefix(strings.TrimSpace(test.body), SerialMark) {
					t.Errorf("%s: %s runs at the webui lane's serial tail and says not why; call t.Parallel() first, or open with %q and the process-wide state it changes", file.Path, test.Name, SerialMark)
				}
			}
		}
		if len(holding) == 0 {
			t.Fatalf("the checkout holds no browser test (%s)", clioptions.BrowserTestPrefix)
		}
		for _, directory := range slices.Sorted(maps.Keys(holding)) {
			if !slices.ContainsFunc(ParallelSuites, func(suite ParallelSuite) bool { return path.Dir(suite.Pattern) == directory }) {
				t.Errorf("%s holds browser tests, which the webui lane runs side by side, and is no parallel suite (ParallelSuites)", directory)
			}
		}
	})
}
