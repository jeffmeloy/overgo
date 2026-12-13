//go:build wholetree

package landing

import (
	"bytes"
	"go/build"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestTheGateRunsNoRealModelTest verifies that every package whose CycleTags
// test files call the card is run whole by a cycle lane so no tagged card test
// runs nowhere (SQA-619 removed the dataRootReaders AST walk so CPU real-model
// tests stay under reach-driven checks rather than hand-typed build tags).
func TestTheGateRunsNoRealModelTest(t *testing.T) {
	t.Parallel()
	repo := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	tagged := build.Default
	tagged.BuildTags = strings.Split(CycleTags, ",")
	run := map[string]bool{}
	for _, candidate := range testcheck.Must(RetestLanes(t.Context(), repo))(t) {
		if candidate.TestPrefix == "" {
			for _, pkg := range candidate.Packages {
				run[pkg] = true
			}
		}
	}
	for _, top := range []string{"internal", "cmd"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(repo, top), func(name string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() || !strings.HasSuffix(name, "_test.go") {
				return err
			}
			directory, file := filepath.Split(name)
			pattern := "./" + filepath.ToSlash(testcheck.Must(filepath.Rel(repo, filepath.Clean(directory)))(t))
			if run[pattern] || testcheck.Must(build.Default.MatchFile(directory, file))(t) || !testcheck.Must(tagged.MatchFile(directory, file))(t) {
				return nil
			}
			source := testcheck.Must(os.ReadFile(name))(t)
			if testCallsCard(source) {
				t.Errorf("%s/%s calls the card behind %s, and no cycle lane runs %s whole; its tests run nowhere", pattern, file, CycleTags, pattern)
			}
			return nil
		}))
	}
}

// testCallsCard says source, a test file's, imports a package of internal/cuda or opts into the card.
func testCallsCard(source []byte) bool {
	return bytes.Contains(source, []byte("overgo/internal/cuda/")) || bytes.Contains(source, []byte("OVERGO_CUDA_TEST"))
}
