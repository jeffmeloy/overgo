//go:build wholetree

package landing

import (
	"bytes"
	"go/build"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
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

// crashHarnessTag builds overgodb's crash recorder and the tests it drives, which no lane runs: overgodb's durable
// operations test builds and runs them itself, in a go test of its own under this tag.
const crashHarnessTag = "crashpoints"

// TestEveryTestFileBuildsWhereARunBuildsIt holds every test file under cmd/ and internal/, outside testdata, to a
// build of a run of tests (laneBuildContexts), each run's tags alone, or to the crash harness's: a constraint no run
// builds holds its tests out of every run. Two files under //go:build models, a tag no run had built since the cycle
// lanes took modeltest, had stood with no run recorded (SQA-737).
func TestEveryTestFileBuildsWhereARunBuildsIt(t *testing.T) {
	t.Parallel()
	repo := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	runs := laneBuildContexts(t.Context())
	contexts := make([]build.Context, 0, len(runs)+1)
	for _, tags := range append(slices.Clone(runs), []string{crashHarnessTag}) {
		context := build.Default
		context.BuildTags = tags
		contexts = append(contexts, context)
	}
	for _, top := range []string{"internal", "cmd"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(repo, top), func(name string, entry fs.DirEntry, err error) error {
			// go builds no package under testdata, or a directory named with a leading dot or underscore.
			if err == nil && entry.IsDir() && (entry.Name() == "testdata" || strings.HasPrefix(entry.Name(), ".") || strings.HasPrefix(entry.Name(), "_")) {
				return fs.SkipDir
			}
			if err != nil || entry.IsDir() || !strings.HasSuffix(name, "_test.go") {
				return err
			}
			directory, file := filepath.Split(name)
			for _, context := range contexts {
				if testcheck.Must(context.MatchFile(directory, file))(t) {
					return nil
				}
			}
			t.Errorf("%s builds where no run of tests builds it, with none of %v alone: give it one run's tags", testcheck.Must(filepath.Rel(repo, name))(t), runs)
			return nil
		}))
	}
}

// testCallsCard says source, a test file's, imports a package of internal/cuda or opts into the card.
func testCallsCard(source []byte) bool {
	return bytes.Contains(source, []byte("overgo/internal/cuda/")) || bytes.Contains(source, []byte("OVERGO_CUDA_TEST"))
}
