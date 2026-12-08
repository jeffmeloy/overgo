package landing

import (
	"bytes"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// laneTests are the tests, examples and fuzz targets go test runs on their own (testFunction, no benchmark) that a lane
// run with tags owns in the package pkg of the checkout at repo: with a prefix, the lane's -run naming its tests by
// name, those of that name in every test file the tags build (the model-journey lane's TestModelJourney tests, tagged
// or not, SQA-665); without one, those declared in files that build only under the tags, where the untagged tests
// beside them are the native test stage's (SQA-664: the re-test listed every test go test -list names under the tags,
// 2,150 untagged among the models lane's 2,550, and 165 browser tests that skip outside their lane, so no run of the
// lane could pass them all); with neither, every test the package's files declare (the real-data lane's, which names its
// tests itself). The gate's lanes and the re-test read the same list (CycleLane.Tests).
func laneTests(repo, pkg string, tags []string, prefix string) ([]string, error) {
	dir := filepath.Join(repo, filepath.FromSlash(strings.TrimPrefix(pkg, "./")))
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	withTags, withoutTags := build.Default, build.Default
	withTags.BuildTags, withoutTags.BuildTags = tags, nil
	var tests []string
	fset := token.NewFileSet()
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		with, matchErr := withTags.MatchFile(dir, entry.Name())
		if matchErr != nil || !with {
			continue
		}
		without, baseErr := withoutTags.MatchFile(dir, entry.Name())
		if baseErr != nil || without && prefix == "" && len(tags) > 0 {
			continue
		}
		parsed, parseErr := parser.ParseFile(fset, filepath.Join(dir, entry.Name()), nil, parser.SkipObjectResolution)
		if parseErr != nil {
			return nil, parseErr
		}
		for _, decl := range parsed.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if ok && fn.Recv == nil && testFunction(fn.Name.Name) && !strings.HasPrefix(fn.Name.Name, "Benchmark") && strings.HasPrefix(fn.Name.Name, prefix) {
				tests = append(tests, fn.Name.Name)
			}
		}
	}
	slices.Sort(tests)
	return slices.Compact(tests), nil
}

// testEventLogger streams top-level run, pass, and fail lines from go test
// -json output onto log as tests execute, so long card lanes report progress.
type testEventLogger struct {
	lane string
	log  io.Writer
	buf  bytes.Buffer
}

// Write parses complete JSON lines from p and emits progress lines to log.
func (w *testEventLogger) Write(p []byte) (int, error) {
	if w.log == nil {
		return len(p), nil
	}
	w.buf.Write(p)
	for {
		data := w.buf.Bytes()
		newline := bytes.IndexByte(data, '\n')
		if newline < 0 {
			break
		}
		line := bytes.TrimSpace(data[:newline])
		w.buf.Next(newline + 1)
		if len(line) == 0 {
			continue
		}
		var event struct {
			Action  string  `json:"Action"`
			Package string  `json:"Package"`
			Test    string  `json:"Test"`
			Elapsed float64 `json:"Elapsed"`
		}
		if json.Unmarshal(line, &event) != nil || event.Test == "" || strings.Contains(event.Test, "/") {
			continue
		}
		switch event.Action {
		case "run":
			fmt.Fprintf(w.log, "land: %s: run %s %s\n", w.lane, event.Package, event.Test)
		case "pass", "fail":
			fmt.Fprintf(w.log, "land: %s: %s %s %s (%.1fs)\n", w.lane, event.Action, event.Package, event.Test, event.Elapsed)
		}
	}
	return len(p), nil
}
