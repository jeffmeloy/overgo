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

// TaggedTests are the tests, examples and fuzz targets go test runs on their own (testFunction, no benchmark) that the
// test files of the package pkg in the checkout at repo declare in files that build only under tags: the tests a lane
// run with those tags owns, where the untagged tests beside them are the native test stage's (SQA-664: the re-test
// listed every test go test -list names under the tags, 2,150 untagged among the models lane's 2,550, and 165 browser
// tests that skip outside their lane, so no run of the lane could pass them all). The gate's lanes and the re-test read
// the same list.
func TaggedTests(repo, pkg string, tags []string) ([]string, error) {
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
		if baseErr != nil || without {
			continue
		}
		parsed, parseErr := parser.ParseFile(fset, filepath.Join(dir, entry.Name()), nil, parser.SkipObjectResolution)
		if parseErr != nil {
			return nil, parseErr
		}
		for _, decl := range parsed.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if ok && fn.Recv == nil && testFunction(fn.Name.Name) && !strings.HasPrefix(fn.Name.Name, "Benchmark") {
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
