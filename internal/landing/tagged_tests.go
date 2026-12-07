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

// taggedTestsInfo describes the Test* functions declared in files of a package
// that build only under a lane's tags.
type taggedTestsInfo struct {
	tests   []string
	hasInit bool
}

// taggedTestFunctions returns the Test* functions declared in *_test.go files
// of pkgPattern that build only when tags are active, along with whether any
// such file declares an init function.
func taggedTestFunctions(repo, pkgPattern string, tags []string) (taggedTestsInfo, error) {
	dir := filepath.Join(repo, filepath.FromSlash(strings.TrimPrefix(pkgPattern, "./")))
	entries, err := os.ReadDir(dir)
	if err != nil {
		return taggedTestsInfo{}, err
	}
	withTags, withoutTags := build.Default, build.Default
	withTags.BuildTags, withoutTags.BuildTags = tags, nil
	var info taggedTestsInfo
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
			return taggedTestsInfo{}, parseErr
		}
		for _, decl := range parsed.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Recv != nil || fn.Name == nil {
				continue
			}
			if fn.Name.Name == "init" {
				info.hasInit = true
				continue
			}
			if strings.HasPrefix(fn.Name.Name, "Test") && fn.Name.Name != "TestMain" {
				info.tests = append(info.tests, fn.Name.Name)
			}
		}
	}
	slices.Sort(info.tests)
	info.tests = slices.Compact(info.tests)
	return info, nil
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
