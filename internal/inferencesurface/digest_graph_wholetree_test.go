//go:build wholetree

// The digest graph check reads every production Go source of the module, so go test would key this package's suite on
// the whole tree: built apart, it runs in the landing's invariants stage (SQA-721).

package inferencesurface

import (
	"go/scanner"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestEveryCodeIdentityReadsOneDigestGraph holds the module to one package graph, the one internal/gosource lists:
// production Go asks the go tool for a dependency closure (-deps) only in internal/gosource, and callers read that
// graph through gosource.ListGraph or gosource.HostBuildClosure without pinning a hand-kept map of caller packages.
func TestEveryCodeIdentityReadsOneDigestGraph(t *testing.T) {
	t.Parallel()
	root := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	readers := 0
	for _, tree := range []string{"cmd", "internal"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(root, tree), func(path string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return err
			}
			directory := filepath.ToSlash(testcheck.Must(filepath.Rel(root, filepath.Dir(path)))(t))
			source := testcheck.Must(os.ReadFile(path))(t)
			var words scanner.Scanner
			words.Init(token.NewFileSet().AddFile(path, -1, len(source)), source, nil, 0)
			for _, kind, literal := words.Scan(); kind != token.EOF; _, kind, literal = words.Scan() {
				if directory != "internal/gosource" && kind == token.IDENT && (literal == "ListGraph" || literal == "HostBuildClosure") {
					readers++
				}
				if text, _ := strconv.Unquote(literal); kind == token.STRING && text == "-deps" && directory != "internal/gosource" {
					t.Errorf("%s asks the go tool for a closure of its own; read gosource.ListGraph", filepath.ToSlash(testcheck.Must(filepath.Rel(root, path))(t)))
				}
			}
			return nil
		}))
	}
	if readers == 0 {
		t.Error("no production package outside internal/gosource reads the package graph through gosource.ListGraph or gosource.HostBuildClosure")
	}
}
