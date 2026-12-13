package repoanalysis

import (
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// readWhole holds every Go file under each area of root as an added one, so a rule refuses every site there and not
// only one a change adds: an area once read stays read.
func readWhole(t *testing.T, root string, lines addedLineSet, areas ...string) {
	t.Helper()
	for _, area := range areas {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(root, filepath.FromSlash(area)), func(path string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() || !strings.HasSuffix(path, ".go") {
				return err
			}
			lines[filepath.ToSlash(testcheck.Must(filepath.Rel(root, path))(t))] = fileAddedLines{all: true}
			return nil
		}))
	}
}

// TestATestFailsOnTheErrorItAnswers refuses a test's error branch that passes the test on the failure it answers
// (exact-pins-by-environment/test-fallbacks): one that returns, skips, continues, or names the error only to log or
// print it or to skip, as a test of the tree had skipped its data root's absence, kept a hub's unread request from
// failing, and logged a symlink it could not make where it meant to cover it (78 such branches in 29 packages). A
// test's branch answers the error by failing the test, by handing the error on (a return, a send, an assignment, a call
// it is given to), by testing it (errors.Is), or by panicking or exiting failing. Every test file of the tree is read
// whole, so the tree holds none.
func TestATestFailsOnTheErrorItAnswers(t *testing.T) {
	t.Parallel()
	const fallbacks = `package p

import (
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"testing"

	"overgo/internal/testskip"
)

func TestRead(t *testing.T) {
	value, err := load()
	if err != nil {
		return
	}
	if err != nil {
		t.Logf("load: %v", err)
		return
	}
	if err != nil {
		t.Skip("no data: " + err.Error())
	}
	if err != nil {
		testskip.NotApplicable(t, err.Error())
	}
	if err != nil {
		fmt.Println(err)
	}
	for range items {
		if _, err := open(); err != nil {
			continue
		}
	}
	if decode(body) != nil {
		http.Error(w, "unreadable", http.StatusBadRequest)
	}
	if err != nil {
		os.Exit(0)
	}
	if err != nil {
		t.Fatal("the load failed")
	}
	if err != nil {
		t.Errorf("load: %v", err)
	}
	if err := check(value); errors.Is(err, fs.ErrNotExist) {
		t.Skip("no value to check")
	}
	if err != nil {
		failures <- err
	}
	if err != nil {
		last = err
	}
	if err != nil {
		os.Exit(2)
	}
	if err != nil {
		panic(err)
	}
}

func read() (string, error) {
	if err := load(); err != nil {
		return "", err
	}
	return "", nil
}
`
	fset := token.NewFileSet()
	parsed := testcheck.Must(parser.ParseFile(fset, "p_test.go", fallbacks, parser.SkipObjectResolution))(t)
	if got := unnamedErrorBranches(fset, parsed); !slices.Equal(got, []int{16, 19, 23, 26, 29, 33, 37, 40}) {
		t.Fatalf("the test's silent error branches are on lines %v, want the bare return, the logged return, the skip, the skip by kind, the print, the continued loop, the call's unnamed answer and the exit that succeeds: 16, 19, 23, 26, 29, 33, 37 and 40", got)
	}
	lines := addedLineSet{}
	readWhole(t, checkoutRoot, lines, "cmd", "internal")
	total, sites := scanGoFiles(t, checkoutRoot, lines, true, unnamedErrorBranches)
	t.Logf("%ssilent_test_error_branch=%d", testevidence.ShapeCountPrefix, total)
	for _, site := range sites {
		t.Errorf("%s:%d: the test answers an error without failing on it, which passes it on the failure it hides; fail the test, hand the error on, or test it (errors.Is)", site.file, site.line)
	}
}
