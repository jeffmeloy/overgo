package repoanalysis

import (
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

type fileAddedLines struct {
	all   bool
	lines map[int]bool
}

type addedLineSet map[string]fileAddedLines

func (s addedLineSet) has(rel string, line int) bool {
	entry, ok := s[rel]
	if !ok {
		return false
	}
	return entry.all || entry.lines[line]
}

func (s addedLineSet) hasAny(rel string, startLine, endLine int) bool {
	entry, ok := s[rel]
	if !ok {
		return false
	}
	if entry.all {
		return true
	}
	for line := startLine; line <= endLine; line++ {
		if entry.lines[line] {
			return true
		}
	}
	return false
}

// parseAddedDiff extracts added line numbers per relative path from `git diff --unified=0`; a hunk header it cannot
// read fails the test, as one passed over would hide the lines it adds from every added-line rule.
func parseAddedDiff(t *testing.T, diff string) addedLineSet {
	t.Helper()
	added := addedLineSet{}
	current := ""
	for line := range strings.Lines(diff) {
		line = strings.TrimRight(line, "\r\n")
		switch {
		case strings.HasPrefix(line, "+++ b/"):
			current = strings.TrimPrefix(line, "+++ b/")
		case strings.HasPrefix(line, "+++ "):
			current = ""
		case strings.HasPrefix(line, "@@ ") && current != "":
			_, rest, ok := strings.Cut(line, "+")
			span, _, _ := strings.Cut(rest, " ")
			startStr, countStr, hasCount := strings.Cut(span, ",")
			start, err := strconv.Atoi(startStr)
			count := 1
			if hasCount && err == nil {
				count, err = strconv.Atoi(countStr)
			}
			if !ok || err != nil {
				t.Fatalf("git diff's hunk header %q cannot be read: %v", line, err)
			}
			if count <= 0 {
				continue
			}
			entry := added[current]
			if entry.lines == nil {
				entry.lines = map[int]bool{}
			}
			for n := start; n < start+count; n++ {
				entry.lines[n] = true
			}
			added[current] = entry
		}
	}
	return added
}

// readAddedLines returns every line added by the working tree (tracked diffs
// against HEAD plus untracked files) in the git repository at root. A line
// whose only change is its whitespace is not added: gofmt re-indents the whole
// of an expression a change wraps (a package variable's initializer made a
// value at its first use, sync.OnceValue), and Go's meaning never rests on it.
func readAddedLines(t *testing.T, root string) addedLineSet {
	t.Helper()
	diffOut := testcheck.Must(exec.Command("git", "-C", root, "diff", "--no-ext-diff", "--no-color", "--src-prefix=a/", "--dst-prefix=b/", "--unified=0", "--ignore-space-change", "HEAD").Output())(t)
	added := parseAddedDiff(t, string(diffOut))
	statusOut := testcheck.Must(exec.Command("git", "-C", root, "status", "--porcelain=v1", "-z", "--untracked-files=all").Output())(t)
	for _, entry := range testcheck.Must(ParseDirtyStatus(statusOut))(t) {
		if entry.IndexStatus == "?" {
			added[entry.Path] = fileAddedLines{all: true}
		}
	}
	return added
}

type lineSite struct {
	file string
	line int
}

// scanGoFiles walks the Go files under cmd/ and internal/ in root (excluding testdata), the *_test.go files where tests
// is set and the others where not, and collects every line reported by scan, returning the whole-tree total and those
// falling on lines in added.
func scanGoFiles(t *testing.T, root string, added addedLineSet, tests bool, scan func(*token.FileSet, *ast.File) []int) (total int, addedSites []lineSite) {
	t.Helper()
	for _, top := range []string{"cmd", "internal"} {
		topDir := filepath.Join(root, top)
		// A tree a test builds of its own may hold one of the two alone.
		if _, err := os.Stat(topDir); errors.Is(err, fs.ErrNotExist) {
			continue
		}
		testcheck.NoError(t, filepath.WalkDir(topDir, func(full string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() || !strings.HasSuffix(full, ".go") || strings.HasSuffix(full, "_test.go") != tests || strings.Contains(filepath.ToSlash(full), "/testdata/") {
				return err
			}
			source, err := os.ReadFile(full)
			if err != nil {
				return err
			}
			fset := token.NewFileSet()
			file, err := parser.ParseFile(fset, full, source, parser.SkipObjectResolution)
			if err != nil {
				return err
			}
			rel := filepath.ToSlash(testcheck.Must(filepath.Rel(root, full))(t))
			for _, line := range scan(fset, file) {
				total++
				if added.has(rel, line) {
					addedSites = append(addedSites, lineSite{file: rel, line: line})
				}
			}
			return nil
		}))
	}
	return total, addedSites
}
