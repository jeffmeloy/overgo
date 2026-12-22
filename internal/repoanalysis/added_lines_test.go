package repoanalysis

import (
	"go/ast"
	"strings"
	"testing"

	"overgo/internal/gitauthority"
	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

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

// readAddedLines returns every line added by the working tree (tracked diffs
// against HEAD plus untracked files) in the git repository at root. A line
// whose only change is its whitespace is not added: gofmt re-indents the whole
// of an expression a change wraps (a package variable's initializer made a
// value at its first use, sync.OnceValue), and Go's meaning never rests on it.
func readAddedLines(t *testing.T, root string) addedLineSet {
	t.Helper()
	added := testcheck.Must(addedLines(t.Context(), root, "HEAD"))(t)
	statusOut := testcheck.Must(gitauthority.Query(t.Context(), root, "status", "--porcelain=v1", "-z", "--untracked-files=all"))(t)
	for _, entry := range testcheck.Must(ParseDirtyStatus(statusOut))(t) {
		if entry.IndexStatus == "?" {
			added[entry.Path] = fileAddedLines{all: true}
		}
	}
	return added
}

type sourceScan func(gosyntax.File, *ast.File) []int

func scanFixture(t *testing.T, name, text string, scan sourceScan) []int {
	t.Helper()
	source := fixtureSnapshot(t, map[string]string{name: text}).Files[0]
	return scan(source, testcheck.Must(source.Syntax())(t))
}

// A nil delta reports every site. The live checks share the checkout's
// parsed files while each fixture reads its current working tree.
func scanGoFiles(t *testing.T, root string, added addedLineSet, tests bool, scan sourceScan) (int, []lineSite) {
	t.Helper()
	var tree gosyntax.Snapshot
	if root == checkoutRoot {
		tree = testcheck.Must(liveTreeCmdFirst())(t)
	} else {
		tree = testcheck.Must(gosyntax.DiscoverGo(root, "cmd", "internal"))(t)
	}
	total := 0
	var sites []lineSite
	for _, source := range tree.Files {
		if source.Test != tests || strings.Contains(source.Path, "/testdata/") {
			continue
		}
		for _, line := range scan(source, testcheck.Must(source.Syntax())(t)) {
			total++
			if added == nil || added.has(source.Path, line) {
				sites = append(sites, lineSite{source.Path, line})
			}
		}
	}
	return total, sites
}
