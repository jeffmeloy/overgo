package repoanalysis

import (
	"go/ast"
	"go/token"
	"maps"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// TestNoOtherPackageReadsADriveLetter holds Windows drive-path recognition and
// mapping to internal/artifact alone: no production Go file outside
// internal/artifact may inspect a path's drive-letter colon or construct a
// drive-letter prefix (":/" or ":\").
func TestNoOtherPackageReadsADriveLetter(t *testing.T) {
	t.Parallel()
	for _, violation := range driveLetterViolations(t, testcheck.Must(liveTree())(t)) {
		t.Error(violation)
	}
}

func driveLetterViolations(t *testing.T, tree gosyntax.Snapshot) []string {
	t.Helper()
	var violations []string
	for _, source := range tree.Files {
		rel := source.Path
		if source.Test || strings.HasPrefix(rel, "internal/artifact/") {
			continue
		}
		file := testcheck.Must(source.Syntax())(t)
		ast.Inspect(file, func(node ast.Node) bool {
			switch typed := node.(type) {
			case *ast.BinaryExpr:
				if (typed.Op == token.EQL || typed.Op == token.NEQ) && (isDriveColonIndex(typed.X, typed.Y) || isDriveColonIndex(typed.Y, typed.X)) {
					violations = append(violations, rel+":"+strconv.Itoa(source.Line(typed.Pos()))+": inspects drive-letter colon outside internal/artifact")
				}
			case *ast.BasicLit:
				if typed.Kind == token.STRING && (typed.Value == `":/"` || typed.Value == `":\\"` || typed.Value == "`:\\`") {
					violations = append(violations, rel+":"+strconv.Itoa(source.Line(typed.Pos()))+": writes Windows drive prefix "+typed.Value+" outside internal/artifact")
				}
			}
			return true
		})
	}
	return violations
}

func TestDriveLetterOwnershipExcludesScratch(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	const inspect = "package probe\nfunc drive(p string) bool {return p[1] == ':' || ':' != p[1]}\n"
	for _, path := range []string{"internal/artifact/drive.go", "tmp/copy/internal/artifact/drive.go", "internal/probe/check_test.go", "internal/probe/testdata/sample.go", "internal/probe/check.go"} {
		testcheck.WriteTextFile(t, root, path, inspect)
	}
	testcheck.WriteTextFile(t, root, "cmd/probe/prefix.go", `package main
const slash, backslash = ":/", ":\\"
`)
	tree := testcheck.Must(gosyntax.DiscoverGo(root, "internal", "cmd"))(t)
	found := driveLetterViolations(t, tree)
	sites := map[string]int{}
	for _, message := range found {
		path, _, _ := strings.Cut(message, ": ")
		sites[path]++
	}
	if !maps.Equal(sites, map[string]int{"internal/probe/check.go:2": 2, "cmd/probe/prefix.go:2": 2}) {
		t.Fatalf("unexpected drive checks %v", found)
	}
}

func isDriveColonIndex(indexNode, litNode ast.Expr) bool {
	idx, ok := indexNode.(*ast.IndexExpr)
	if !ok {
		return false
	}
	indexLit, ok := idx.Index.(*ast.BasicLit)
	if !ok || indexLit.Kind != token.INT || indexLit.Value != "1" {
		return false
	}
	charLit, ok := litNode.(*ast.BasicLit)
	return ok && charLit.Kind == token.CHAR && charLit.Value == "':'"
}
