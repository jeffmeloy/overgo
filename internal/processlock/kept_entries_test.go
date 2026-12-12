package processlock

import (
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestEveryStateEntryIsKept holds every entry this package declares to keptEntries or keptTrunkEntries, which Kept reads: an entry left
// out is no process's, and cmd/loop -leftovers would remove what a process keeps there. The entries are literals,
// named once more in keptEntries, so a change of one reaches only what names it (SQA-700).
func TestEveryStateEntryIsKept(t *testing.T) {
	t.Parallel()
	parsed := testcheck.Must(parser.ParseFile(token.NewFileSet(), "entries.go", nil, parser.SkipObjectResolution))(t)
	var declared, listed []string
	ast.Inspect(parsed, func(node ast.Node) bool {
		spec, isValue := node.(*ast.ValueSpec)
		if !isValue || len(spec.Values) != 1 {
			return true
		}
		literal, isLiteral := spec.Values[0].(*ast.CompositeLit)
		if !isLiteral {
			return true
		}
		switch typed := literal.Type.(type) {
		case *ast.Ident:
			if typed.Name == "StateEntry" || typed.Name == "TrunkEntry" {
				declared = append(declared, spec.Names[0].Name)
			}
		case *ast.ArrayType:
			if name := spec.Names[0].Name; name == "keptEntries" || name == "keptTrunkEntries" {
				for _, element := range literal.Elts {
					if identifier, isIdentifier := element.(*ast.Ident); isIdentifier {
						listed = append(listed, identifier.Name)
					}
				}
			}
		}
		return true
	})
	slices.Sort(declared)
	slices.Sort(listed)
	if len(declared) == 0 || !slices.Equal(declared, listed) || len(keptEntries)+len(keptTrunkEntries) != len(listed) {
		t.Errorf("the entries declared are %v and keptEntries names %v; want every declared entry kept once, which cmd/loop -leftovers would otherwise remove", declared, listed)
	}
}
