package gosyntax

import (
	"fmt"
	"go/ast"
	"go/token"
	"strconv"
)

// ImportPath is the path an import names (Unquoted).
func ImportPath(spec *ast.ImportSpec) string { return Unquoted(spec.Path) }

// Unquoted is the text of a parsed string literal. The parser admits only a string literal that unquotes, so a literal
// that does not, or one of another kind, is no parsed file's string: it panics, as a broken parse would.
func Unquoted(literal *ast.BasicLit) string {
	text, err := strconv.Unquote(literal.Value)
	if err != nil || literal.Kind != token.STRING {
		panic(fmt.Sprintf("gosyntax: the literal %s is no string a parse gives: %v", literal.Value, err))
	}
	return text
}
