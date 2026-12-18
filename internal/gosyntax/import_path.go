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

// ReceiverType returns the declared receiver name beneath pointers and type arguments.
func ReceiverType(expression ast.Expr) string {
	switch value := expression.(type) {
	case *ast.Ident:
		return value.Name
	case *ast.IndexExpr:
		return ReceiverType(value.X)
	case *ast.IndexListExpr:
		return ReceiverType(value.X)
	case *ast.ParenExpr:
		return ReceiverType(value.X)
	case *ast.StarExpr:
		return ReceiverType(value.X)
	default:
		return ""
	}
}

// FunctionName qualifies a method by its receiver type.
func FunctionName(function *ast.FuncDecl) string {
	if function.Recv != nil && len(function.Recv.List) != 0 {
		if receiver := ReceiverType(function.Recv.List[0].Type); receiver != "" {
			return receiver + "." + function.Name.Name
		}
	}
	return function.Name.Name
}
