package repoanalysis

import "go/ast"

const (
	agentToolPackage = "internal/agenttool"
	agentToolImport  = "overgo/internal/agenttool"
)

// inspectProductionAuthoritySource visits each node of a production source with the name of the function it is in.
func inspectProductionAuthoritySource(source productionAuthoritySource, visit func(string, ast.Node)) {
	for _, declaration := range source.SyntaxFile.Decls {
		function, ok := declaration.(*ast.FuncDecl)
		name := "<file>"
		if ok {
			name = authorityFunctionName(function)
		}
		ast.Inspect(declaration, func(node ast.Node) bool {
			if node != nil {
				visit(name, node)
			}
			return true
		})
	}
}

func sourceImportsAuthority(source productionAuthoritySource, importPath string) bool {
	for _, imported := range source.Imports {
		if imported == importPath {
			return true
		}
	}
	return false
}
