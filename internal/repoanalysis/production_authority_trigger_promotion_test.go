package repoanalysis

import "go/ast"

const (
	runrecordImport       = "overgo/internal/runrecord"
	workflowruntimeImport = "overgo/internal/workflowruntime"
)

// auditTriggerAndPromotionAuthorities pins the constructors and callers that
// may originate execution causality or select production model artifacts.
// The audit is deliberately syntax-only: it is cheap enough to run for every
// candidate snapshot and conservative when a protected selector is ambiguous.
func auditTriggerAndPromotionAuthorities(sources []productionAuthoritySource, report *ProductionAuthorityReport) {
	causalConstructions := map[authoritySiteKey][]int{}
	modelPromotions := map[authoritySiteKey][]int{}

	for _, source := range sources {
		// Package-level initializers have no enclosing FuncDecl, but can still
		// construct protected values (and are particularly easy bypasses to
		// overlook in a call-site-only audit).
		for _, declaration := range source.SyntaxFile.Decls {
			if _, isFunction := declaration.(*ast.FuncDecl); isFunction {
				continue
			}
			ast.Inspect(declaration, func(node ast.Node) bool {
				literal, ok := node.(*ast.CompositeLit)
				if !ok || len(literal.Elts) == 0 {
					return true
				}
				typeRef := triggerPromotionTypeReference(source, literal.Type)
				if triggerPromotionTypeMatches(source, typeRef, runrecordImport, "internal/runrecord", "CausalContext") {
					recordAuthoritySite(causalConstructions, source, "<file>", literal.Pos())
				}
				return true
			})
		}
		for _, declaration := range source.SyntaxFile.Decls {
			function, ok := declaration.(*ast.FuncDecl)
			if !ok || function.Body == nil {
				continue
			}
			functionName := authorityFunctionName(function)
			locals := triggerPromotionLocalTypes(source, function)
			ast.Inspect(function.Body, func(node ast.Node) bool {
				switch typed := node.(type) {
				case *ast.CompositeLit:
					if len(typed.Elts) == 0 {
						return true
					}
					typeRef := triggerPromotionTypeReference(source, typed.Type)
					if triggerPromotionTypeMatches(source, typeRef, runrecordImport, "internal/runrecord", "CausalContext") {
						recordAuthoritySite(causalConstructions, source, functionName, typed.Pos())
					}
				case *ast.SelectorExpr:
					if typed.Sel.Name == "Promote" && triggerPromotionIdentName(typed.X) == "session" &&
						triggerPromotionTypeMatches(source, triggerPromotionExpressionType(source, typed.X, locals), workflowruntimeImport, "internal/workflowruntime", "ModelBuildSession") {
						recordAuthoritySite(modelPromotions, source, functionName, typed.Sel.Pos())
					}
				}
				return true
			})
		}
	}

	verifyAuthoritySites(report, "trigger", "runrecord.CausalContext construction", causalConstructions, nil)
	verifyAuthoritySites(report, "promotion", "workflowruntime.ModelBuildSession.Promote", modelPromotions, []authorityAllowance{
		{File: "internal/workflowruntime/model_builder.go", Function: "ExecuteModelBuild", Count: oneAuthoritySite},
	})
}

type triggerPromotionType struct {
	Import string
	Name   string
}

func triggerPromotionLocalTypes(source productionAuthoritySource, function *ast.FuncDecl) map[string]triggerPromotionType {
	locals := map[string]triggerPromotionType{}
	if function.Type.Params != nil {
		for _, field := range function.Type.Params.List {
			typeRef := triggerPromotionTypeReference(source, field.Type)
			for _, name := range field.Names {
				locals[name.Name] = typeRef
			}
		}
	}
	ast.Inspect(function.Body, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.DeclStmt:
			declaration, ok := typed.Decl.(*ast.GenDecl)
			if !ok {
				return true
			}
			for _, spec := range declaration.Specs {
				value, ok := spec.(*ast.ValueSpec)
				if !ok {
					continue
				}
				for index, name := range value.Names {
					if value.Type != nil {
						locals[name.Name] = triggerPromotionTypeReference(source, value.Type)
					} else if index < len(value.Values) {
						locals[name.Name] = triggerPromotionExpressionType(source, value.Values[index], locals)
					}
				}
			}
		case *ast.AssignStmt:
			if typed.Tok.String() != ":=" {
				return true
			}
			for index, target := range typed.Lhs {
				name, ok := target.(*ast.Ident)
				if ok && index < len(typed.Rhs) {
					locals[name.Name] = triggerPromotionExpressionType(source, typed.Rhs[index], locals)
				}
			}
		}
		return true
	})
	return locals
}

func triggerPromotionTypeReference(source productionAuthoritySource, expression ast.Expr) triggerPromotionType {
	switch typed := expression.(type) {
	case *ast.Ident:
		return triggerPromotionType{Name: typed.Name}
	case *ast.SelectorExpr:
		return triggerPromotionType{Import: authoritySelectorImport(source, typed), Name: typed.Sel.Name}
	case *ast.StarExpr:
		return triggerPromotionTypeReference(source, typed.X)
	case *ast.IndexExpr:
		return triggerPromotionTypeReference(source, typed.X)
	case *ast.IndexListExpr:
		return triggerPromotionTypeReference(source, typed.X)
	default:
		return triggerPromotionType{}
	}
}

func triggerPromotionExpressionType(
	source productionAuthoritySource,
	expression ast.Expr,
	locals map[string]triggerPromotionType,
) triggerPromotionType {
	switch typed := expression.(type) {
	case *ast.Ident:
		return locals[typed.Name]
	case *ast.CompositeLit:
		return triggerPromotionTypeReference(source, typed.Type)
	case *ast.ParenExpr:
		return triggerPromotionExpressionType(source, typed.X, locals)
	case *ast.UnaryExpr:
		return triggerPromotionExpressionType(source, typed.X, locals)
	case *ast.CallExpr:
		return triggerPromotionTypeReference(source, typed.Fun)
	default:
		return triggerPromotionType{}
	}
}

func triggerPromotionTypeMatches(
	source productionAuthoritySource,
	typeRef triggerPromotionType,
	importPath, owner, name string,
) bool {
	if typeRef.Name != name {
		return false
	}
	return typeRef.Import == importPath || (typeRef.Import == "" && source.Package == owner)
}

func triggerPromotionIdentName(expression ast.Expr) string {
	identifier, _ := expression.(*ast.Ident)
	if identifier == nil {
		return ""
	}
	return identifier.Name
}
