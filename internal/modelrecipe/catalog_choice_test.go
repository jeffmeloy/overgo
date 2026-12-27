package modelrecipe

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/workflowrecipe"
)

// Only definitionCatalog chooses among inference, workflow and the full model catalog.
func TestOneCatalogForEachTask(t *testing.T) {
	t.Parallel()
	inference := definitionCatalog(recipe.Definition{Task: recipe.TaskInference})
	for _, id := range []recipe.ModuleID{ModuleCompileModelPlan, ModuleCompileDecodePlan, ModuleForwardTokens, ModuleRemoteRelay} {
		got, ok := inference.Module(id)
		want, registered := catalog().Module(id)
		if !ok || !registered || !reflect.DeepEqual(got, want) {
			t.Errorf("inference and full catalog disagree about %s", id)
		}
	}
	if _, found := inference.Module(ModuleCaptureRepresentation); found {
		t.Error("inference constructed the representation bridge")
	}
	bridge := []recipe.Node{{ID: "capture", Module: ModuleCaptureRepresentation}}
	for _, choice := range []struct {
		task  recipe.Task
		nodes []recipe.Node
		want  *recipe.Catalog
	}{
		{recipe.TaskInference, nil, inference},
		{recipe.TaskGeneration, nil, catalog()},
		{recipe.TaskImageGen, nil, catalog()},
		{recipe.TaskTranscription, nil, catalog()},
		{recipe.TaskProjection, nil, workflowrecipe.Catalog()},
		{recipe.TaskTraining, nil, workflowrecipe.Catalog()},
		{recipe.TaskProjection, bridge, catalog()},
	} {
		if got := definitionCatalog(recipe.Definition{Task: choice.task, Nodes: choice.nodes}); got != choice.want {
			t.Errorf("a %s recipe (bridge %t) takes the other catalog", choice.task, choice.nodes != nil)
		}
	}
	for _, name := range testcheck.Must(filepath.Glob("*.go"))(t) {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		parsed := testcheck.Must(parser.ParseFile(token.NewFileSet(), name, testcheck.Must(os.ReadFile(name))(t), parser.SkipObjectResolution))(t)
		for _, declaration := range parsed.Decls {
			function, isFunction := declaration.(*ast.FuncDecl)
			if !isFunction || function.Name.Name == "definitionCatalog" {
				continue
			}
			ast.Inspect(function, func(node ast.Node) bool {
				if call, ok := node.(*ast.CallExpr); ok {
					if callee, ok := call.Fun.(*ast.Ident); ok && (callee.Name == "catalog" || callee.Name == "inferenceCatalog") {
						t.Errorf("%s: %s chooses %s outside definitionCatalog", name, function.Name.Name, callee.Name)
					}
				}
				if selector, isSelector := node.(*ast.SelectorExpr); isSelector && selector.Sel.Name == "Catalog" {
					if owner, isIdent := selector.X.(*ast.Ident); isIdent && owner.Name == "workflowrecipe" {
						t.Errorf("%s: %s names the workflow's catalog; choose it through definitionCatalog", name, function.Name.Name)
					}
				}
				return true
			})
		}
	}
}
