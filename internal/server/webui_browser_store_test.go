package server

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// browserJourneyModel is one model the browser journeys serve, as testdata/browser_journey.json lists it: the task it is
// activated for and its file or folder by name under the data root's models or checkpoints
// (dataroot.Roots.ResolveModelPath); a servable model also names the projector served with it and the folder whose
// model config it declares, where it has them.
type browserJourneyModel struct {
	Task      recipe.Task `json:"task"`
	Path      string      `json:"path"`
	Projector string      `json:"projector,omitzero"`
	Config    string      `json:"config,omitzero"`
}

// browserJourneyModels is the journey list.
func browserJourneyModels(t *testing.T) []browserJourneyModel {
	t.Helper()
	var listed []browserJourneyModel
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join("testdata", "browser_journey.json"), &listed))
	return listed
}

// browserJourneyStore makes the browser journeys' store: a data root of their own in which every model the journey list
// names is activated from its own files, read where they lie (activated.Inference, activated.Capability), and closed for
// the journey's own processes to open. The journeys had copied the live store's catalog into it
// (store-pins/browser-journey).
func browserJourneyStore(t *testing.T) dataroot.Roots {
	t.Helper()
	live := testcheck.Must(dataroot.Resolve())(t)
	roots, store := activated.Root(t)
	for _, model := range browserJourneyModels(t) {
		if model.Task == recipe.TaskInference {
			activated.Inference(t, store, live.ResolveModelPath(model.Path), live.ResolveModelPath(model.Projector), live.ResolveModelPath(model.Config))
		} else {
			activated.Capability(t, store, live.ResolveModelPath(model.Path), model.Task)
		}
	}
	testcheck.NoError(t, store.Close())
	return roots
}

// TestBrowserJourneyStoreIsBuiltFromFixtures holds the browser journeys' store to the models the journey list names,
// activated from their own files in a data root of the journeys' own (browserJourneyStore): every task a journey asks
// the catalog for, by its generationMode and serve calls, is listed, as are two servable models for the picker to switch
// between and one served with its projector, each named by a path under the data root's models or checkpoints. The
// journeys had copied the live store's catalog (store-pins/browser-journey).
func TestBrowserJourneyStoreIsBuiltFromFixtures(t *testing.T) {
	t.Parallel()
	listed := map[recipe.Task]bool{}
	servable, projected := 0, 0
	for _, model := range browserJourneyModels(t) {
		for _, path := range []string{model.Path, model.Projector, model.Config} {
			if path != "" && !filepath.IsLocal(path) {
				t.Errorf("the journey list names %q for a %s model, outside the data root's models and checkpoints", path, model.Task)
			}
		}
		listed[model.Task] = true
		if model.Task == recipe.TaskInference {
			servable++
			if model.Projector != "" {
				projected++
			}
		}
	}
	if servable < 2 || projected == 0 {
		t.Errorf("the journey list names %d servable models, %d with a projector; want two to switch between and one with its projector", servable, projected)
	}
	for _, journey := range []string{"webui_browser_firstrun_test.go", "webui_browser_real_use_test.go"} {
		syntax := testcheck.Must(parser.ParseFile(token.NewFileSet(), journey, nil, parser.SkipObjectResolution))(t)
		ast.Inspect(syntax, func(node ast.Node) bool {
			call, isCall := node.(*ast.CallExpr)
			if !isCall || len(call.Args) == 0 {
				return true
			}
			name, named := call.Fun.(*ast.Ident)
			literal, isLiteral := call.Args[0].(*ast.BasicLit)
			if named && isLiteral && literal.Kind == token.STRING && (name.Name == "generationMode" || name.Name == "serve") {
				if task := recipe.Task(testcheck.Must(strconv.Unquote(literal.Value))(t)); !listed[task] {
					t.Errorf("%s asks the catalog for a %s model the journey list does not name", journey, task)
				}
			}
			return true
		})
	}
}
