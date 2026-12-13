package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// readsLiveStore says a test file's source reads the live store, as its syntax says, or why it cannot be parsed: it calls overgodbtest.LiveStore,
// or it hands a call the live store's path, the Store of the live data root's folders (a value a call of
// dataroot.Resolve made) or a name bound to it, other than a call that reads the path alone (its parent, its name, a
// stat) or the test's own report of it; folders a test builds of its own (dataroot.ForBase) are none. The rule had
// matched a store opener's text with .Store inside its parentheses, and missed 15 files that named the store first and
// opened it after, two of them writing it (SQA-719).
func readsLiveStore(source string) (bool, error) {
	parsed, err := parser.ParseFile(token.NewFileSet(), "", source, parser.SkipObjectResolution)
	if err != nil {
		return false, err
	}
	named := func(call *ast.CallExpr, owner string, names ...string) bool {
		selector, isSelector := ast.Unparen(call.Fun).(*ast.SelectorExpr)
		if !isSelector {
			return false
		}
		packaged, isIdent := selector.X.(*ast.Ident)
		return isIdent && packaged.Name == owner && (len(names) == 0 || slices.Contains(names, selector.Sel.Name))
	}
	calls := func(node ast.Node, owner, name string) bool {
		found := false
		ast.Inspect(node, func(node ast.Node) bool {
			if call, isCall := node.(*ast.CallExpr); isCall && named(call, owner, name) {
				found = true
			}
			return !found
		})
		return found
	}
	if calls(parsed, "overgodbtest", "LiveStore") {
		return true, nil
	}
	// roots are the names bound to the live data root's folders, and stores the names bound to its store's path.
	roots, stores := map[string]bool{}, map[string]bool{}
	live := func(expression ast.Expr) bool {
		if name, isIdent := expression.(*ast.Ident); isIdent {
			return stores[name.Name]
		}
		selector, isSelector := expression.(*ast.SelectorExpr)
		if !isSelector || selector.Sel.Name != "Store" {
			return false
		}
		name, isIdent := selector.X.(*ast.Ident)
		return isIdent && roots[name.Name] || calls(selector.X, "dataroot", "Resolve")
	}
	bindings := func(bind func(value ast.Expr) bool) map[string]bool {
		bound := map[string]bool{}
		ast.Inspect(parsed, func(node ast.Node) bool {
			switch typed := node.(type) {
			case *ast.AssignStmt:
				for index, value := range typed.Rhs {
					if name, isIdent := typed.Lhs[min(index, len(typed.Lhs)-1)].(*ast.Ident); isIdent && bind(value) {
						bound[name.Name] = true
					}
				}
			case *ast.ValueSpec:
				for index, value := range typed.Values {
					if bind(value) {
						bound[typed.Names[min(index, len(typed.Names)-1)].Name] = true
					}
				}
			}
			return true
		})
		return bound
	}
	roots = bindings(func(value ast.Expr) bool { return calls(value, "dataroot", "Resolve") })
	stores = bindings(live)
	// pathOnly reads a path and not what is at it; reported is the test's own report.
	pathOnly := func(call *ast.CallExpr) bool {
		return named(call, "filepath", "Dir", "Base") || named(call, "os", "Stat", "Lstat") ||
			named(call, "t", "Log", "Logf", "Error", "Errorf", "Fatal", "Fatalf", "Skip", "Skipf")
	}
	reads := false
	ast.Inspect(parsed, func(node ast.Node) bool {
		call, isCall := node.(*ast.CallExpr)
		switch {
		case reads:
			return false
		case !isCall:
			return true
		case pathOnly(call):
			return false
		}
		for _, argument := range call.Args {
			ast.Inspect(argument, func(node ast.Node) bool {
				if inner, isCall := node.(*ast.CallExpr); isCall && pathOnly(inner) {
					return false
				}
				if expression, isExpression := node.(ast.Expr); isExpression && live(expression) {
					reads = true
				}
				return !reads
			})
		}
		return !reads
	})
	return reads, nil
}

// liveStoreInputs are the test files that still read the live store (readsLiveStore), each with what it reads there.
// store-pins/mixed moved the rest to the folders' own files and stores of their own, or deleted them where the store's
// reading was their only value; these wait on a change outside a test: their frozen inputs placed under the data root's
// references, a producer that writes the store moved out of its test, a store of the test's own activated as the live
// one is, the browser journey's store prepared without the live one, or a reason to load real weights.
var liveStoreInputs = map[string]string{
	"internal/latentvideo/frozen_generation_cuda_test.go":      "the frozen Wan and LiveEdit requests, 11 to 22 MB each, read from the store's content",
	"internal/mediacapability/frozen_krea_cuda_test.go":        "the frozen Krea requests, read from the store's content",
	"internal/sensenovarecipe/frozen_generation_cuda_test.go":  "the frozen SenseNova requests, read from the store's content",
	"cmd/evaluate/reader_model_test.go":                        "Unlimited-OCR's active projection and recipe, which the reader opens through",
	"cmd/evaluate/render_mp4_model_test.go":                    "Self-Forcing's active recipe and verified request, rendering into the live store",
	"cmd/evaluate/judge_residency_model_test.go":               "Self-Forcing's active recipe and verified request, rendering into the live store",
	"internal/audioparity/reference_roots_test.go":             "the reference store it hands the CPU acceptances, and the retained alignment annotation located there",
	"internal/audioparity/second_asr_test.go":                  "the second ASR's captures and their tensors, kept as store content",
	"internal/evaluation/flashnext_long_context_model_test.go": "Flash-Next's activation and projector, served by a server over the live store",
	"internal/server/e4b_resource_test.go":                     "E4B's activation and locations, and a publication its switch writes into the live store",
	"internal/server/e4b_modalities_test.go":                   "E4B's activation and locations, the protocol producer validate -run publishes through",
	"internal/server/webui_browser_library_validation_test.go": "the browser journey's store, prepared from the live one",
	"internal/server/webui_browser_preparation_test.go":        "the browser journey's store, prepared from the live one",
	"internal/server/webui_served_projector_test.go":           "the smallest declared projector in the live store's catalog, served by a server over the live store",
	// Each reads its model's location there, and loads real weights with no reason TestOnlyANumericCheckLoadsRealWeights
	// recognizes: a change that moves it to the model's own path touches it, and owes it a recorded reference or a tiny
	// fixture first.
	"internal/hybridtrain/served_nine_b_model_test.go":          "the 9B's activation, served against the host reference",
	"internal/inference/continuation_score_model_test.go":       "the smallest local servable GGUF in the live store's catalog",
	"internal/mediacapability/activity_detection_model_test.go": "FireRedVAD's registered directory",
	"internal/server/generation_store_workspace_model_test.go":  "the live store's media activations and the oscillator's location",
}

// TestTheLiveStoreIsFoundByWhatATestHandsACall holds readsLiveStore to the live store's path handed to a call (SQA-719):
// through a name bound to the resolved folders or to their store, or a resolution chained, a store opened after its
// path is named among them; and not its parent, name or stat, the test's report of it, a comparison, or folders a test
// builds of its own or a store of its own opened beside them. It holds what TestAStoreOpenedFromTheDataRootIsALiveStoreRead
// held of the rule's text (SQA-701) as well.
func TestTheLiveStoreIsFoundByWhatATestHandsACall(t *testing.T) {
	t.Parallel()
	for body, want := range map[string]bool{
		"roots, _ := dataroot.Resolve()\n\tstore := roots.Store\n\t_, _ = overgodb.Open(store)":         true,
		"roots := testcheck.Must(dataroot.Resolve())(t)\n\t_ = overgodbtest.Create(t, roots.Store)":     true,
		"_, _ = overgodb.Open(testcheck.Must(dataroot.Resolve())(t).Store)":                             true,
		"roots, _ := dataroot.Resolve()\n\t_, _ = os.ReadFile(filepath.Join(roots.Store, \"journal\"))": true,
		"_ = overgodbtest.LiveStore(t)": true,
		"roots, _ := dataroot.Resolve()\n\t_, _ = os.Stat(roots.Store)\n\tt.Logf(\"%s\", roots.Store)": false,
		"roots, _ := dataroot.Resolve()\n\t_ = dataroot.ForBase(filepath.Dir(roots.Store))":            false,
		"roots, _ := dataroot.Resolve()\n\tif roots.Store == \"\" {\n\t\tt.Skip()\n\t}":                false,
		"roots := dataroot.ForBase(t.TempDir())\n\t_, _ = overgodb.Open(roots.Store)":                  false,
		"roots, _ := dataroot.Resolve()\n\t_ = overgodbtest.Open(t, t.TempDir())":                      false,
		"roots, _ := dataroot.Resolve()\n\t_ = roots.ResolveModelPath(\"x\")":                          false,
	} {
		source := "package p\n\nfunc TestP(t *testing.T) {\n\t" + body + "\n}\n"
		if got := testcheck.Must(readsLiveStore(source))(t); got != want {
			t.Errorf("a test whose body is\n\t%s\nreads the live store: %t; want %t", body, got, want)
		}
	}
}

// TestNoTestReadsTheLiveStoresMeasurements holds the tests that read the live store, in every package under cmd and
// internal, to those that run product code on what they read (liveStoreInputs, store-pins/are-measurements, SQA-701): a
// test that only asserts what the store holds measured is a measurement, whose missing cell the scorecard files as a
// gap row, and it refused a landing for what a run on another machine had measured (TestTheWanStudentHasItsOwnCells
// refused linux-baseline/one-environment, 2026-12-08). Thirty-one such pins left the pass/fail suite.
func TestNoTestReadsTheLiveStoresMeasurements(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	var readers []string
	for _, top := range []string{"cmd", "internal"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(root, top), func(path string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() || !strings.HasSuffix(path, "_test.go") {
				return err
			}
			source, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			if testcheck.Must(readsLiveStore(string(source)))(t) {
				relative, _ := filepath.Rel(root, path)
				readers = append(readers, filepath.ToSlash(relative))
			}
			return nil
		}))
	}
	for _, reader := range readers {
		if _, declared := liveStoreInputs[reader]; !declared && !strings.HasPrefix(reader, "internal/repoanalysis/") {
			t.Errorf("%s reads the live store and is not among the tests that run product code on it: what the store holds measured is the scorecard's, whose missing cell is a gap row, not a test", reader)
		}
	}
	for _, declared := range slices.Sorted(maps.Keys(liveStoreInputs)) {
		if !slices.Contains(readers, declared) {
			t.Errorf("%s reads the live store no longer: take it from liveStoreInputs", declared)
		}
	}
}
