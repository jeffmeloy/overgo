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

// readsLiveStore says a test file's source reads the live store, as its syntax says: it calls overgodbtest.LiveStore,
// or it hands a call the live store's path, the Store of the live data root's folders (a value a call of
// dataroot.Resolve made) or a name bound to it, other than a call that reads the path alone (its parent, its name, a
// stat) or the test's own report of it; folders a test builds of its own (dataroot.ForBase) are none. The rule had
// matched a store opener's text with .Store inside its parentheses, and missed 15 files that named the store first and
// opened it after, two of them writing it (SQA-719).
func readsLiveStore(source string) bool {
	parsed, err := parser.ParseFile(token.NewFileSet(), "", source, parser.SkipObjectResolution)
	if err != nil {
		return false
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
		return true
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
	return reads
}

// liveStoreInputs are the test files that read the live store (liveStoreReader), each with the product code it runs on
// what it reads there. They still assert, beside that code, what the store holds measured, which leaves with their
// inputs moved to committed fixtures in store-pins/mixed, and the list empties.
var liveStoreInputs = map[string]string{
	"cmd/validate/accepted_coverage_report_test.go":              "the coverage projection and the media report over the catalog",
	"cmd/validate/accepted_rxbrain_vqa_model_test.go":            "the model publication's replay (checkRetainedModelPublication)",
	"cmd/validate/image_video_composition_model_test.go":         "the recipe's rebuild and the workflow's compile",
	"cmd/validate/image_video_conditioned_video_model_test.go":   "the GIF encoder over stored frames",
	"cmd/validate/image_video_cost_model_test.go":                "the latent video profile, config and geometry over the model directory",
	"cmd/validate/models_report_test.go":                         "the models report's render",
	"cmd/validate/musr_normalization_model_test.go":              "the MuSR evaluation and scoring over stored scores",
	"cmd/validate/read_generators_model_test.go":                 "the media capability's resolve over the model directory",
	"cmd/validate/retained_publication_model_test.go":            "the record verification's replay",
	"cmd/validate/verification_workflow_model_test.go":           "the media report's generation and the protocol projection",
	"internal/evaluation/bbh_native_model_test.go":               "the native BBH assembly, its selection and the suite family's dispatch",
	"internal/evaluation/ifeval_language_model_test.go":          "the IFEval language detection and instruction rules",
	"internal/evaluation/ifeval_retained_text_model_test.go":     "the IFEval rules over stored responses",
	"internal/evaluation/ifeval_tokenizer_model_test.go":         "the IFEval sentence and word tokenizer",
	"internal/evaluation/minicpm_retained_choice_model_test.go":  "the multiple-choice compile, bind and extractor",
	"internal/evaluation/projection_retained_model_test.go":      "the exact suite's compile and bind and the shard merge",
	"internal/evaluation/qwen4_ifeval_scores_model_test.go":      "the IFEval rules over 541 stored responses",
	"internal/evaluation/qwen4_retained_benchmark_model_test.go": "the multiple-choice compile, bind and extractor",
	"internal/evaluation/native_ifeval_model_test.go":            "the IFEval rules over stored responses",
	"internal/evaluation/qwen_retained_text_model_test.go":       "the exact bind, the shard merge, sequence selection and model geometry",
	"internal/latentvideo/frozen_generation_cuda_test.go":        "a latent video generation against its frozen reference",
	"internal/mediacapability/frozen_krea_cuda_test.go":          "a Krea generation against its frozen reference",
	"internal/sensenovarecipe/frozen_generation_cuda_test.go":    "a SenseNova generation against its frozen reference",
	"cmd/evaluate/judge_calibration_windows_model_test.go":       "the served judge answering the calibration suites' degraded outputs",
	"cmd/evaluate/judge_repeat_windows_model_test.go":            "the served judge answering the same questions twice",
	"cmd/evaluate/negative_prompt_windows_model_test.go":         "Krea's drawing with and without a negative prompt and the judge's answer",
	"cmd/evaluate/reader_windows_model_test.go":                  "the command's OCR reader over a reference page and a drawn-text picture",
	"cmd/evaluate/render_mp4_windows_model_test.go":              "the Wan student's render to MP4 and the judge's runtime binding it",
	"cmd/evaluate/transcription_projected_test.go":               "Parquet selection, projection and transcription on E4B",
	"cmd/longform/e4b_recovery_test.go":                          "the long-form plan's text resource recovery on E4B",
	"cmd/recipe/projection_execution_test.go":                    "the recipe's projection execution on E4B",
	"cmd/validate/viewed_text_models_model_test.go":              "serving every text model a view serves from its directory",
	"internal/adaptiveparity/multimodal_input_test.go":           "the multimodal input matrix through the projector sessions",
	"internal/audioparity/reference_roots_test.go":               "the reference roots the package's audio parity tests read",
	"internal/audioparity/second_asr_test.go":                    "the second ASR's transducer over its stored captures",
	"internal/discovery/catalog_bound_model_test.go":             "the servable catalog's read under CatalogBound",
	"internal/evaluation/mmlu_pro_store_model_test.go":           "the MMLU-Pro kind's case identities over the stored cases",
	"internal/inference/continuation_score_model_test.go":        "the device-cache and host continuation scoring paths",
	"internal/inference/e4b_image_mask_test.go":                  "E4B's image mask under a future-image intervention",
	"internal/modelcli/dense_tensor_cores_model_test.go":         "the tensor-core prompt attention of the dense models",
	"internal/modelintake/projection_test.go":                    "the intake's projection candidate against its stored binding",
	"internal/modelrecipe/moss_ultra_import_modeltest_test.go":   "the MOSS Ultra workflow's import of its six files",
	"internal/seriesforecast/real_dataset_model_test.go":         "the forecast stream over the supernova dataset",
	"internal/server/e4b_resource_test.go":                       "request preparation, projection and media resource recovery on E4B",
	"internal/server/generation_store_workspace_model_test.go":   "the generation workspace serving the store's media",
	"internal/server/webui_browser_library_validation_test.go":   "the library's validation journey from a cold proxy",
	"internal/server/webui_library_projector_test.go":            "the front page library's projector",
	// Found by what they hand a call, which the rule had missed (SQA-719); two write the live store.
	"cmd/evaluate/answers_model_test.go":                         "each local model's answers against transformers' on the host",
	"cmd/evaluate/judge_residency_windows_model_test.go":         "the judge's answer times beside the video student and alone",
	"cmd/evaluate/soak_test.go":                                  "generation across a sweep of lengths on the active GGUF, in a store it opens writable",
	"cmd/evaluate/video_super_res_judged_windows_model_test.go":  "the super-resolved clips' render and the judge's sharpness and cleanness suite",
	"cmd/longform/shared_model_test.go":                          "the shared model's validation admission",
	"cmd/validate/parity_vqa_recipe_serve_test.go":               "the VQA parity's recipe serving over the workflow lineage store, opened writable",
	"cmd/validate/smoke_accepted_oracles_model_test.go":          "the accepted smoke oracles over the catalog's identities",
	"internal/evaluation/flashnext_long_context_model_test.go":   "FlashNext's long-context serving under the device's memory",
	"internal/evaluation/mmlu_pro_lm_eval_windows_model_test.go": "MMLU-Pro read as lm-eval reads it",
	"internal/hybridtrain/served_nine_b_windows_model_test.go":   "the hybrid reference against the served 9B",
	"internal/mediacapability/activity_detection_model_test.go":  "activity detection's request overrides and weight declarations",
	"internal/modeltest/modeltest_model_test.go":                 "a registered model's resolution through the store",
	"internal/server/e4b_modalities_test.go":                     "E4B's HTTP modalities under its active recipe",
	"internal/server/webui_browser_preparation_test.go":          "the browser journey's store prepared from the live one",
	"internal/server/webui_served_projector_test.go":             "the model journey's served projector check",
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
		if got := readsLiveStore(source); got != want {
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
			if err == nil && readsLiveStore(string(source)) {
				relative, _ := filepath.Rel(root, path)
				readers = append(readers, filepath.ToSlash(relative))
			}
			return err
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
