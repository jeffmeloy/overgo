package repoanalysis

import (
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// liveStoreReader is the call by which a test reads the live store: the one helper every reader names.
const liveStoreReader = "overgodbtest." + "LiveStore("

// storeOpeners are the calls that open a store by its folder: a test that resolves the data root (dataRootResolve) and
// hands one of them the root's store reads the live store as surely as through liveStoreReader (SQA-701: 27 test
// files opened roots.Store so and passed the rule, measurement pins among them).
var storeOpeners = []string{"overgodb." + "Open(", "overgodb." + "OpenReadOnly(", "overgodb." + "OpenContext(", "overgodbtest." + "Open(", "overgodbtest." + "OpenReadOnly("}

// dataRootResolve is the call that resolves the live data root, whose store a test then opens.
const dataRootResolve = "dataroot." + "Resolve()"

// readsLiveStore says a test file's source reads the live store: through liveStoreReader, or by resolving the data root
// and opening a store whose folder the call names by a .Store field.
func readsLiveStore(source string) bool {
	if strings.Contains(source, liveStoreReader) {
		return true
	}
	if !strings.Contains(source, dataRootResolve) {
		return false
	}
	for _, opener := range storeOpeners {
		for rest := source; ; {
			_, after, found := strings.Cut(rest, opener)
			if !found {
				break
			}
			arguments, _, _ := strings.Cut(after, ")")
			if strings.Contains(arguments, ".Store") {
				return true
			}
			rest = after
		}
	}
	return false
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
