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
			if err == nil && strings.Contains(string(source), liveStoreReader) {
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
