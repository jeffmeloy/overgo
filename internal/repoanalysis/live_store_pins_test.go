package repoanalysis

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// liveStoreInputs are the cmd/validate test files that open the live store (retainedReferenceStore), each with the
// product code it runs on what it reads there. They still assert, beside that code, that the store holds what was
// measured, which leaves in store-pins/mixed, and the list empties.
var liveStoreInputs = map[string]string{
	"accepted_coverage_report_test.go":      "the coverage projection and the media report over the catalog",
	"accepted_rxbrain_vqa_test.go":          "the model publication's replay (checkRetainedModelPublication)",
	"image_video_composition_model_test.go": "the recipe's rebuild and the workflow's compile",
	"image_video_conditioned_video_test.go": "the GIF encoder over stored frames",
	"image_video_cost_model_test.go":        "the latent video profile, config and geometry over the model directory",
	"models_report_test.go":                 "the models report's render",
	"musr_normalization_model_test.go":      "the MuSR evaluation and scoring over stored scores",
	"read_generators_model_test.go":         "the media capability's resolve over the model directory",
	"retained_publication_test.go":          "the record verification's replay",
	"verification_workflow_model_test.go":   "the media report's generation and the protocol projection",
}

// TestNoTestReadsTheLiveStoresMeasurements holds the tests that read the live store to those that run product code on
// what they read (liveStoreInputs, store-pins/are-measurements): a test that only asserts what the store holds
// measured is a measurement, whose missing cell the scorecard files as a gap row, and it refused a landing for what a
// run on another machine had measured (TestTheWanStudentHasItsOwnCells refused linux-baseline/one-environment,
// 2026-12-08). Twenty-nine such pins left the pass/fail suite.
func TestNoTestReadsTheLiveStoresMeasurements(t *testing.T) {
	t.Parallel()
	directory := filepath.Join(testcheck.RepoRoot(t), "cmd", "validate")
	names := testcheck.Must(filepath.Glob(filepath.Join(directory, "*_test.go")))(t)
	var readers []string
	for _, name := range names {
		source := testcheck.Must(os.ReadFile(name))(t)
		if strings.Contains(string(source), "retainedReferenceStore(") && !strings.Contains(string(source), "func retainedReferenceStore(") {
			readers = append(readers, filepath.Base(name))
		}
	}
	for _, reader := range readers {
		if _, declared := liveStoreInputs[reader]; !declared {
			t.Errorf("cmd/validate/%s reads the live store and is not among the tests that run product code on it: what the store holds measured is the scorecard's, whose missing cell is a gap row, not a test", reader)
		}
	}
	for _, declared := range slices.Sorted(maps.Keys(liveStoreInputs)) {
		if !slices.Contains(readers, declared) {
			t.Errorf("cmd/validate/%s reads the live store no longer: take it from liveStoreInputs", declared)
		}
	}
}
