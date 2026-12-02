package landing

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestNarrowCycleLanesExcludeOnlyTheirNamedTests verifies on a synthetic fixture
// tree (without walking the live checkout, SQA-606) that narrow tagged cycle
// lanes (needle-reference on internal/seq2seq, sequences on internal/overgodb)
// claim only their exact named tests rather than excluding whole packages:
//   - internal/seq2seq stays in models (carrying unclaimed CycleTags tests)
//     with only TestNeedleCallsMatchUpstreamOnEvaluationCases excluded;
//   - internal/overgodb stays out of models when its only CycleTags test
//     (TestLongStoreLifecycles) is claimed by sequences;
//   - internal/audioparity stays out of models because audio owns it whole.
func TestNarrowCycleLanesExcludeOnlyTheirNamedTests(t *testing.T) {
	t.Parallel()
	fixture := t.TempDir()
	write := func(rel, body string) {
		full := filepath.Join(fixture, filepath.FromSlash(rel))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(full), 0o755))
		testcheck.NoError(t, os.WriteFile(full, []byte(body), 0o644))
	}
	write("internal/seq2seq/needle_model_test.go", "//go:build modeltest\n\npackage seq2seq\n\nimport \"testing\"\n\nfunc TestNeedleCallsMatchUpstreamOnEvaluationCases(t *testing.T) {}\nfunc TestRealTextGeneration(t *testing.T) {}\n")
	write("internal/overgodb/seq_model_test.go", "//go:build modeltest\n\npackage overgodb\n\nimport \"testing\"\n\nfunc TestLongStoreLifecycles(t *testing.T) {}\n")
	write("internal/audioparity/audio_model_test.go", "//go:build modeltest\n\npackage audioparity\n\nimport \"testing\"\n\nfunc TestAudio(t *testing.T) {}\n")

	pkgs := testcheck.Must(modelsLanePackages(fixture))(t)
	if !slices.Contains(pkgs, "./internal/seq2seq") {
		t.Fatalf("modelsLanePackages omitted ./internal/seq2seq despite unclaimed CycleTags tests: %v", pkgs)
	}
	if slices.Contains(pkgs, "./internal/audioparity") {
		t.Fatalf("modelsLanePackages included ./internal/audioparity, which audio owns whole: %v", pkgs)
	}
	if slices.Contains(pkgs, "./internal/overgodb") {
		t.Fatalf("modelsLanePackages included ./internal/overgodb, whose only CycleTags test belongs to sequences: %v", pkgs)
	}
	cycle := cycleLanesFrom(testcheck.Must(cycleLanesOf(fixture))(t))
	at := slices.IndexFunc(cycle, func(c CycleLane) bool { return c.Name == "models" })
	if at < 0 {
		t.Fatal("cycleLanesFrom missing models")
	}
	excluded := cycle[at].Excluded["./internal/seq2seq"]
	want := []string{"TestNeedleCallsMatchUpstreamOnEvaluationCases"}
	if !slices.Equal(excluded, want) {
		t.Fatalf("models.Excluded[./internal/seq2seq] = %v, want %v", excluded, want)
	}
}
