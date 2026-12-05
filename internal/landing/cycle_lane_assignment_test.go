package landing

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestCycleLanesDiscoverEveryModelAndJourneyPackage verifies SQA-631 on a
// synthetic fixture tree (without walking the live checkout, SQA-596): every
// package with a CycleTags-only test file is discovered automatically into
// models without hand-kept narrow lane lists, and model-journey discovers
// packages declaring TestModelJourney* plus cmd/server.
func TestCycleLanesDiscoverEveryModelAndJourneyPackage(t *testing.T) {
	t.Parallel()
	fixture := t.TempDir()
	write := func(rel, body string) {
		full := filepath.Join(fixture, filepath.FromSlash(rel))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(full), 0o755))
		testcheck.NoError(t, os.WriteFile(full, []byte(body), 0o644))
	}
	write("internal/seq2seq/needle_model_test.go", "//go:build modeltest\n\npackage seq2seq\n\nimport \"testing\"\n\nfunc TestNeedleCallsMatchUpstreamOnEvaluationCases(t *testing.T) {}\nfunc TestRealTextGeneration(t *testing.T) {}\n")
	write("internal/overgodb/seq_model_test.go", "//go:build integration\n\npackage overgodb\n\nimport \"testing\"\n\nfunc TestLongStoreLifecycles(t *testing.T) {}\n")
	write("internal/audioparity/audio_model_test.go", "//go:build modeltest\n\npackage audioparity\n\nimport \"testing\"\n\nfunc TestAudio(t *testing.T) {}\n")
	write("internal/audioparity/journey_test.go", "package audioparity\n\nimport \"testing\"\n\nfunc TestModelJourneyMic(t *testing.T) {}\n")
	write("cmd/server/main.go", "package main\n\nfunc main() {}\n")

	pkgs := testcheck.Must(modelsLanePackages(fixture))(t)
	want := []string{"./internal/audioparity", "./internal/overgodb", "./internal/seq2seq"}
	if !slices.Equal(pkgs, want) {
		t.Fatalf("modelsLanePackages = %v, want %v", pkgs, want)
	}
	journeys := testcheck.Must(journeyLanePackages(fixture))(t)
	wantJourneys := []string{"./cmd/server", "./internal/audioparity"}
	if !slices.Equal(journeys, wantJourneys) {
		t.Fatalf("journeyLanePackages = %v, want %v", journeys, wantJourneys)
	}
}

// TestCycleLanesUsesExplicitRoot verifies SQA-596: CycleLanes discovers model
// packages strictly beneath the passed root rather than walking the live repo.
func TestCycleLanesUsesExplicitRoot(t *testing.T) {
	t.Parallel()
	fixture := t.TempDir()
	dir := filepath.Join(fixture, "internal", "tiny")
	testcheck.NoError(t, os.MkdirAll(dir, 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "tiny_model_test.go"), []byte("//go:build modeltest\n\npackage tiny\n\nimport \"testing\"\n\nfunc TestTiny(t *testing.T) {}\n"), 0o644))

	cycle := CycleLanes(fixture)
	at := slices.IndexFunc(cycle, func(c CycleLane) bool { return c.Name == "models" })
	if at < 0 {
		t.Fatal("CycleLanes missing models")
	}
	if len(cycle[at].Each) != 1 || cycle[at].Each[0][len(cycle[at].Each[0])-1] != "./internal/tiny" {
		t.Fatalf("models.Each = %v; want only ./internal/tiny from explicit fixture root", cycle[at].Each)
	}
}
