package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

func TestDerivedQualityRunsWithoutPerformanceQualification(t *testing.T) {
	root := testcheck.RepoRoot(t)
	t.Chdir(root)
	repository, declaration := declareHostedFixture(t, "OVERGO_QUALITY_ADMISSION_TEST_KEY", []string{"A"})
	session := testcheck.Must(openEvaluationSession(t.Context(), manifest{Repository: repository, CodeCommit: hostedTestCommit}, modelRequest{Path: declaration.Location, Suites: []string{"derived"}}))(t)
	defer session.Close()
	hosted := session.(*hostedSession)
	// Reuse the local suite orchestration with a CPU fixture runtime.
	native := nativeSession{store: hosted.store, campaign: hosted.campaign, model: declaration.Model}
	fixture := testcheck.Must(os.ReadFile(filepath.Join(root, "internal", "dataset", "testdata", "mmlu-dev.arrow")))(t)
	cache := t.TempDir()
	target := filepath.Join(cache, "cais___mmlu", "abstract_algebra", "0.0.0", "aa11", "mmlu-test.arrow")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(target), 0o700))
	testcheck.NoError(t, os.WriteFile(target, fixture, clioptions.OutputFileMode))
	if _, _, err := evaluation.CatalogHFCacheBenchmarks(t.Context(), hosted.store, cache); err != nil {
		t.Fatal(err)
	}
	suites, dropped, err := evaluation.DeriveStoreSuiteFamily(t.Context(), hosted.store, hosted.campaign.Authorities(), "mmlu")
	if err != nil || len(suites) != 1 || len(dropped) != 0 {
		t.Fatalf("quality inputs: suites=%d dropped=%v err=%v", len(suites), dropped, err)
	}
	testcheck.NoError(t, native.EvaluateDerived(t.Context(), "mmlu"))
	var aliases []overgodb.AliasView
	testcheck.NoError(t, hosted.store.VisitAliases(t.Context(), "evaluation/campaigns/", func(view overgodb.AliasView) error {
		aliases = append(aliases, view)
		return nil
	}))
	if len(aliases) != 1 {
		t.Fatalf("quality report aliases = %+v, want 1", aliases)
	}
	reportID := aliases[0].Target
	content := testcheck.Must(artifact.RequireTypedContent(t.Context(), hosted.store, reportID))(t)
	var report evaluation.MultipleChoiceReport
	testcheck.NoError(t, json.Unmarshal(content.Data, &report))
	if "evaluation/campaigns/"+report.Plan.String() != aliases[0].Name || len(report.Observations) == 0 || uint64(len(report.Observations)) != suites[0].Descriptor().Cases {
		t.Fatalf("incomplete quality report: %+v", report)
	}
	if err := native.EvaluateDerived(t.Context(), "absent-family"); err == nil {
		t.Fatal("missing quality suite was accepted")
	}
}
