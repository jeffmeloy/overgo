package main

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestCampaignBaselinePreservedOnReword verifies SQA-595: setting the campaign
// line mid-campaign does not re-measure or overwrite an existing baseline.
func TestCampaignBaselinePreservedOnReword(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "internal", "sample"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "internal", "sample", "sample.go"), []byte("package sample\n\nfunc F() int { return 1 }\n"), 0o600))

	start := plan.CampaignSize{Commit: "189885c1a", Production: 2433791, Test: 2558048, Doctrine: 296}
	held := plan.Plan{Campaign: "old campaign", Baseline: &start}
	updated := testcheck.Must(updateCampaignLine(root, held, "reworded campaign"))(t)
	if updated.Campaign != "reworded campaign" {
		t.Fatalf("Campaign = %q, want %q", updated.Campaign, "reworded campaign")
	}
	if updated.Baseline == nil || *updated.Baseline != start {
		t.Fatalf("Baseline = %+v, want unchanged %+v", updated.Baseline, start)
	}

	fresh := testcheck.Must(updateCampaignLine(root, plan.Plan{}, "new campaign"))(t)
	if fresh.Baseline == nil || fresh.Baseline.Production <= 0 {
		t.Fatalf("fresh Baseline = %+v, want measured positive production count", fresh.Baseline)
	}
}
