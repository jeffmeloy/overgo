package main

import (
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestTheCampaignLineIsSetByTheTool holds the plan's campaign line to the tool that sets it (campaign-line/set): -campaign
// -title sets the line its rows serve, trimmed, whatever rows the plan holds, an empty line refused; and the plan the
// repository holds names a campaign, a line as the tool leaves one. The test once held that line to one campaign's
// words, the MOSS Ultra workflow's, so the next campaign's first commit failed on it (2026-11-25, the page plan).
func TestTheCampaignLineIsSetByTheTool(t *testing.T) {
	t.Parallel()
	held := plan.Plan{Campaign: "old", Items: []plan.Item{{ID: "row", Title: "row", Steps: []plan.Step{{ID: "do", Title: "row"}}}}}
	set := testcheck.Must(setCampaign(held, "  one workflow, each section held to its recording  "))(t)
	if set.Campaign != "one workflow, each section held to its recording" || len(set.Items) != 1 {
		t.Fatalf("the campaign line set over a plan with rows reads %q, its rows %d", set.Campaign, len(set.Items))
	}
	if _, err := setCampaign(held, " "); err == nil {
		t.Fatal("an empty campaign line was set")
	}
	document := testcheck.Must(plan.Load(filepath.Join(testutil.RepoRoot(t), filepath.FromSlash(plan.Path))))(t)
	if document.Campaign == "" || document.Campaign != strings.TrimSpace(document.Campaign) {
		t.Fatalf("the plan's campaign line is %q; want a line as the tool leaves one, not empty and trimmed", document.Campaign)
	}
}
