package main

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAPublicationFilesOnlyItsCampaignsGaps holds Propose to the campaign the plan serves (campaign-gap-kinds): a plan
// that declares the kinds of gap its campaign takes is filed a row for each gap of those kinds, and a gap of another
// kind, an evaluation to build among them, is printed as left to the campaign that takes it; a plan that declares no
// kind takes the losses alone, a decline and a failure; each row so filed is in the campaign's scope, and the same row
// for a gap of another kind is not; and an unmeasured cell is no row while a step whose check reads the whole scorecard is open,
// whatever the plan declares, and is printed naming that step, but is one once no such step is. The publication of
// 2026-12-10 01:29 filed sixteen rows into the cleanup campaign: three unmeasured cells its baseline's own measurement
// step covered, twelve held-out evaluations to build and a training target, which are the dataset campaign's.
func TestAPublicationFilesOnlyItsCampaignsGaps(t *testing.T) {
	// Serial: printedBy reads what Propose prints by swapping the process's standard output.
	source := testutil.ArtifactID(t, artifact.KindEvidence, "campaign-gaps")
	measured := scorecard.Cell{Value: 1, Source: source}
	unmeasured := scorecard.Cell{Reason: "no benchmark load time and no recorded load phase"}
	baseline := scorecard.Record{Commit: "a", Rows: []scorecard.Row{scoredRow(t, source, "alpha", recipe.TaskInference, 0.5, 0, measured)}}
	// A held-out evaluation only proposed is an evaluation to build, and a served path no reference output was compared
	// with is one to compare.
	unscored := scoredRow(t, source, "gamma", recipe.TaskImageGen, 0.5, 0, measured)
	unscored.Cells[metric.Quality] = scorecard.Cell{Reason: "its held-out evaluation is only proposed", NotApplicable: true, Proposed: true}
	uncompared := scoredRow(t, source, "delta", recipe.TaskVQA, 0.5, 0, measured)
	quality := uncompared.Cells[metric.Quality]
	quality.Compared = ""
	uncompared.Cells[metric.Quality] = quality
	published := scorecard.Record{Commit: "b", Name: "scorecard-20261210T062900Z.json", Digest: "b0", Rows: []scorecard.Row{
		scoredRow(t, source, "alpha", recipe.TaskInference, 0.4, 0.25, unmeasured), unscored, uncompared,
	}}
	gaps := published.Gaps(&baseline)
	kindOf := func(key string) string {
		for _, kind := range []string{"failing", "regressed", "uncompared", "unmeasured", "unscored"} {
			if strings.HasPrefix(key, "scorecard-"+kind+"-") {
				return kind
			}
		}
		return key
	}
	var every []string
	for _, gap := range gaps {
		every = append(every, kindOf(gap.Key))
	}
	if want := []string{"failing", "regressed", "uncompared", "unmeasured", "unscored"}; !slices.Equal(every, want) {
		t.Fatalf("the publication's gaps are of the kinds %q; want one each of %q", every, want)
	}
	measurement := plan.Item{ID: "linux-baseline", Title: "A Linux baseline", Steps: []plan.Step{{ID: "complete", Title: "Publish the Linux baseline", Verify: "go run ./cmd/validate -scorecard"}}}
	cleanup := []string{"regressed", "reference", "uncompared", "failing", "unmeasured"}
	for _, held := range []struct {
		name  string
		takes []string
		items []plan.Item
		filed []string
		said  []string
	}{
		{"a plan that declares no kind, its measurement step open", nil, []plan.Item{measurement}, []string{"failing", "regressed"},
			[]string{"scorecard-unmeasured-inference", "scorecard-unscored-image-gen", "is the work of the campaign that takes it"}},
		{"a campaign whose measurement step is open", cleanup, []plan.Item{measurement}, []string{"failing", "regressed", "uncompared"},
			[]string{"scorecard-unmeasured-inference", "linux-baseline/complete is open", "scorecard-unscored-image-gen", "a gap of kind unscored is the work of the campaign that takes it"}},
		{"a campaign measuring nothing", cleanup, nil, []string{"failing", "regressed", "uncompared", "unmeasured"},
			[]string{"scorecard-unscored-image-gen", "is the work of the campaign that takes it"}},
		{"a plan that declares no kind", nil, nil, []string{"failing", "regressed"}, []string{"scorecard-uncompared-vqa", "scorecard-unmeasured-inference"}},
	} {
		improver := improvement{ctx: t.Context(), root: emptyCheckout(t), plan: declaredPlan(t, held.takes, held.items)}
		printed, added, err := printedBy(t, func() (int, error) { return improver.Propose(published, gaps) })
		if err != nil {
			t.Fatalf("%s: Propose: %v", held.name, err)
		}
		var filed []string
		after := testcheck.Must(plan.Load(improver.plan))(t)
		for _, item := range after.Items[len(held.items):] {
			filed = append(filed, kindOf(item.ID))
		}
		before := after
		before.Items = held.items
		if changes := plan.ScopeChanges(before, after); len(changes) != 0 {
			t.Errorf("%s: the rows filed change the scope: %q", held.name, changes)
		}
		incidental := after
		incidental.Items = append(slices.Clone(held.items), plan.Item{ID: "scorecard-unscored-vqa", Title: "Define it", Steps: []plan.Step{{ID: "do", Title: "Define it", Verify: "go run ./cmd/validate -scorecard -gap scorecard-unscored-vqa"}}})
		if changes := plan.ScopeChanges(before, incidental); len(changes) != 2 {
			t.Errorf("%s: a row for an incidental gap changes %q, want it left to the owner", held.name, changes)
		}
		if !slices.Equal(filed, held.filed) || added != len(held.filed) {
			t.Errorf("%s: filed %d rows of the kinds %q; want %q", held.name, added, filed, held.filed)
		}
		for _, line := range held.said {
			if !strings.Contains(printed, line) {
				t.Errorf("%s: the gaps it leaves are not said with %q:\n%s", held.name, line, printed)
			}
		}
	}
}

// declaredPlan writes a lane's plan holding items and declaring that its campaign takes the kinds of gap given, none
// where takes is nil, as docs/plan.json holds them, and returns its path.
func declaredPlan(t *testing.T, takes []string, items []plan.Item) string {
	t.Helper()
	var document map[string]any
	testcheck.NoError(t, json.Unmarshal([]byte(testutil.JSON(t, plan.Plan{Campaign: "cleanup", Lane: "master-lead", Items: items})), &document))
	if takes != nil {
		document["campaign_gaps"] = takes
	}
	path := filepath.Join(t.TempDir(), "plan.json")
	testcheck.NoError(t, os.WriteFile(path, []byte(testutil.JSON(t, document)), 0o600))
	return path
}

// printedBy runs propose with the process's standard output read, and returns what it printed beside its results.
func printedBy(t *testing.T, propose func() (int, error)) (string, int, error) {
	t.Helper()
	reader, writer, err := os.Pipe()
	testcheck.NoError(t, err)
	stdout := os.Stdout
	os.Stdout = writer
	read := make(chan string)
	go func() {
		text, _ := io.ReadAll(reader)
		read <- string(text)
	}()
	added, err := propose()
	os.Stdout = stdout
	testcheck.NoError(t, writer.Close())
	return <-read, added, err
}
