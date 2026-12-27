package main

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestPublicationNarrowsDecline reads the same two captures as a replay.
// The endpoints ran different functions. A third edit in their file ran nowhere.
func TestPublicationNarrowsDecline(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, root := measuredFixture(t)
	const file = "cmd/recipe/main.go"
	base := commitTestFile(t, root, file, costCommand)
	body := strings.Replace(costCommand, "return 2", "return 20", 1)
	first := commitTestFile(t, root, file, body)
	body = strings.Replace(body, "return 3", "return 30", 1)
	spare := commitTestFile(t, root, file, body)
	last := commitTestFile(t, root, file, strings.Replace(body, "child()", "println(1)", 1))
	store := testcheck.Must(overgodb.OpenReadOnly(roots.Store))(t)
	defer store.Close()
	registered := testcheck.Must(registeredCells(ctx, store))(t)
	bound := slices.DeleteFunc(registered, func(c ModelValidation) bool { return c.Kind != recipe.TaskForecast })
	if len(bound) != 1 {
		t.Fatalf("forecast commands: %v", bound)
	}
	testcheck.NoError(t, bindOver(ctx, root, store, bound, discovery.LoadMemo(ctx, store)))
	cell := bound[0]
	args, command, err := boundCommand(cell, roots.Store)
	testcheck.NoError(t, err)
	inputs := testcheck.Must(reachInputs(root, cell, args, command, map[string]string{}))(t)
	trunk := testcheck.Must(processlock.TrunkOf(ctx, root))(t)
	seed := func(commit, fn string) {
		testcheck.NoError(t, plan.RecordCellReach(trunk, cellIdentity(cell), plan.ExecutedReach{
			Commit: commit, Build: "./cmd/recipe", Inputs: inputs, Machine: "fixture", Functions: []string{file + " " + fn},
		}))
	}
	seed(base, "child")
	seed(last, "main")
	var history scorecard.History
	for index, value := range []float64{100, 101, 100, 101, 100, 200} {
		commit := base
		if index == 5 {
			commit = last
		}
		reading := scorecard.Cell{CodeCommit: commit, Driver: "one", Value: value, Unit: "ms",
			Policy: testutil.ArtifactID(t, artifact.KindProfile, "policy"), Environment: testutil.ArtifactID(t, artifact.KindEvidence, "environment"),
			Source:   testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprint(index)),
			Contract: scorecard.Contract{Origin: "serving", Metric: "forecast", Scope: cell.Recipe}}
		row := scorecard.Row{Model: cell.Model, Task: cell.Kind, Recipe: cell.Recipe, Name: "forecast", Cells: map[metric.Name]scorecard.Cell{}}
		for _, column := range metric.Columns {
			row.Cells[column] = scorecard.Cell{Reason: "unmeasured"}
		}
		row.Cells[metric.FirstOutput] = reading
		history = history.Then(scorecard.Record{Commit: commit, Cycle: commit, MachineIdentity: "fixture", Commands: map[string]string{cellKey(cell): command}, Rows: []scorecard.Row{row}})
	}
	got := strings.Join(declineLines(ctx, root, roots.Store, store, history), "\n")
	if !strings.Contains(got, "implicated range "+first+" "+last+", cause unknown") || strings.Contains(got, spare) {
		t.Fatalf("published diagnosis: %s", got)
	}
	// A newer capture displaced the base. It cannot speak for that revision.
	seed(last, "main")
	if got := strings.Join(declineLines(ctx, root, roots.Store, store, history), "\n"); !strings.Contains(got, "cause unknown (no coverage pair") || strings.Contains(got, first) {
		t.Errorf("missing earlier coverage: %s", got)
	}
}
