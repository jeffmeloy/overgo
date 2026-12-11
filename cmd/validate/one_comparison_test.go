package main

import (
	"bytes"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAPublicationPrintsTheMovesOfOneComparison holds a publication's list of what moved to the scorecard's own
// comparison (scorecard.Moves), the one the web UI's history shows, and no second one of its own
// (scorecard-history-boundary/one-comparison).
//
// Two records are published before the fixture store's scorecard: the older holds a row of a model that left it, the
// previous holds only a row of a retired model. The publication prints the retired row gone, since it left the record
// before it, and prints nothing of the row that had left the older record: it moved then. The command had compared the
// rows with the earlier readings of every record before it, which keep the rows they hold, and printed every row that
// had ever left a record as gone again at each publication.
func TestAPublicationPrintsTheMovesOfOneComparison(t *testing.T) {
	t.Parallel()
	roots := scorecardFixture(t)
	row := func(model string) scorecard.Row {
		cells := map[metric.Name]scorecard.Cell{}
		for _, column := range metric.Columns {
			cells[column] = scorecard.Cell{Reason: "not measured in this fixture"}
		}
		return scorecard.Row{Model: testutil.ArtifactID(t, artifact.KindModel, model), Name: model, Task: recipe.TaskInference, Cells: cells}
	}
	published := time.Date(2026, time.December, 1, 12, 0, 0, 0, time.UTC)
	for index, record := range []scorecard.Record{
		{Commit: "older", Rows: []scorecard.Row{row("departed"), row("retired")}},
		{Commit: "previous", Rows: []scorecard.Row{row("retired")}},
	} {
		testcheck.Must(scorecard.Publish(scorecard.Directory(roots.Store), published.Add(time.Duration(index)*time.Hour), record))(t)
	}
	var output bytes.Buffer
	testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-scorecard", "-publish"}, &output))
	_, moved, found := strings.Cut(output.String(), "Since the previous record:\n")
	if !found || strings.Count(moved, "- retired inference: gone\n") != 1 {
		t.Fatalf("the publication printed %q; want the retired row, which left the previous record, printed gone once", output.String())
	}
	if strings.Contains(moved, "departed") {
		t.Fatalf("the publication printed what moved as\n%s\nwant nothing of the row that left the older record, not the previous one", moved)
	}
}
