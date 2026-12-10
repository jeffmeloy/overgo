package scorecard

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testutil"
)

// TestAProposalBesideAModelsUseFilesNoGap holds the evaluations a scorecard proposes to the models they are owed by
// (projection-uses): a proposal for a model whose recorded use names no measure, Unlimited-OCR reading the text of a
// picture where caption matching is proposed for its projection, says what a measure of its use needs and files no
// gap; one for a model the run's list leaves out, gemma-4-12B-it beside its listed FP8 sibling, files none either; and
// one for a listed model with no such use, Krea's picture questions, stays a gap.
func TestAProposalBesideAModelsUseFilesNoGap(t *testing.T) {
	t.Parallel()
	proposal := func(task recipe.Task) Cell {
		cell := inapplicable("no held-out evaluation for " + string(task) + " yet; proposed: " + heldoutProposals[task])
		cell.Proposed = true
		return cell
	}
	row := func(name string, task recipe.Task, unchosen bool) Row {
		return Row{Model: testutil.ArtifactID(t, artifact.KindModel, name), Name: name, Task: task, Unchosen: unchosen,
			Cells: map[metric.Name]Cell{metric.Quality: proposal(task)}}
	}
	rows := []Row{row("Unlimited-OCR-bf16", recipe.TaskProjection, false), row("gemma-4-12B-it", recipe.TaskProjection, true), row("Krea-2-Turbo", recipe.TaskImageGen, false)}
	markUses(rows, []ModelUse{{Model: "Unlimited-OCR-bf16", Task: recipe.TaskProjection, Use: "to read a picture of a document and write out its text",
		Source: "its model card", Measured: "nothing", Needs: "pictures of documents with the text they hold"}})
	if cell := rows[0].Cells[metric.Quality]; cell.Proposed || !strings.Contains(cell.Reason, "pictures of documents with the text they hold") {
		t.Errorf("Unlimited-OCR's projection reads %+v; want what a measure of its use needs, no proposal", cell)
	}
	var unscored []string
	for _, gap := range (Record{Rows: rows}).Gaps(nil) {
		if gap.Kind == metric.Unscored {
			for line := range strings.SplitSeq(strings.TrimSpace(gap.Detail), "\n") {
				unscored = append(unscored, strings.Fields(strings.TrimPrefix(line, "- "))[0])
			}
		}
	}
	if !slices.Equal(unscored, []string{"Krea-2-Turbo"}) {
		t.Errorf("the unscored gaps name %q; want Krea-2-Turbo's alone", unscored)
	}
}
