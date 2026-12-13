package scorecard

import (
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAJudgeCalibrationIsAScorecardCell holds a judge's calibration to a cell of the judge's row (measurements-are-not-
// tests): a reading of a suite of versions, the judge's questions asked of 12 pictures unchanged and blurred, as the
// calibration records it, is a held-out cell of its own beside the row's caption matching, which still heads the row,
// valued at the share of the pictures blurring scored lower and saying how many were lower, higher and the same. Read
// lower at a later record than the cell's own earlier readings, on the same contract, the cell is filed as a decline
// that stands; read higher, as a judge that comes to see more of the blur, nothing is filed.
func TestAJudgeCalibrationIsAScorecardCell(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	const pictures = 12
	versions := evaluation.OutputVersions{Reference: "unchanged", Compared: []string{"blurred"}}
	var cases []evaluation.GeneratedAnswerCase
	for _, version := range []string{"unchanged", "blurred"} {
		for at := range pictures {
			cases = append(cases, evaluation.GeneratedAnswerCase{Name: fmt.Sprintf("%s/%d", version, at), Group: fmt.Sprintf("%s/picture-%d", version, at)})
		}
	}
	captions := evaluation.EvalSummary{
		Suite: "captions", Prompting: "chat-template", Record: testutil.ArtifactID(t, artifact.KindEvaluation, "captions"),
		Metrics: map[string]float64{"accuracy": 0.9}, Directions: map[string]runrecord.Direction{"accuracy": runrecord.DirectionMaximize},
	}
	comparison := testutil.ArtifactID(t, artifact.KindProfile, "calibration comparison")
	// calibrated is the judge's reading when blurring loses a question at the first lower pictures and none elsewhere.
	calibrated := func(lower int) evaluation.EvalSummary {
		accepted := make([]bool, len(cases))
		for at := range cases {
			accepted[at] = at < pictures || at-pictures >= lower
		}
		summary := evaluation.EvalSummary{
			Suite: "calibration", Prompting: "chat-template", Record: testutil.ArtifactID(t, artifact.KindEvaluation, fmt.Sprintf("calibration %d", lower)),
			Metrics: map[string]float64{"accuracy": 0.5}, Directions: map[string]runrecord.Direction{"accuracy": runrecord.DirectionMaximize}, Comparison: comparison,
		}
		for _, recorded := range versions.Metrics(cases, accepted) {
			summary.Metrics[recorded.Name], summary.Directions[recorded.Name] = recorded.Value, recorded.Direction
		}
		return summary
	}
	descriptors := map[string]evaluation.SuiteDescriptor{"captions": {Kind: "generated-answer", Source: "captions", Cases: 64}}
	row := func(lower int) Row {
		cells := map[metric.Name]Cell{}
		for _, column := range metric.Columns {
			cells[column] = inapplicable("not measured in this fixture")
		}
		read := Row{Model: testutil.ArtifactID(t, artifact.KindModel, "judge"), Name: "judge", Task: recipe.TaskProjection, Cells: cells}
		read.Cells[metric.Quality], read.Heldout = qualityCell(recipe.TaskProjection, []evaluation.EvalSummary{captions, calibrated(lower)}, descriptors)
		return read
	}
	first := row(11)
	if headline := first.Cells[metric.Quality]; headline.Version != nil || headline.Contract.Suite != "captions" {
		t.Fatalf("the judge's row is headed by %q, want its caption matching", headline.QualityText())
	}
	if len(first.Heldout) != 1 || first.Heldout[0].Version == nil {
		t.Fatalf("the judge's row holds %d other readings, want the blurred pictures' reading among them: %+v", len(first.Heldout), first.Heldout)
	}
	blurred := first.Heldout[0]
	t.Logf("the calibration's cell reads %q", blurred.QualityText())
	if blurred.Value != 11.0/pictures || blurred.Cases != pictures || blurred.Noise == 0 || blurred.Version.Lower != 11 || blurred.Version.Same != 1 ||
		!strings.Contains(blurred.QualityText(), "blurred scored lower at 11 outputs, higher at 0 and the same at 1") {
		t.Fatalf("the blurred pictures' cell reads %q (value %v on %d cases, noise %v), want 11 of 12 pictures lower", blurred.QualityText(), blurred.Value, blurred.Cases, blurred.Noise)
	}
	root := filepath.Join(t.TempDir(), "store")
	testcheck.NoError(t, testcheck.Must(overgodb.Create(root))(t).Close())
	for _, later := range []struct {
		lower    int
		declines bool
	}{{lower: 3, declines: true}, {lower: pictures, declines: false}} {
		records := []Record{{Commit: "a", Rows: []Row{first}}, {Commit: "b", Rows: []Row{row(later.lower)}}}
		kept, dropped := Supported(ctx, root, records[1].Gaps(Reference(History{records: records})))
		filed := 0
		for _, gap := range kept {
			if declined := gap.quality(); declined != nil && declined.Now.Version != nil && gap.Key == regressionKey(records[1].Rows[0], metric.Quality, declined.Now) {
				filed++
				t.Logf("read at %d of %d lower, filed %s: %s", later.lower, pictures, gap.Title, strings.TrimSpace(gap.Detail))
			}
		}
		if (filed == 1) != later.declines || len(dropped) != 0 {
			t.Errorf("read at %d of %d lower after 11, the calibration filed %d declines and dropped %v; want a decline %t", later.lower, pictures, filed, dropped, later.declines)
		}
	}
}
