package scorecard

import (
	"context"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/scorecard/metric"
)

// CellPower reports one exact sign design per measured contract. For
// serving cells the number of pairs is the recorded repeat window. The
// shift is conditional on its empirical noise and must be exceeded strictly.
type CellPower struct {
	Model   string      `json:"model"`
	Task    recipe.Task `json:"task"`
	Column  metric.Name `json:"column"`
	Metric  string      `json:"metric"`
	Measure string      `json:"measure,omitempty"`
	Source  artifact.ID `json:"source"`
	Cases   uint64      `json:"cases,omitempty"`
	Unit    string      `json:"unit,omitempty"`
	Shift   *float64    `json:"empirical_shift_must_exceed,omitempty"`
	evaluation.AuditPower
}

// AuditPower uses the same measured columns as scorecard comparisons,
// including secondary qualities, warm requests and longer prompts. A missing
// family manifest cannot turn the question count into an effective sample.
func (record Record) AuditPower(ctx context.Context, store *overgodb.Store, families map[string]string) []CellPower {
	var cells []CellPower
	for _, row := range record.Rows {
		for _, column := range metric.Columns {
			if column == metric.Failures || column == metric.SetupSteps {
				continue
			}
			for _, c := range row.Measured(column) {
				cell := CellPower{Model: row.Name, Task: row.Task, Column: column, Metric: c.Contract.Metric, Measure: c.Measure, Source: c.Source, Cases: c.Cases, Unit: c.Unit}
				switch {
				case column != metric.Quality:
					cell.AuditPower = evaluation.SignPower(len(c.Repeats))
					cell.Shift = cell.RepeatShift(c.Repeats)
				case c.Version != nil:
					cell.AuditPower = evaluation.SignPower(int(c.Version.Lower + c.Version.Higher + c.Version.Same))
				default:
					n, err := evaluation.AuditFamilies(ctx, store, c.Source, c.Measure, c.Cases, families)
					cell.AuditPower = evaluation.SignPower(n)
					if err != nil {
						cell.Reason = err.Error()
					}
				}
				cells = append(cells, cell)
			}
		}
	}
	return cells
}
