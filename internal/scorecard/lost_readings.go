package scorecard

import (
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/scorecard/metric"
)

// LostReadings names each measured cell of the history's newest record that rests on a serving attempt whose record
// lost part of what it measured (runrecord.ServingObservation.Lost), with what the attempt lost: an incomplete
// observation, which a record built since reads as unknown (SQA-820) and one published before still holds as a reading.
// A campaign's verdict refuses either (linux-evidence/audit). It reads the attempts' own records in the store the
// history judges with, and names nothing where the history holds no record or reads no store.
func (history History) LostReadings() ([]string, error) {
	newest, published := history.Newest()
	if !published || history.attempt == nil {
		return nil, nil
	}
	var lost []string
	for _, row := range newest.Rows {
		for _, column := range metric.Columns {
			for _, cell := range row.Measured(column) {
				sources := slices.Clone(cell.RepeatSources)
				if cell.Source.Kind() == artifact.KindEvidence && !slices.Contains(sources, cell.Source) {
					sources = append(sources, cell.Source)
				}
				for _, id := range sources {
					observation, found, err := history.attempt(id)
					if err != nil {
						return nil, err
					}
					if found && len(observation.Lost) > 0 {
						lost = append(lost, fmt.Sprintf("%s %s %s %q: attempt %s lost %s", row.Name, row.Task, column, cell.Contract.Metric, id, strings.Join(observation.Lost, "; ")))
					}
				}
			}
		}
	}
	return lost, nil
}
