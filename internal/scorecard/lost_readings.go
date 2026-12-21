package scorecard

import (
	"fmt"
	"strings"

	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
)

// Timing returns the first complete reading of the requested size from
// this publication. A missing sample cannot be supplied by an older run,
// a different request or a benchmark of the same model.
func (history History) Timing(row Row, userSize bool) (Answer, error) {
	if history.attempt == nil {
		return Answer{}, fmt.Errorf("%s: no serving records available", row.Name)
	}
	for _, column := range []metric.Name{metric.FirstOutput, metric.Throughput, metric.Load} {
		for _, cell := range row.Measured(column) {
			if !cell.Served() || cell.AtUserSize() != userSize || cell.Carried || cell.Value <= 0 ||
				cell.CodeCommit == "" || !cell.Source.Valid() || cell.Contract.Scope != row.Recipe {
				continue
			}
			for _, id := range cell.runAttempts() {
				observation, found, err := history.attempt(id)
				if err != nil {
					return Answer{}, err
				}
				if !found || observation.Outcome != runrecord.OutcomeSucceeded || observation.UserSize != userSize ||
					observation.Model != row.Model || observation.Task != row.Task || observation.Recipe != row.Recipe ||
					observation.CodeCommit != cell.CodeCommit || observation.Environment != cell.Environment {
					return Answer{}, fmt.Errorf("%s: no matching serving record for %s", row.Name, id)
				}
				if len(observation.Lost) > 0 {
					return Answer{}, fmt.Errorf("%s: attempt %s lost %s", row.Name, id, strings.Join(observation.Lost, "; "))
				}
			}
			return Answer{Row: row, Column: column, Cell: cell}, nil
		}
	}
	return Answer{}, fmt.Errorf("%s %s has no current serving timing (user-size %t)", row.Name, row.Task, userSize)
}
