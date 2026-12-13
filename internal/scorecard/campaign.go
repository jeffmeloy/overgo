package scorecard

import (
	"errors"
	"fmt"
	"maps"
	"slices"

	"overgo/internal/scorecard/metric"
)

// CheckCampaign judges the history's newest record for a campaign's close, each problem one error of those it joins:
//   - against the frozen record named baseline: its rows and values as published, each repeated cell allowed what its
//     own readings through the baseline allow (judge), so a decline that crept in by steps each reading allowed is found
//   - against the rolling reference of the campaign's own records, those from the baseline on of the newest record's
//     machine, judged as Reference judges, so a loss of a level reached since the baseline is found
//   - against each decline's restoration target in targets, by its key (Restored)
//
// A cell either reference measured that the newest record lacks, measures on another contract, environment or load
// start, or that too few readings judge, is unknown (holds), and an unknown is a problem here as a decline is, though a
// cycle files no row for one. So is a row whose activation is stale, and a carried reading the run owed (Record.Carry).
func (history History) CheckCampaign(baseline string, targets map[string]float64) error {
	start := slices.IndexFunc(history.records, func(record Record) bool { return record.Name == baseline })
	now, ok := history.Newest()
	if !ok || start < 0 || start == len(history.records)-1 {
		return fmt.Errorf("the campaign needs its baseline %q and a record published after it", baseline)
	}
	first := history.records[start]
	if first.Machine != now.Machine {
		return fmt.Errorf("the baseline %s and %s were read on different machines", baseline, now.Name)
	}
	frozen := Earlier(History{records: []Record{first, now}})
	frozen.judge(history.records[:start+1], true)
	campaign := slices.DeleteFunc(slices.Clone(history.records[start:]), func(record Record) bool { return record.Machine != now.Machine })
	rolling := Earlier(History{records: campaign})
	rolling.judge(history.records[:len(history.records)-1], false)
	var problems []error
	for _, reference := range []struct {
		name   string
		record *Record
	}{{"frozen", frozen}, {"rolling", rolling}} {
		for _, pair := range now.Pairs(*reference.record) {
			for _, column := range metric.Columns {
				for _, comparison := range pair.Compare(column) {
					problems = append(problems, fmt.Errorf("%s: %s %s %s %s: %s", reference.name, pair.Before.Name, pair.Before.Task, column, comparison.Verdict, comparison.Why))
				}
			}
		}
	}
	for _, row := range now.Rows {
		if row.Stale != "" {
			problems = append(problems, fmt.Errorf("%s %s is stale: %s", row.Name, row.Task, row.Stale))
		}
		if row.Unchosen || row.MeasuredOnce {
			continue
		}
		for _, column := range metric.Columns {
			for _, cell := range row.Measured(column) {
				if cell.Carried {
					problems = append(problems, fmt.Errorf("%s %s %s is carried from its reading of %s", row.Name, row.Task, column, cell.ReadOn()))
				}
			}
		}
	}
	for _, key := range slices.Sorted(maps.Keys(targets)) {
		if restored, found := Restored(now.Rows, key, targets[key]); !found {
			problems = append(problems, fmt.Errorf("%s: no cell of %s carries the decline", key, now.Name))
		} else if !restored {
			problems = append(problems, fmt.Errorf("%s: not back at its restoration target %g", key, targets[key]))
		}
	}
	return errors.Join(problems...)
}
