package scorecard

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
)

// CampaignFinding is one problem a campaign's close finds in the history's newest record (History.CampaignFindings):
// what found it (Against), the key of the decline whose restoration it is where a restoration target found it, the cell
// by its row's name and task, its column and its measure (the contract's metric, which tells a longer prompt's or a warm
// request's cell from the row's own), the verdict, the kind of problem, shared by every cell kept from holding the same
// way (Comparison.Cause), and why, in words. Cell parts nothing names are empty.
type CampaignFinding struct {
	Against, Key, Row, Task string
	Column                  metric.Name
	Measure                 string
	Verdict                 Verdict
	Cause, Why              string
	// value and direction are what the newest cell of a decline reads and the way it improves, environment the serving
	// environment it was read in, and keys the keys a decline of that cell is filed under (regressionKeys), each set where
	// the finding is one: by these an accepted value holds the cell, whichever reference finds it not back
	// (History.unreplaced).
	value       float64
	direction   runrecord.Direction
	environment artifact.ID
	keys        []string
}

// What found a campaign finding (CampaignFinding.Against): the frozen baseline, the rolling reference, a decline's
// restoration target, or the newest record's row itself, stale or carrying a reading the run owed.
const (
	againstFrozen      = "frozen"
	againstRolling     = "rolling"
	againstRestoration = "restoration"
	againstRow         = "row"
)

// Error describes a finding: what found it, the cell, its verdict, and why.
func (finding CampaignFinding) Error() string {
	cell := strings.Join(slices.DeleteFunc([]string{finding.Row, finding.Task, string(finding.Column)}, func(part string) bool { return part == "" }), " ")
	return fmt.Sprintf("%s: %s %s: %s", finding.Against, cell, finding.Verdict, finding.Why)
}

// CheckCampaign separates advisory changes from failed requests and
// the explicit targets the campaign has to meet.
func (history History) CheckCampaign(baseline string, targets map[string]Target) ([]CampaignFinding, error) {
	findings, err := history.CampaignFindings(baseline, targets)
	if err != nil {
		return nil, err
	}
	var open []error
	// A successful timing cannot stand in for failed requests. Check
	// the observed rate directly, even on a new row without a reference.
	now, _ := history.Newest()
	for _, row := range now.Rows {
		if failures := row.Cells[metric.Failures]; failures.Measured() && !failures.Carried && failures.Value > 0 {
			open = append(open, fmt.Errorf("%s %s %s %g: %s", row.Name, row.Task, metric.Failures, failures.Value, failures.Label))
		}
	}
	advisory := slices.DeleteFunc(findings, func(finding CampaignFinding) bool {
		if finding.Against != againstRestoration {
			return false
		}
		open = append(open, finding)
		return true
	})
	return advisory, errors.Join(open...)
}

// CampaignFindings are the problems a campaign's close finds in the history's newest record:
//   - against the frozen record named baseline: its rows and values as published, each repeated cell allowed what its
//     own readings through the baseline allow (judge), so a decline that crept in by steps each reading allowed is found
//   - against the rolling reference of the campaign's own records, those from the baseline on of the newest record's
//     machine, judged as Reference judges, so a loss of a level reached since the baseline is found
//   - against each decline's restoration target in targets, by its key, under the conditions of the reading that set
//     it (History.Restored), a key an approved matched control restores read as restored (WithReplacements)
//
// A decline's cell whose key an answered decision accepted a value for, and which stands within that value, is held
// against all three: the owner accepted its new level in its target's place (WithReplacements).
//
// A cell either reference measured that the newest record lacks, measures on another contract, environment or load
// start, or that too few readings judge, is unknown (holds), and an unknown is a problem here as a decline is, though a
// cycle files no row for one. So is a row whose activation is stale, and a carried reading the run owed (Record.Carry).
// A row the run's list leaves out (Row.Unchosen) or measures once (Row.MeasuredOnce) is compared with neither
// reference, as its carried readings are owed none: no cycle reads it again, so a cell of it too few readings judge was
// unknown for ever, 66 cells of six rows at scorecard-20261214T200235Z (SQA-851); a row the record lost, and a stale
// one, are still found. A held-out quality's decline is one where its cases say so, as a filed one is (judgeQuality),
// in the store the history was read from (ReadHistory): Flash Next's mmlu-pro, 13 cases right to wrong and 9 wrong to
// right, filed nothing and had still kept the campaign from closing (SQA-849). A history without that store judges
// declines by their values.
// The newest record may be the baseline itself, which compares the baseline with itself.
func (history History) CampaignFindings(baseline string, targets map[string]Target) ([]CampaignFinding, error) {
	start := slices.IndexFunc(history.records, func(record Record) bool { return record.Name == baseline })
	now, ok := history.Newest()
	if !ok || start < 0 {
		return nil, fmt.Errorf("the campaign needs its baseline %q among its records", baseline)
	}
	if start == len(history.records)-1 {
		// A campaign closed on the publication it adopts as its baseline compares the baseline with itself, its rolling
		// reference reading each cell's level from the records before it (judge). The close had refused it for want of a
		// record after it, and a cycle with nothing changed publishes none, so the next green publication the owner named
		// as the closing baseline could never close the campaign (SQA-850).
		history.records = append(slices.Clip(history.records), now)
	}
	first := history.records[start]
	if first.Machine != now.Machine {
		return nil, fmt.Errorf("the baseline %s and %s were read on different machines", baseline, now.Name)
	}
	frozen := Earlier(History{records: []Record{first, now}})
	frozen.judge(history.records[:start+1], true)
	campaign := slices.DeleteFunc(slices.Clone(history.records[start:]), func(record Record) bool { return record.Machine != now.Machine })
	rolling := Earlier(History{records: campaign})
	rolling.judge(history.records[:len(history.records)-1], false)
	var findings []CampaignFinding
	for _, reference := range []struct {
		against string
		record  *Record
	}{{againstFrozen, frozen}, {againstRolling, rolling}} {
		for _, pair := range now.Pairs(*reference.record) {
			if pair.After != nil && (pair.After.Unchosen || pair.After.MeasuredOnce) {
				continue
			}
			for _, column := range metric.Columns {
				for _, comparison := range pair.Compare(column) {
					why := comparison.Why
					if column == metric.Quality && comparison.Verdict == regressed && history.quality != nil {
						stands, said := history.quality(comparison)
						if !stands {
							continue
						}
						why += "; the decline stands because " + said
					}
					finding := CampaignFinding{Against: reference.against, Row: pair.Before.Name, Task: string(pair.Before.Task), Column: column,
						Measure: comparison.Then.Contract.Metric, Verdict: comparison.Verdict, Cause: comparison.Cause, Why: why}
					if comparison.Verdict == regressed && pair.After != nil {
						own, inherited := regressionKeys(*pair.After, column, comparison.Now)
						finding.keys = append(own, inherited...)
						finding.value, finding.direction = comparison.Now.Value, cmp.Or(comparison.Now.Direction, columnDirections[column])
						finding.environment = comparison.Now.Environment
					}
					findings = append(findings, finding)
				}
			}
		}
	}
	for _, row := range now.Rows {
		if row.Stale != "" {
			findings = append(findings, CampaignFinding{Against: againstRow, Row: row.Name, Task: string(row.Task), Verdict: Unknown, Cause: "a stale row", Why: "the row is stale: " + row.Stale})
		}
		if row.Unchosen || row.MeasuredOnce {
			continue
		}
		for _, column := range metric.Columns {
			for _, cell := range row.Measured(column) {
				if cell.Carried {
					findings = append(findings, CampaignFinding{Against: againstRow, Row: row.Name, Task: string(row.Task), Column: column, Measure: cell.Contract.Metric,
						Verdict: Unknown, Cause: "a carried reading", Why: "carried from its reading of " + cell.ReadOn()})
				}
			}
		}
	}
	sources, unbound, err := history.restorationSources(targets)
	if err != nil {
		return nil, err
	}
	restorations, err := history.restorations(now.Rows, targets, sources, unbound)
	return history.unreplaced(append(findings, restorations...)), err
}
