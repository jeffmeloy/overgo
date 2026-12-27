package scorecard

import (
	"cmp"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/scorecard/metric"
)

// ServingDeclines selects fresh serving comparisons using the same levels
// and peak accounting as the published gaps.
func (history History) ServingDeclines() []Answer {
	current, ok := history.Newest()
	if !ok || len(current.Commands) == 0 {
		return nil
	}
	reference := Reference(history)
	if reference == nil {
		return nil
	}
	var declines []Answer
	for _, pair := range current.Pairs(*reference) {
		if pair.After == nil {
			continue
		}
		for _, column := range repeated {
			for _, loss := range pair.Compare(column) {
				if loss.Verdict == regressed && servingReading(loss.Now) && !loss.Now.Carried && loss.Now.CodeCommit == current.Commit {
					declines = append(declines, Answer{*pair.After, column, loss.Now})
				}
			}
		}
	}
	return declines
}

// ExplainDecline narrows a published serving loss. Only independent measurements
// of the bound command contribute. A carried value or an older attempt included
// in a run's repeat window is not a measurement of the publishing revision.
// reached returns the commits touching either execution and whether the change
// was isolated to a single parent-child pair.
func (history History) ExplainDecline(answer Answer, key, command string, reached func(good, bad string) ([]string, bool, error)) string {
	current, ok := history.Newest()
	now, column := answer.Cell, answer.Column
	if !ok || !slices.Contains(repeated, column) || !servingReading(now) || !now.Contract.Scope.Valid() ||
		!now.Environment.Valid() || now.Driver == "" || !now.Policy.Valid() || current.MachineIdentity == "" ||
		now.Contract.timesItsLoad() && now.Start == "" || !artifact.ValidHexDigest(key) || !artifact.ValidHexDigest(command) {
		return "cause unknown (incomplete request or environment)"
	}

	samples := history.matchedRuns(answer, key, command)
	if len(samples) < 2 || samples[len(samples)-1].Source != now.Source {
		return "cause unknown (no matched measurements)"
	}
	return answer.explainLoss(samples, reached)
}

// matchedRuns excludes changed requests, historical carries and overlapping
// attempts. The current publication must supply its own independent reading.
func (history History) matchedRuns(answer Answer, key, command string) []Cell {
	current, _ := history.Newest()
	now, column := answer.Cell, answer.Column
	var samples []Cell
	seen := map[artifact.ID]bool{}
	last := -1
	for index, record := range history.records {
		if record.Machine != current.Machine || record.MachineIdentity != current.MachineIdentity ||
			record.Commit == "" || record.Cycle != record.Commit || record.Commands[key] != command {
			continue
		}
		at := predecessor(record.Rows, answer.Row)
		if at < 0 || record.Rows[at].Model != answer.Row.Model {
			continue
		}
		for _, cell := range record.Rows[at].Measured(column) {
			if now.excludesFillingExperts {
				cell = cell.workingPeak()
			}
			if !servingReading(cell) || cell.Carried || cell.unnamedMedian() || cell.CodeCommit != record.Commit ||
				cell.Contract != now.Contract || cell.Policy != now.Policy || cell.Driver != now.Driver ||
				cell.Unit != now.Unit || cell.Prompt != now.Prompt || cell.Tokens != now.Tokens ||
				cell.Value <= 0 && column != metric.PeakMemory || cell.RunRepeats < 0 ||
				cell.RunRepeats > len(cell.Repeats) || len(cell.Repeats) != len(cell.RepeatSources) {
				continue
			}
			if cause, _ := unjudgeable(column, cell, now); cause != "" {
				continue
			}
			attempts := cell.runAttempts()
			if !slices.Contains(attempts, cell.Source) || slices.ContainsFunc(attempts, func(id artifact.ID) bool { return !id.Valid() || seen[id] }) {
				continue
			}
			for _, id := range attempts {
				seen[id] = true
			}
			samples = append(samples, cell)
			last = index
			break
		}
	}
	if last != len(history.records)-1 {
		return nil
	}
	return samples
}

// explainLoss compares the first bad run with the last good one. A matched
// parent recovery immediately followed by another loss can verify that pair.
func (answer Answer) explainLoss(samples []Cell, reached func(good, bad string) ([]string, bool, error)) string {
	now, column := answer.Cell, answer.Column
	// Freeze the level and spread before the first loss. A subsequent bad
	// reading cannot widen its own allowance or move the boundary forward.
	direction := cmp.Or(now.Direction, columnDirections[column])
	var values []float64
	var level, allowance float64
	first, replayed := 0, false
	for i := 1; i < len(samples); i++ {
		last, next := samples[i-1], samples[i]
		values = append(values, last.Value)
		if first > 0 {
			if worse(direction, next.Value, level, allowance) {
				continue
			}
			// An independent A-B-A-B sequence has to recover on A and
			// reproduce the loss on B against the original allowance.
			if i == first+1 && i+1 < len(samples) {
				a, b := samples[first-1], samples[first]
				repeat := samples[i+1]
				if next.CodeCommit == a.CodeCommit && repeat.CodeCommit == b.CodeCommit &&
					a.Newest > 0 && a.Newest < b.Newest && b.Newest < next.Newest && next.Newest < repeat.Newest &&
					worse(direction, b.Value, a.Value, allowance) && worse(direction, repeat.Value, next.Value, allowance) &&
					worse(direction, repeat.Value, level, allowance) {
					replayed = true
					continue
				}
			}
			first, replayed = 0, false
			continue
		}
		prior := values[max(0, i-referenceWindow):]
		if len(prior) < fewestReadings {
			prior = slices.Clone(last.Repeats[:last.RunRepeats])
			slices.Reverse(prior)
		}
		if len(prior) >= fewestReadings {
			level, _, allowance = bestLevel(prior, direction, column != metric.PeakMemory)
			if !worse(direction, last.Value, level, allowance) && worse(direction, next.Value, level, allowance) {
				first = i
			}
		}
	}
	if first == 0 {
		return "cause unknown (no loss established beyond matched prior variation)"
	}
	good, bad := samples[first-1], samples[first]
	said := fmt.Sprintf("first measured bad %.12s after %.12s (level %g %s, allowed %g)", bad.CodeCommit, good.CodeCommit, level, now.Unit, allowance)
	commits, isolated, err := reached(good.CodeCommit, bad.CodeCommit)
	if err != nil {
		return said + ", cause unknown (" + err.Error() + ")"
	}
	if len(commits) == 0 {
		return said + ", cause unknown (no change to executed code)"
	}
	if replayed && isolated && len(commits) == 1 && commits[0] == bad.CodeCommit {
		return said + fmt.Sprintf(", verified single cause %.12s (matched parent and child replayed)", bad.CodeCommit)
	}
	return said + ", implicated range " + strings.Join(commits, " ") + ", cause unknown"
}
