package scorecard

import (
	"context"
	"errors"
	"maps"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/tensorstats"
)

// JudgeAgreement is what a cell of two judges' agreement stands on (agreementCell): the judge the calibration suites
// name, by the file they name it by, and the record of its reading of the same calibration, whose answers the row's own
// are ranked against.
type JudgeAgreement struct {
	Judge  string      `json:"judge"`
	Record artifact.ID `json:"record"`
}

// agreementMetric names a cell of two judges' agreement, followed by the judge the row's is ranked against.
const agreementMetric = "rank-agreement."

// calibrates says a cell reads a judge's calibration, a compared version's reading or two judges' agreement: it is no
// quality of the model's use, and heads nothing.
func (c Cell) calibrates() bool { return c.Version != nil || c.Agreement != nil }

// judgeAgreements gives the row of each judge the calibration suites do not name (evaluation.CalibratedJudges, by the
// file name of the row's model, as cmd/validate finds the judge it calibrates) a held-out cell for each calibration both
// it and the named judge answered (agreementCell). A calibration is found by its measure, its source and the names of
// its cases, which both judges' readings share while their sets do not: each judge's prompts name its media by a
// reference that holds the judge's own identity (evaluation.MediaInput.Reference). A calibration the rows of two named
// judges read names no first judge, and no agreement is read of it. The suites are read only where a row holds a
// calibration's reading.
func judgeAgreements(ctx context.Context, store *overgodb.Store, rows []Row, locations map[artifact.ID]string) error {
	versioned := func(cell Cell) bool { return cell.Version != nil }
	if !slices.ContainsFunc(rows, func(row Row) bool { return slices.ContainsFunc(row.Heldout, versioned) }) {
		return nil
	}
	named, err := evaluation.CalibratedJudges(store.DataRoots().Datasets)
	if err != nil {
		return err
	}
	judge := func(row Row) string { return filepath.Base(locations[row.Model]) }
	// firsts holds, by measure, each named judge's newest reading of the calibration: a row's readings arrive newest
	// first (qualityCell).
	firsts := map[string]map[string]Cell{}
	for _, row := range rows {
		if !named[judge(row)] {
			continue
		}
		for _, cell := range row.Heldout {
			if !versioned(cell) {
				continue
			}
			if firsts[cell.Measure] == nil {
				firsts[cell.Measure] = map[string]Cell{}
			}
			if _, kept := firsts[cell.Measure][judge(row)]; !kept {
				firsts[cell.Measure][judge(row)] = cell
			}
		}
	}
	for index, row := range rows {
		if named[judge(row)] {
			continue
		}
		var read []artifact.ID
		var agreements []Cell
		for _, cell := range row.Heldout {
			first := firsts[cell.Measure]
			if !versioned(cell) || len(first) != 1 || slices.Contains(read, cell.Source) {
				continue
			}
			read = append(read, cell.Source)
			for name, reading := range first {
				if agreement, agreed := agreementCell(ctx, store, name, reading, cell); agreed {
					agreements = append(agreements, agreement)
				}
			}
		}
		rows[index].Heldout = append(rows[index].Heldout, agreements...)
	}
	return nil
}

// agreementCell is a judge's agreement with judge, the one the calibration suites name, on one calibration: both
// judges' kept answers to every case the named judge's suite declares (evaluation.CaseMedia), matched by case name
// (evaluation.DeclaredCases), each case scored by the probability its answer gave the right choice, else by whether it
// was right (evaluation.CaseScores); an output's score the mean of its cases', the questions of one picture or clip read
// together as the suite names what each asks about, taken in the order of the outputs' names; and Kendall's tau-b of the
// two judges' scores of the outputs (tensorstats.KendallTauB). It is second's cell, a compared version's reading of the
// row's own record, with the tau as its value, which a judge that ranks the outputs more as the named one does reads
// higher, the outputs ranked as its cases, the tau's jackknife error as its noise, and its metric naming judge. A later
// reading lower than the cell's own earlier ones is a decline judged by that noise (Reference, Supported), and none is a
// fixed floor. A case either judge left unanswered, or answered beyond what the suite declares, leaves the cell
// unjudged, its reason naming the case: an agreement over the cases both answered ranked fewer outputs than the suite
// asks about, unseen (judge-agreement-cases/do). Where either record's answers or the suite's cases cannot be read the
// cell is unjudged the same way, its reason saying why. False where no tau is defined.
func agreementCell(ctx context.Context, store *overgodb.Store, judge string, first, second Cell) (Cell, bool) {
	cell := second
	cell.Version, cell.Agreement = nil, &JudgeAgreement{Judge: judge, Record: first.Source}
	cell.Contract.Metric = agreementMetric + judge
	cell.Label = strings.Replace(second.Label, second.Contract.Metric, cell.Contract.Metric, 1)
	firstScores, firstErr := evaluation.CaseScores(ctx, store, first.Source)
	secondScores, secondErr := evaluation.CaseScores(ctx, store, second.Source)
	media, mediaErr := evaluation.CaseMedia(ctx, store, first.Source)
	if err := errors.Join(firstErr, secondErr, mediaErr); err != nil {
		cell.Value, cell.Cases, cell.Noise = 0, 0, 0
		cell.Reason = "the two judges' agreement cannot be read: " + err.Error()
		return cell, true
	}
	cases, err := evaluation.DeclaredCases(media, firstScores, secondScores)
	if err != nil {
		cell.Value, cell.Cases, cell.Noise = 0, 0, 0
		cell.Reason = "the two judges' agreement is read over every case their suite declares, and none is read over fewer: " + err.Error()
		return cell, true
	}
	// scored sums, by output, each judge's scores of its cases, and counts them.
	type scored struct {
		first, second float64
		cases         int
	}
	outputs := map[string]scored{}
	for _, name := range cases {
		total := outputs[media[name]]
		total.first, total.second, total.cases = total.first+firstScores[name], total.second+secondScores[name], total.cases+1
		outputs[media[name]] = total
	}
	var firsts, seconds []float64
	for _, name := range slices.Sorted(maps.Keys(outputs)) {
		total := outputs[name]
		firsts, seconds = append(firsts, total.first/float64(total.cases)), append(seconds, total.second/float64(total.cases))
	}
	agreement, ok := tensorstats.KendallTauB(firsts, seconds)
	if !ok {
		return Cell{}, false
	}
	cell.Value, cell.Cases, cell.Noise = agreement.Tau, uint64(agreement.Units), agreement.Noise
	return cell, true
}
