package scorecard

import (
	"cmp"
	"slices"

	"overgo/internal/evaluation"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
)

// MoveKind is how a row or cell moved between two records: "changed", a cell
// both records measure on one contract whose value changed; "measured", a cell
// that gained its measure; "unmeasured", one that lost it; "unknown", one both
// measure that nothing compares, as when they measured it on different
// contracts; "added", a row that is new; or "removed", one that is gone.
type MoveKind string

// The kinds of move (MoveKind), as a caller that prints or groups a move reads them.
const (
	// MoveChanged is a cell both records measure on one contract, whose value changed.
	MoveChanged MoveKind = "changed"
	// MoveMeasured is a cell that gained its measure.
	MoveMeasured MoveKind = "measured"
	// MoveUnmeasured is a cell that lost its measure.
	MoveUnmeasured MoveKind = "unmeasured"
	// MoveUnknown is a cell both records measure that nothing compares, as on different contracts.
	MoveUnknown MoveKind = "unknown"
	// MoveEnvironment is a like-for-like shift across drivers.
	MoveEnvironment MoveKind = "environment change"
	// MoveAdded is a row that is new.
	MoveAdded MoveKind = "added"
	// MoveRemoved is a row that is gone.
	MoveRemoved MoveKind = "removed"
)

// Move is one thing that moved from a previous record to the current one: a
// row that came or went, or one of its cells. Reason says why a cell lost its
// measure or has no comparison; Direction is the way the cell's metric
// improves, empty where nothing says; Prompt is the prompt length of a
// longer prompt's first output, zero for every other cell.
type Move struct {
	Name      string
	Task      string
	Kind      MoveKind
	Column    metric.Name
	Before    float64
	After     float64
	Unit      string
	Reason    string
	Direction runrecord.Direction
	Prompt    int
}

// Advantage is how far a changed cell moved toward what a user wants:
// positive when it improved, negative when it got worse, zero when its
// metric names no direction or the move is not a change on one contract.
func (move Move) Advantage() float64 {
	if move.Kind != MoveChanged {
		return 0
	}
	advantage, _ := move.Direction.Advantage(move.After, move.Before)
	return advantage
}

// columnDirections are the way each column besides held-out quality
// improves: throughput rises and every cost falls. A held-out quality's cell
// names its own direction.
var columnDirections = map[metric.Name]runrecord.Direction{
	metric.Throughput:  runrecord.DirectionMaximize,
	metric.FirstOutput: runrecord.DirectionMinimize,
	metric.Failures:    runrecord.DirectionMinimize,
	metric.Load:        runrecord.DirectionMinimize,
	metric.PeakMemory:  runrecord.DirectionMinimize,
	metric.SetupSteps:  runrecord.DirectionMinimize,
}

// Moves lists what moved to the history's newest record since the record before it, as the store judges both (History),
// through the comparison the cycle files declines by: rows pair by model and task, each cell is compared with its newest
// earlier reading on a contract it measures (Earlier), so a reading the store set aside since its record was published
// is no baseline and the cell is compared with the reading before it, a cell both measure moves only where they
// measured it on one contract, and one they measured on different contracts is Unknown, never better or worse. A row
// is added or removed by the record before the newest alone: one gone before it moved before it. Rows come in the
// newest record's order, their cells in column order and then each longer prompt's first output, then the gone rows.
// None until two records are published.
func Moves(history History) []Move {
	earlier := Earlier(history)
	if earlier == nil {
		return nil
	}
	previous, current := history.records[len(history.records)-2], history.records[len(history.records)-1]
	held := func(row Row) bool {
		return slices.ContainsFunc(previous.Rows, func(one Row) bool { return one.Model == row.Model && one.Task == row.Task })
	}
	var moves []Move
	for _, pair := range current.Pairs(*earlier) {
		row := cmp.Or(pair.After, pair.Before)
		switch {
		case pair.After == nil && held(*pair.Before):
			moves = append(moves, Move{Name: row.Name, Task: string(row.Task), Kind: MoveRemoved})
			continue
		case pair.After == nil:
			continue
		case pair.Before == nil || predecessor(previous.Rows, *pair.After) < 0:
			moves = append(moves, Move{Name: row.Name, Task: string(row.Task), Kind: MoveAdded})
			continue
		}
		for _, column := range metric.Columns {
			if move, moved := cellMove(*row, column, pair.After.Cells[column], pair.Before.Cells[column], pair.Compare(column)); moved {
				moves = append(moves, move)
			}
		}
		// A longer prompt's first output and peak memory move on their own, beside the row's own.
		for _, column := range LengthColumns {
			for _, length := range evaluation.PromptLengths {
				now, then := pair.After.length(column, length), pair.Before.length(column, length)
				if move, moved := cellMove(*row, column, now, then, pair.Compare(column)); moved {
					move.Prompt = length
					moves = append(moves, move)
				}
			}
		}
	}
	return moves
}

// cellMove is how a row's cell of a column moved from then to now, and false
// where it did not: the comparisons are the column's, of which those of the
// cell's own prompt length say it has no comparison.
func cellMove(row Row, column metric.Name, now, then Cell, comparisons []Comparison) (Move, bool) {
	then, now = comparablePeaks(column, then, now)
	move := Move{Name: row.Name, Task: string(row.Task), Column: column, Before: then.Value, After: now.Value, Unit: now.Unit,
		Direction: cmp.Or(now.Direction, columnDirections[column])}
	unlike := slices.IndexFunc(comparisons, func(compared Comparison) bool {
		return compared.Verdict != regressed && compared.Then.Prompt == then.Prompt && compared.Then.Contract == then.Contract
	})
	switch {
	case now.Measured() && !then.Measured():
		move.Kind = MoveMeasured
	case then.Measured() && !now.Measured():
		move.Kind, move.Reason = MoveUnmeasured, now.Reason
	case !now.Measured():
		return move, false
	case unlike >= 0:
		move.Kind, move.Reason = MoveUnknown, comparisons[unlike].Why
		if comparisons[unlike].Verdict == EnvironmentChange {
			move.Kind = MoveEnvironment
		}
	case then.Served() && then.Environment != now.Environment:
		// A matched reading within prior variation keeps the reference.
		return move, false
	case now.Contract != then.Contract:
		// The two headline cells are of two contracts, as when a row's headline suite changed and
		// the earlier one is still measured beside it. Their difference is no move of either.
		move.Kind, move.Reason = MoveUnknown, ContractDifference(now.Contract, then.Contract)
	case now.Value != then.Value:
		move.Kind = MoveChanged
	default:
		return move, false
	}
	return move, true
}

// length is the row's reading of a column at a fresh prompt of length tokens,
// a gap where none was read.
func (row Row) length(column metric.Name, length int) Cell {
	cells := row.LengthCells(column)
	if at := slices.IndexFunc(cells, func(cell Cell) bool { return cell.Prompt == length }); at >= 0 {
		return cells[at]
	}
	return gap("no attempt read " + freshPrompt(length))
}
