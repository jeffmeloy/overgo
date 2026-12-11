package main

import (
	"context"

	"overgo/internal/discovery"
	"overgo/internal/overgodb"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	llamaserver "overgo/internal/server"
)

// serverScorecard reads the user scorecard from the store over the server's
// memo, writing nothing, each row's cells
// in the order a user meets them.
func serverScorecard(ctx context.Context, store *overgodb.Store, memo *discovery.Memo) ([]llamaserver.ScorecardRow, error) {
	built, err := scorecard.BuildOver(ctx, store, memo)
	if err != nil {
		return nil, err
	}
	shown := make([]llamaserver.ScorecardRow, 0, len(built.Rows))
	for _, row := range built.Rows {
		cells := make([]llamaserver.ScorecardCell, 0, len(metric.Columns))
		for _, name := range metric.Columns {
			cell, found := row.Cells[name]
			if !found {
				cell.Reason = "the scorecard reads no " + string(name)
			}
			cells = append(cells, shownCell(name, cell))
		}
		var lengths []llamaserver.ScorecardCell
		for _, length := range row.Lengths {
			lengths = append(lengths, shownCell(metric.FirstOutput, length))
		}
		shown = append(shown, llamaserver.ScorecardRow{Model: row.Model, Name: row.Name, Task: string(row.Task), Recipe: row.Recipe, Cells: cells, Lengths: lengths})
	}
	return shown, nil
}

// shownCell is a cell as the page reads it: its value, unit and source; for a
// held-out quality the metric it measures and the direction it improves in;
// and a trained model's base value, which it reads against.
func shownCell(name metric.Name, cell scorecard.Cell) llamaserver.ScorecardCell {
	return llamaserver.ScorecardCell{Metric: string(name), Value: cell.Value, Unit: cell.Unit, Label: cell.Label, Source: cell.Source, Reason: cell.Reason,
		Measure: cell.Contract.Metric, Direction: string(cell.Direction), Base: cell.Base, Prompt: cell.Prompt}
}

// scorecardHistory reads what moved to the newest scorecard published beside the store at storeRoot since the one
// before it, as the scorecard package compares them (scorecard.Moves) and as the store the server holds judges their
// readings now (scorecard.ReadHistory): a reading set aside since its record was published is no move. The history
// page reads the store the handler holds, so a request opens and replays no store. There is none until two are
// published or without a store.
func scorecardHistory(storeRoot string) llamaserver.ScorecardHistoryReader {
	if storeRoot == "" {
		return nil
	}
	return func(ctx context.Context, store *overgodb.Store) (*llamaserver.ScorecardHistory, error) {
		history, err := scorecard.ReadHistory(ctx, store, scorecard.Directory(storeRoot))
		if err != nil {
			return nil, err
		}
		previous := scorecard.Earlier(history)
		if previous == nil {
			return nil, nil
		}
		current, _ := history.Newest()
		shown := &llamaserver.ScorecardHistory{Previous: previous.Commit, Current: current.Commit, Moves: []llamaserver.ScorecardMove{}}
		for _, move := range scorecard.Moves(history) {
			shown.Moves = append(shown.Moves, llamaserver.ScorecardMove{Name: move.Name, Task: move.Task, Kind: moveKind(move), Metric: string(move.Column),
				Before: move.Before, After: move.After, Unit: move.Unit, Reason: move.Reason, Prompt: move.Prompt})
		}
		return shown, nil
	}
}

// moveKind names a move as the page groups it: a change on one contract is
// better or worse by its metric's direction, and stays changed where the
// metric names none.
func moveKind(move scorecard.Move) string {
	switch advantage := move.Advantage(); {
	case advantage > 0:
		return "better"
	case advantage < 0:
		return "worse"
	}
	return string(move.Kind)
}
