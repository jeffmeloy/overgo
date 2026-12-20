package scorecard

import (
	"context"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

// onMachine is the environments a scorecard reads its readings from, by their records' ids: every one the store holds that
// names the machine it is built for. A reading another machine took, or one whose environment the store cannot name,
// stands in no cell, so no record carries another machine's number beside its own (linux-baseline/one-environment).
type onMachine map[artifact.ID]bool

// environmentsOf is every environment the store holds that names machine.
func environmentsOf(ctx context.Context, store *overgodb.Store, machine runrecord.Machine) (onMachine, error) {
	environments := onMachine{}
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvidence, MediaType: runrecord.EnvironmentMediaType, Schema: runrecord.EnvironmentSchema,
		}},
		Order: overgodb.DocumentOldestFirst,
	}, runrecord.ParseEnvironment, func(_ overgodb.DocumentView, environment runrecord.Environment) error {
		if environment.Machine() == machine {
			environments[environment.ID] = true
		}
		return nil
	})
	return environments, err
}

// holds says an environment is one of the machine's: the readers keep only the readings it holds, before each keeps
// the newest (evaluation.LatestEvidence, evaluation.TranscriptionQualities).
func (environments onMachine) holds(environment artifact.ID) bool { return environments[environment] }

// nameDrivers has each reading of rows name the GPU driver it ran under (Cell.Driver), as its environment's record says,
// none where that names none: the store keeps the readings of every driver this machine has had, and a cell's newest may
// be of an earlier one than the record is built under.
func nameDrivers(ctx context.Context, store artifact.Reader, rows []Row) error {
	drivers := map[artifact.ID]string{}
	name := func(cell *Cell) error {
		if !cell.Environment.Valid() {
			return nil
		}
		driver, read := drivers[cell.Environment]
		if !read {
			environment, err := runrecord.RequireEnvironment(ctx, store, cell.Environment)
			if err != nil {
				return fmt.Errorf("scorecard: the environment %s: %w", cell.Environment, err)
			}
			driver = environment.Libraries.Driver
			drivers[cell.Environment] = driver
		}
		cell.Driver = driver
		return nil
	}
	for _, row := range rows {
		for column, cell := range row.Cells {
			if err := name(&cell); err != nil {
				return err
			}
			row.Cells[column] = cell
		}
		for _, cells := range [][]Cell{row.Lengths, row.Warm, row.Heldout} {
			for index := range cells {
				if err := name(&cells[index]); err != nil {
					return err
				}
			}
		}
	}
	return nil
}
