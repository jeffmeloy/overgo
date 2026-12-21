package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/landing"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
)

// uncovered checks a closing publication against the timing requests
// only. It is never a reason to start a run beside an ordinary edit.
func uncovered(ctx context.Context, root, storeRoot string, store *overgodb.Store, history scorecard.History, record scorecard.Record, cells *plan.MeasurementPhase) ([]plan.DueCell, error) {
	if cells == nil || cells.Cells == nil || record.Cycle == "" {
		return []plan.DueCell{{Why: "no closing timing run for the published record"}}, nil
	}
	compared := comparedBefore(history, record.Machine, record.Commit)
	selected, err := eligibleCells(ctx, root, store, compared)
	if err != nil {
		return nil, err
	}
	selected, err = reachedPlan(selected, root, storeRoot, compared)
	if err != nil {
		return nil, err
	}
	finding, err := coverage(root, storeRoot, selected, record, *cells)
	if err != nil {
		return nil, err
	}
	if finding != "" {
		return []plan.DueCell{{Why: finding}}, nil
	}
	timings := make([]ModelValidation, len(selected.Run))
	for i, request := range selected.Run {
		timings[i] = request.ModelValidation
	}
	return dueCells(ctx, root, storeRoot, record, selected, timings)
}

// underAnotherDriver is the one finding of a record read under another driver, card or device library than this machine
// has now, or one that names none (scorecard.Record's MachineIdentity), and nothing where they are the same. No file of
// the checkout changes as a driver does, so every cell had kept its credit through the upgrade of 2026-12-19 (SQA-932).
func underAnotherDriver(record scorecard.Record) []plan.DueCell {
	identity := plan.MachineIdentity()
	if record.MachineIdentity == identity {
		return nil
	}
	return []plan.DueCell{{Why: fmt.Sprintf("%s was read under %q, not under this machine's driver, cards and device libraries, %q, so every timing is due",
		record.Name, record.MachineIdentity, identity)}}
}

// dueCells checks current source and runtime identity for a closing publication.
// The measurement trigger never consults these results for ordinary edits.
func dueCells(ctx context.Context, root, storeRoot string, record scorecard.Record, selected Plan, registered []ModelValidation) ([]plan.DueCell, error) {
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return nil, err
	}
	if record.Machine != machine {
		return []plan.DueCell{{Why: fmt.Sprintf("%s was read on %+v, not on this machine, %+v, so every timing is due", record.Name, record.Machine, machine)}}, nil
	}
	if due := underAnotherDriver(record); due != nil {
		return due, nil
	}
	reach, err := reachedCells(ctx, root, storeRoot, &record, registered)
	if err != nil {
		return nil, err
	}
	var due []plan.DueCell
	chosen := map[string]bool{}
	for _, sel := range selected.Run {
		cell := sel.ModelValidation
		key, name := cellKey(cell), displayName(cell)+" "+cell.Validation
		chosen[key] = true
		if !reach.chosen(cell) {
			continue
		}
		if cell.Withheld != "" {
			due = append(due, plan.DueCell{Cell: name, Why: "its inputs cannot be judged, so it is measured whatever a run of it found before: " + cell.Withheld})
		} else if reach.every {
			due = append(due, plan.DueCell{Cell: name, Why: "no comparable source or machine identity"})
		} else {
			due = append(due, plan.DueCell{Cell: name, Why: fmt.Sprintf("since the cycle at %.12s, %s", record.Commit, reach.why[key])})
		}
	}
	for _, key := range slices.Sorted(maps.Keys(record.Commands)) {
		if !chosen[key] {
			due = append(due, plan.DueCell{Why: "the publication covers a cell a cycle no longer chooses: " + key})
		}
	}
	return due, nil
}

// publishedCells is the cells phase of the measurement run the trunk of the checkout at root keeps, where that run
// published record: it names record as its publication, by name and digest, at the record's commit. None where the run
// on record is another's, or none is: what its cells read of the data root is then not on record, and only the cells
// themselves are judged (uncovered).
func publishedCells(ctx context.Context, root string, record scorecard.Record) (*plan.MeasurementPhase, error) {
	trunk, err := processlock.RepositoryTrunkOf(ctx, root)
	if err != nil || trunk.Checkout() == "" {
		return nil, err
	}
	run, recorded, err := plan.ReadMeasurementRun(trunk)
	if err != nil || !recorded || run.Commit != record.Commit {
		return nil, err
	}
	var cells *plan.MeasurementPhase
	named := false
	for index, phase := range run.Phases {
		switch phase.Name {
		case plan.PhaseCells:
			cells = &run.Phases[index]
		case plan.PhasePublication:
			named = phase.Publication == record.Name+" "+record.Digest
		}
	}
	if !named {
		return nil, nil
	}
	return cells, nil
}

// notCovered is the refusal of a publication that no longer covers what a cycle measures: each thing it does not, and
// why, with what closes it.
func notCovered(record scorecard.Record, due []plan.DueCell) error {
	lines := make([]string, len(due))
	for index, cell := range due {
		lines[index] = cell.String()
	}
	return fmt.Errorf("%s no longer covers what a cycle measures now, in %d finding(s); run a measurement cycle before landing:\n  %s", record.Name, len(due), strings.Join(lines, "\n  "))
}

// checkCovered prevents writing claims from a stale publication to
// the README. A read of the live scorecard makes no publication claim.
func checkCovered(ctx context.Context, root, storeRoot string, store *overgodb.Store, history scorecard.History) error {
	record, _ := history.Newest()
	if record.Cycle == "" {
		closure, err := scorecard.SurfaceClosure(ctx, root)
		if err != nil {
			return err
		}
		last, moved, err := scorecard.LandingsThatMovedTheSurface(ctx, root, scorecard.Directory(storeRoot), closure)
		if err == nil && moved > 0 {
			return notCovered(record, []plan.DueCell{{Why: fmt.Sprintf("what a cycle measures moved in %d commit(s) since published scorecard %.12s", moved, last)}})
		}
		return err
	}
	cells, err := publishedCells(ctx, root, record)
	if err != nil {
		return err
	}
	due, err := uncovered(ctx, root, storeRoot, store, history, record, cells)
	if err != nil || len(due) == 0 {
		return err
	}
	return notCovered(record, due)
}

// answerCycleDue always reports outstanding lane tests. Only an explicit
// closing step needs to inspect the catalog and the last publication.
func answerCycleDue(ctx context.Context, output io.Writer, root, storeRoot string) error {
	answer := plan.CycleDue{Cells: []plan.DueCell{}, Tests: []plan.DueCell{}}
	document, err := plan.Load(filepath.Join(root, plan.Path))
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	if plan.JudgedByEveryModel(plan.DispatchOf(document).Verify) {
		storeRoot, err = filepath.Abs(storeRoot)
		if err != nil {
			return err
		}
		store, err := overgodb.OpenReadOnly(storeRoot)
		if err != nil {
			return err
		}
		defer store.Close()
		history, err := scorecard.ReadHistory(ctx, store, scorecard.Directory(storeRoot))
		if err != nil {
			return err
		}
		if record, published := history.Newest(); published {
			answer.Record, answer.Commit = record.Name, record.Commit
			cells, err := publishedCells(ctx, root, record)
			if err != nil {
				return err
			}
			due, err := uncovered(ctx, root, storeRoot, store, history, record, cells)
			if err != nil {
				return err
			}
			answer.Cells = append(answer.Cells, due...)
		}
	}
	tests, err := dueTests(ctx, root)
	if err != nil {
		return err
	}
	answer.Tests = append(answer.Tests, tests...)
	return clioptions.WritePrettyJSON(output, answer)
}

// dueTests names the tests of the cycle's lanes whose last result, as the trunk of the checkout at root keeps it, no
// longer says what the test does at the checkout's HEAD, by the one rule a re-test leaves out what it would only repeat
// by (landing.StandingResults), each with the commit its result is of and why its lane's package reach judged it where
// what its run executed did not. A test no lane has run is named by no result, and the lanes' run lists it.
func dueTests(ctx context.Context, root string) ([]plan.DueCell, error) {
	kept, err := processlock.RepositoryTrunkOf(ctx, root)
	if err != nil || kept.Checkout() == "" {
		return nil, err
	}
	results, err := plan.ReadTestResults(kept)
	if err != nil || len(results) == 0 {
		return nil, err
	}
	lanes, err := cycleSuites(ctx, root)
	if err != nil {
		return nil, err
	}
	standing, err := landing.StandingResults(ctx, root, kept, results)
	if err != nil {
		return nil, err
	}
	var due []plan.DueCell
	for _, key := range slices.Sorted(maps.Keys(results)) {
		result := results[key]
		pkg, test, named := strings.Cut(key, " ")
		directory, ours := strings.CutPrefix(pkg, modulePrefix)
		if !named || !ours || !slices.ContainsFunc(lanes, func(lane landing.CycleLane) bool { return lane.Name == result.Lane }) {
			continue
		}
		stands := standing(result.Lane, "./"+directory, key)
		if stands.Holds {
			continue
		}
		why := fmt.Sprintf("what it executes or reads has changed since its last result, at %.12s in the lane %s", result.Commit, result.Lane)
		if stands.Fallback != "" {
			why += ": " + string(stands.Fallback) + ", and a change since reaches its lane's packages"
		}
		due = append(due, plan.DueCell{Cell: directory + " " + test, Why: why})
	}
	return due, nil
}
