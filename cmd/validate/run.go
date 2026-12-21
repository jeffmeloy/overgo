package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/gitauthority"
	"overgo/internal/gomodule"
	"overgo/internal/gosource"
	"overgo/internal/inferencesurface"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/latentvideo"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/servingattempt"
	"overgo/internal/testevidence"
	"overgo/internal/textcheck"
	"overgo/internal/trainingworkflow"
	"overgo/internal/verifycmd"
)

// guardCorpus is the fixed corpus a text guard cell re-acquires under, so a re-run binds evidence at the current
// surface; it runs to its end, under no deadline (no-clocks/own-budgets).
const guardCorpus = "cmd/longform/testdata/guard-corpus.txt"

// videoUserSize and imageUserSize are the cells that time a model's request at the size a person asks for, the page's
// defaults (mediacapability.PersonRequest), where its proof times a small one: 81 frames at 832 by 480 for Wan, about
// six minutes; 2048 by 2048 for Krea-2-Turbo and SenseNova, 1024 by 1024 for MOSS-Image-SFT.
const (
	videoUserSize = "video-user-size"
	imageUserSize = "image-user-size"
)

// reacquireCommand builds the command that re-acquires one validation cell's
// evidence into store, the one store this command selected and read, so the
// producer never resolves a default of its own. It binds only the commands
// whose invocation is fully determined by the cell as its records were read;
// an unbound cell, such as a projection proof nothing committed grounds,
// returns why, so -run reports incomplete coverage rather than fabricating a
// wrong command. A DNA model's guard cell is owned by its smoke run, never
// the text guard.
func reacquireCommand(cell ModelValidation, store string) (string, []string, error) {
	switch cell.Validation {
	case trainingProof:
		args, err := trainingRun(cell)
		if err != nil {
			return "", nil, err
		}
		return "go", args, nil
	case projectionProof:
		args, err := projectionRun(cell)
		if err != nil {
			return "", nil, err
		}
		return "go", args, nil
	case judgeCalibration:
		args, err := judgeCalibrationRun(cell)
		return "go", args, err
	case upscaleReading:
		// The command a data root keeping no reading is refused with, as it is written, run with the data root of the
		// store the run selected (cellCommand).
		words := strings.Fields(latentvideo.ReadUpscaleLevelsCommand)
		return words[0], words[1:], nil
	case "guard":
		switch {
		case dnaGuard(cell):
			return "go", smokeCommand(cell.Model), nil
		case cell.Location == "":
			return "", nil, errors.New("guard re-acquisition needs a served model location")
		}
		return "go", []string{
			"run", "./cmd/longform", "-guard", "-publish",
			"-corpus", guardCorpus, cell.Location,
		}, nil
	case "image-proof", "video-proof", "speech-proof", "vqa-proof", "specialized-proof", servingValidation:
		// A media, specialized or inference model is measured the way its
		// users meet it: its active recipe runs the request its verification
		// ran, and the run is recorded as the serving attempt the scorecard
		// reads. An inference runner opens the weights file it serves; every
		// other capability resolves the directory the model was registered
		// from, its configuration beside its weights.
		path := cell.Directory
		if cell.Validation == servingValidation {
			path = cell.Location
		}
		if path == "" {
			return "", nil, errors.New("a capability measurement needs the model's registered directory, or a served model's weights file")
		}
		return "go", []string{"run", "./cmd/recipe", "measure", "-task", string(cell.Kind), path}, nil
	case videoUserSize, imageUserSize:
		// A person's request, beside the small one its proof times, on the directory that proof reads.
		if cell.Directory == "" {
			return "", nil, errors.New("a capability measurement needs the model's registered directory")
		}
		return "go", []string{"run", "./cmd/recipe", "measure", "-task", string(cell.Kind), "-user-size", cell.Directory}, nil
	}
	if !benchmark(cell) {
		return "", nil, fmt.Errorf("no re-acquisition command bound for %s/%s", cell.Kind, cell.Validation)
	}
	if cell.Location == "" {
		return "", nil, errors.New("a benchmark needs the model's location")
	}
	// A benchmark is one evaluate worker over the model and the family's
	// suite, under the protocol of the record it replaces.
	args := []string{
		"run", "./cmd/evaluate", "-all", "-worker", "-model-path", cell.Location,
		"-family", cell.Validation,
	}
	if cell.Protocol == evaluation.PromptingChatTemplate.Label() {
		args = append(args, "-protocol", cell.Protocol)
	}
	return "go", args, nil
}

// runScope is what -run executes: the whole cycle, the background cells alone
// (which the loop asks for after the scorecard's gaps are filed), one part of the
// cycle so the loop runs its checks before its cells, or the cells' preflight.
type runScope int

const (
	scopeCycle runScope = iota
	scopeBackground
	scopeCells
	scopeLanes
	scopePreflight
)

// runScopeOf names the scope the flags select; the narrowing flags exclude
// one another.
func runScopeOf(background, cellsOnly, lanesOnly, preflight bool) (runScope, error) {
	given := 0
	for _, narrowed := range []bool{background, cellsOnly, lanesOnly, preflight} {
		if narrowed {
			given++
		}
	}
	switch {
	case given > 1:
		return scopeCycle, errors.New("validate: -background, -cells, -lanes and -preflight select different runs; give at most one")
	case background:
		return scopeBackground, nil
	case cellsOnly:
		return scopeCells, nil
	case lanesOnly:
		return scopeLanes, nil
	case preflight:
		return scopePreflight, nil
	}
	return scopeCycle, nil
}

// executeRun runs the checks the cells depend on, each cell's preflight and
// then the cycle lanes, and only when the lanes pass the cells the scorecard
// waits on, smallest-first through the process owner, each into the selected store;
// the scope narrows that to the background cells, the blocking cells, the
// lanes or the preflight. A cell or lane is acquired only as
// acquire judges its run, so a go test passes by the outcomes it requires,
// never by its exit. One that fails is reported, not accepted, and the rest
// still run: one model's broken measurement withholds no other's, and a
// blocking failure fails the cycle. One whose required tests only
// declared themselves inapplicable here acquired nothing and withholds too,
// reported apart from the failures, as cells without a bound command are
// reported as incomplete coverage. A training run runs under its route's
// environment as a proof: its checkpoint is staged in private invocation scratch and not kept.
// Its exact fresh gate/run handoff is checked after actual process completion
// and store refresh; a projection proof's producer runs under the environment it
// publishes by. An empty run set is the clean "nothing to re-acquire" result. A timed cell
// runs while no landing does and none starts, and the quality cells and the lanes, whose
// results are not times, run beside landings. A cell the plan leaves to the
// operator is named first with its reason, and is not run.
//
// A timed cell also reads the machine it runs on. One whose measurement saw
// other work has the serving attempts it wrote set aside, so the scorecard
// reads no time from them, and is measured once more after the other cells,
// when that work may have ended. A cell measured beside other work both times
// keeps the times the scorecard had for it. Every timed cell is measured again
// after the other cells, a pass at a time, until the run has taken as many
// attempts of it as its reading is the median of, and its cells hold as many of
// their own under the environment it ran in as judge them, which none does the
// first time its environment is measured (measureYoung).
func executeRun(ctx context.Context, output io.Writer, root, storeRoot string, store *overgodb.Store, plan Plan, scope runScope) error {
	measure := landing.Measuring
	if plan.HoldsCard != nil {
		measure = landing.MeasureOnCard
	}
	return executeMeasured(ctx, output, root, storeRoot, store, plan, scope, measure)
}

// timedMeasurement runs one timed cell and returns what it read of the machine,
// as landing.Measuring does.
type timedMeasurement func(ctx context.Context, output io.Writer, run func() error) (landing.Reading, error)

// executeMeasured is executeRun with the measurement its timed cells run under.
func executeMeasured(ctx context.Context, output io.Writer, root, storeRoot string, store *overgodb.Store, selected Plan, scope runScope, measure timedMeasurement) error {
	if scope == scopeLanes {
		return runLaneChecks(ctx, output, root, storeRoot, selected)
	}
	// The run builds each tool its cells start once (runToolsKey), into a folder of its own that goes as the run
	// returns, a run a signal ended among them (processcontrol.SignalContext ends its context).
	var tools gosource.Binaries
	defer func() {
		if err := tools.Remove(); err != nil {
			fmt.Fprintf(output, "validate -run: the run's tools are not removed: %v\n", err)
		}
	}()
	ctx = context.WithValue(ctx, runToolsKey{}, &tools)
	// The run's work ends as the run is stopped, once the moment it was stopped is kept, so every site tells a verdict
	// its work reached from one the stop caused (stoppable, SQA-801).
	ctx, release := stoppable(ctx)
	defer release()
	// The scratch beside the store is read from where the store is (dataroot.Roots.Scratch), so a run of the lanes
	// alone opens no store (SQA-824).
	if storeRoot != "" && (scope == scopeCycle || scope == scopeCells) {
		if err := cleanStaleScratch(dataroot.Roots{Store: storeRoot}.Scratch()); err != nil {
			return err
		}
	}
	for _, sel := range selected.OperatorOwned {
		fmt.Fprintf(output, "validate -run: %s %s is not run: %s\n", sel.Validation, displayName(sel.ModelValidation), sel.Reason)
	}
	cells, suites := selected.Run, selected.Suites
	if scope == scopeCells || scope == scopeCycle {
		noteChosen(ctx, output, selected)
	}
	// The run's credit is opened once, at its first ask: its preflight, its cells and its coverage read one.
	kept := sync.OnceValues(func() (*cellCredit, error) { return cycleCellCredit(ctx, root, storeRoot) })
	// The measurements the cells' reaches spared this run are counted on the reaches as it ends, in one writing of
	// their record (plan.RecordCellsSpared), against what their covered runs took (cellCredit.spent).
	var spared []plan.SparedCell
	defer func() {
		if len(spared) == 0 {
			return
		}
		trunk, err := processlock.RepositoryTrunkOf(ctx, root)
		if err == nil && trunk.Checkout() != "" {
			err = plan.RecordCellsSpared(trunk, spared)
		}
		if err != nil {
			fmt.Fprintf(output, "validate -run: what the cells' reaches spared is not counted: %v\n", err)
		}
	}()
	// A cycle's cells phase leaves unmeasured the cells only their reaches say no change moved: one measurement each.
	if scope == scopeCells && recordsOf(ctx).record != "" && len(selected.stood) > 0 {
		credit, err := kept()
		if err != nil {
			return err
		}
		for _, cell := range selected.stood {
			if left, counted, err := credit.spared(cell, false); err != nil {
				fmt.Fprintf(output, "validate -run: what the reach of %s %s spared is not counted: %v\n", displayName(cell), cell.Validation, err)
			} else if counted {
				spared = append(spared, left)
			}
		}
	}
	switch scope {
	case scopeBackground:
		cells, suites = selected.Background, nil
	case scopeCells:
		suites = nil
	case scopePreflight, scopeCycle:
		// A resumed phase and a scoped run check readiness for the same work. Credit for
		// the first measurement still leaves a timed cell due until its repeats suffice.
		due := cells
		if recordsOf(ctx).credit != "" {
			credit, err := kept()
			if err != nil {
				return err
			}
			attempts := sync.OnceValues(func() (func(artifact.ID, bool) scorecard.Own, error) {
				return scorecard.OwnAttempts(ctx, store)
			})
			due = slices.DeleteFunc(slices.Clone(cells), func(sel Selected) bool {
				passed, _, err := credit.standing(sel.ModelValidation)
				if err != nil || !passed {
					return false
				}
				if !readsServing(sel.Validation) {
					return true
				}
				if store == nil {
					return false
				}
				own, err := attempts()
				return err == nil && own(sel.Recipe, userSizeValidation(sel.Validation)).Judged
			})
			// The lanes below may write under a tree the cells are held by, read again as the cells are come to.
			credit.trees = nil
		}
		if scope == scopePreflight {
			fmt.Fprintf(output, "validate -run -preflight: %d of %d cells already measured under matching inputs\n", len(cells)-len(due), len(cells))
			return preflightCells(ctx, output, root, storeRoot, due, runCell)
		}
		if len(due) > 0 {
			if err := preflightCells(ctx, output, root, storeRoot, due, runCell); err != nil {
				fmt.Fprintln(output, err)
			}
		}
	}
	if len(cells)+len(suites) == 0 {
		fmt.Fprintf(output, "validate -run: nothing to re-acquire; %d operator-owned, %d registered-inactive\n",
			len(selected.OperatorOwned), len(selected.RegisteredInactive))
		if scope != scopeCells {
			return nil
		}
		// A cells phase that a cycle's reach gives no cell covers what it measures as one that measured them all does.
		credit, err := kept()
		if err != nil {
			return err
		}
		return keepCoverage(ctx, root, selected, credit)
	}
	var counts runCounts
	if len(suites) > 0 {
		if err := executeLanes(ctx, output, root, selected, counts.record); err != nil {
			return err
		}
	}
	record := counts.record
	acquiredOf := modelCells{}
	if len(counts.failed)+len(counts.inapplicable)+len(counts.incomplete) > 0 && len(cells) > 0 {
		fmt.Fprintln(output, "validate -run: a cycle lane did not finish cleanly, so no cell is measured")
		cells = nil
	}
	credit, err := kept()
	if err != nil {
		return err
	}
	if cells, err = failedFirst(cells, credit); err != nil {
		return err
	}
	// The cells' progress is recorded at each cell's start and end and each measuring again, and no cell measures once
	// the run returns, however it returns (SQA-776).
	if len(cells) > 0 {
		noteCells(ctx, output, func(progress *plan.CellProgress) { progress.Begin(len(cells)) })
		defer noteCells(ctx, output, (*plan.CellProgress).Finish)
	}
	// again holds the second measurement of each timed cell whose first was taken beside other work, and young each
	// timed cell measured, which the run measures again until it has taken enough attempts of it (measureYoung).
	var again []func()
	var young []youngCell
	// A baseline runs the recorded cells phase without -reached. It publishes no commands to select
	// against and resumes at the same build. Keep its measurements without running them again for
	// coverage or replacing the trunk's reaches. A scoped run keeps credit without a phase record.
	baseline := scope == scopeCells && recordsOf(ctx).record != "" && selected.commands == nil
	for index, sel := range cells {
		// A run stopped measures no cell more: the rest stay due, neither failed nor credited (SQA-801).
		if _, halted := interrupted(ctx); halted != nil {
			record(fmt.Sprintf("%d cell(s) not measured", len(cells)-index), halted)
			break
		}
		name, args, environment, err := cellCommand(sel.ModelValidation, storeRoot)
		if err != nil {
			counts.unbound = append(counts.unbound, fmt.Sprintf("%s %s: %v", displayName(sel.ModelValidation), sel.Validation, err))
			noteCells(ctx, output, func(progress *plan.CellProgress) { progress.End(true) })
			continue
		}
		// A covered run and an untimed cell share the machine before they take
		// the card. A child must not queue again behind an exclusive waiter.
		shared := stepEnvironment(selected, environment)
		capture := captureServing(output, root, storeRoot, name, args, shared)
		if timedValidation(sel.Validation) {
			environment = cellEnvironment(sel.Validation, environment)
		} else {
			environment = shared
		}
		var handoff []artifact.ID
		acquireCell := func() ([]artifact.ID, error) {
			// Each attempt notes what it reads of the data root's files, which the cell's ending is kept by.
			notes, ended, err := credit.reading()
			if err != nil {
				return nil, err
			}
			defer ended()
			environment := append(slices.Clone(environment), notes...)
			if sel.Validation == trainingProof {
				handoff, err = acquireTraining(ctx, output, root, store, sel.ModelValidation, name, args, environment...)
				return handoff, err
			}
			if readsServing(sel.Validation) {
				handoff, err = acquireServing(ctx, output, root, name, args, environment...)
				return handoff, err
			}
			if benchmark(sel.ModelValidation) {
				handoff, err = acquireEvaluation(ctx, output, root, name, args, environment...)
				return handoff, err
			}
			_, err = acquire(ctx, output, root, name, args, environment...)
			return nil, err
		}
		subject := fmt.Sprintf("%s %s", displayName(sel.ModelValidation), sel.Validation)
		measureTimed := func() (bool, error) { return measureCell(ctx, output, storeRoot, store, measure, acquireCell) }
		// A timed cell measured, or credited by a run of this cycle that measured it, is measured again until the run holds
		// enough attempts of it, unless it is a projection proof, which records no serving attempt for a cell of its own to
		// read.
		measured := func() {
			repeat := func() (bool, error) {
				contended, err := measureTimed()
				if err != nil || contended || credit.path == "" || sel.Withheld != "" {
					return contended, err
				}
				return false, credit.repeat(sel.ModelValidation, handoff)
			}
			if cell, again := acquiredOf.acquire(sel, subject, repeat); again {
				young = append(young, cell)
			}
		}
		passed, _, why, err := credit.judged(sel.ModelValidation)
		if err != nil {
			counts.failed = append(counts.failed, fmt.Sprintf("%s %s: the inputs its credit is kept by cannot be read: %v", displayName(sel.ModelValidation), sel.Validation, err))
			noteCells(ctx, output, func(progress *plan.CellProgress) { progress.End(true) })
			continue
		}
		if passed {
			fmt.Fprintf(output, "validate -run %d/%d: %s %s credited: %s, so it is not run again\n", index+1, len(cells), sel.Validation, displayName(sel.ModelValidation), why)
			counts.acquired++
			noteCells(ctx, output, func(progress *plan.CellProgress) { progress.End(false) })
			if stood, counted, err := credit.spared(sel.ModelValidation, true); err != nil {
				fmt.Fprintf(output, "validate -run: what its reach spared is not counted: %v\n", err)
			} else if counted {
				spared = append(spared, stood)
			}
			measured()
			continue
		}
		fmt.Fprintf(output, "validate -run %d/%d: %s %s (%s; %s)\n", index+1, len(cells), sel.Validation, displayName(sel.ModelValidation), sel.Reason, sel.Promotion)
		// A run that keeps credit says why none stands for the cell before the cell loads anything.
		if credit.path != "" {
			fmt.Fprintf(output, "validate -run: it is measured: %s\n", why)
		}
		if sel.Withheld != "" {
			fmt.Fprintf(output, "validate -run: its credit is withheld, so it is run whatever a run of it found before: %s\n", sel.Withheld)
		}
		started := time.Now()
		noteCells(ctx, output, func(progress *plan.CellProgress) { progress.Start(subject, started) })
		// A cell the run's stop ended stays due: it is not failed, credited or ended (judged, SQA-801).
		settle := func(err error) {
			err = judged(ctx, err)
			broke := record(subject, err)
			if unfinished(err) {
				return
			}
			// What a passed cell executed is read before its credit is kept, which names it (cellCode), where its credit is
			// kept at all, and the cell is the run's current one until its covered run ends: its progress had ended as its
			// measurement did, and loop -status said nothing measured while the card ran the covered run (SQA-793).
			if err == nil && credit.path != "" && !baseline && captured(sel.ModelValidation) {
				captureCell(ctx, output, root, credit, sel.ModelValidation, subject, args, time.Since(started), func(ctx context.Context, cover []string) error {
					return selected.untimedCell(ctx, subject+coveredRun, func() error { return capture(ctx, cover) })
				})
			}
			noteCells(ctx, output, func(progress *plan.CellProgress) { progress.End(broke) })
			if broke {
				noteFailedCell(ctx, output, sel.ModelValidation, subject, err)
			}
			if err != nil && !broke {
				return
			}
			if creditErr := credit.record(sel.ModelValidation, broke, handoff...); creditErr != nil {
				fmt.Fprintf(output, "validate -run: the cycle's credit for this cell was not kept: %v\n", creditErr)
			}
		}
		if !timedValidation(sel.Validation) {
			err := selected.untimedCell(ctx, subject, func() error {
				_, err := acquireCell()
				return err
			})
			settle(err)
			if err == nil {
				measured()
			}
			continue
		}
		contended, err := measureTimed()
		if !contended || err != nil {
			settle(err)
			if err == nil {
				measured()
			}
			continue
		}
		again = append(again, func() {
			fmt.Fprintf(output, "validate -run again: %s, measured beside other work the first time\n", subject)
			started = time.Now()
			noteCells(ctx, output, func(progress *plan.CellProgress) { progress.Start(subject, started) })
			contended, err := measureTimed()
			if contended && err == nil {
				fmt.Fprintf(output, "validate -run: %s was measured beside other work both times, and the scorecard keeps the times it had\n", subject)
				// No usable timing was taken: the cell earns no credit and counts toward no trained model's one
				// measurement, so a resumed cycle measures it again on a quiet machine (contended-credit, SQA-481).
				err = errMeasuredBesideWork
			}
			settle(err)
			if err == nil {
				measured()
			}
		})
	}
	for _, measureAgain := range again {
		if _, halted := interrupted(ctx); halted != nil {
			record("the cells measured beside other work, not measured again", halted)
			break
		}
		measureAgain()
	}
	if err := judged(ctx, measureYoung(ctx, output, store, young, record)); err != nil {
		record("the timed cells were not measured again", err)
	}
	if err := judged(ctx, markMeasured(ctx, storeRoot, measuredCells(cells, acquiredOf))); err != nil {
		record("a trained model's one measurement was not recorded", err)
	}
	if err := counts.verdict(output); err != nil {
		return err
	}
	// Publication covers a passing cells phase while its inputs hold (validate -check-cycle).
	if scope == scopeCells {
		if err := keepCoverage(ctx, root, selected, credit); err != nil {
			return fmt.Errorf("validate -run: re-acquired %d cell(s), and what they were measured under is not kept: %w", counts.acquired, err)
		}
	}
	fmt.Fprintf(output, "validate -run: re-acquired %d cell(s)\n", counts.acquired)
	return nil
}

// runCounts reports the outcome of a lane run or a measurement.
type runCounts struct {
	// besideWork are the timed cells measured beside other work both times, which keep the times the scorecard had and
	// earn no credit, so a resumed cycle measures them again (contended-credit, SQA-481).
	// unsized are the cells at the size a person asks for whose models state no size of their own: they measure
	// nothing and fail nothing (user-size-inapplicable); unserved are the cells under a protocol their model's output
	// cannot serve, as the evaluator refused it, which measure nothing and fail nothing either (ocr-domains).
	unbound, failed, inapplicable, incomplete, besideWork, unsized, unserved []string
	acquired                                                                 int
}

// record counts what became of a lane or cell and says whether it broke.
func (counts *runCounts) record(subject string, err error) (broke bool) {
	switch {
	case err == nil:
		counts.acquired++
	case unfinished(err):
		// A yielded lane, or one whose go test reported nothing, neither passed nor failed: each test it ran kept its
		// result, and the rest stay due, while the run itself is explicitly incomplete so no caller credits
		// unfinished work.
		counts.incomplete = append(counts.incomplete, fmt.Sprintf("%s: %v", subject, err))
	case errors.Is(err, testevidence.ErrInapplicable):
		counts.inapplicable = append(counts.inapplicable, fmt.Sprintf("%s: %v", subject, err))
	case errors.Is(err, errMeasuredBesideWork):
		counts.besideWork = append(counts.besideWork, subject)
	case errors.Is(err, errNoLargerRequest):
		counts.unsized = append(counts.unsized, fmt.Sprintf("%s: %v", subject, err))
	case errors.Is(err, errProtocolCannotServe):
		counts.unserved = append(counts.unserved, fmt.Sprintf("%s: %v", subject, err))
	default:
		counts.failed = append(counts.failed, fmt.Sprintf("%s: %v", subject, err))
		return true
	}
	return false
}

// verdict reports every failed or unfinished part of the run.
func (counts *runCounts) verdict(output io.Writer) error {
	var problems []string
	if len(counts.failed) > 0 {
		problems = append(problems, fmt.Sprintf("%d failed:\n  %s", len(counts.failed), strings.Join(counts.failed, "\n  ")))
	}
	if len(counts.inapplicable) > 0 {
		problems = append(problems, fmt.Sprintf("%d acquired nothing, their required tests %s:\n  %s",
			len(counts.inapplicable), testevidence.ErrInapplicable, strings.Join(counts.inapplicable, "\n  ")))
	}
	if len(counts.unbound) > 0 {
		problems = append(problems, fmt.Sprintf("%d have no bound command yet:\n  %s", len(counts.unbound), strings.Join(counts.unbound, "\n  ")))
	}
	if len(counts.besideWork) > 0 {
		reason := fmt.Sprintf("%d %s:\n  %s", len(counts.besideWork), errMeasuredBesideWork, strings.Join(counts.besideWork, "\n  "))
		// Discarded timings leave work due. A genuine failure alongside them
		// still needs a fix before the next cycle.
		if len(problems) == 0 {
			return fmt.Errorf("validate -run: %w: %s", processcontrol.ErrIncompleteRun, reason)
		}
		problems = append(problems, reason)
	}
	if len(counts.unsized) > 0 {
		fmt.Fprintf(output, "validate -run: %d cell(s) at the size a person asks for measured nothing, their models stating no size of their own:\n  %s\n", len(counts.unsized), strings.Join(counts.unsized, "\n  "))
	}
	if len(counts.unserved) > 0 {
		fmt.Fprintf(output, "validate -run: %d cell(s) measured nothing under a protocol their models' output cannot serve, as the evaluator refused it:\n  %s\n", len(counts.unserved), strings.Join(counts.unserved, "\n  "))
	}
	if len(problems) > 0 {
		return fmt.Errorf("validate -run: re-acquired %d cell(s); %s", counts.acquired, strings.Join(problems, "; "))
	}
	if len(counts.incomplete) > 0 {
		return fmt.Errorf("validate -run: %w: %d lane(s) did not finish:\n  %s", processcontrol.ErrIncompleteRun, len(counts.incomplete), strings.Join(counts.incomplete, "\n  "))
	}
	return nil
}

// runLaneChecks runs the lane-only command without opening or crediting model cells.
func runLaneChecks(ctx context.Context, output io.Writer, root, storeRoot string, selected Plan) error {
	ctx, release := stoppable(ctx)
	defer release()
	if storeRoot != "" {
		if err := cleanStaleScratch(dataroot.Roots{Store: storeRoot}.Scratch()); err != nil {
			return err
		}
	}
	if len(selected.Suites) == 0 {
		fmt.Fprintf(output, "validate -run: nothing to re-acquire; %d operator-owned, %d registered-inactive\n", len(selected.OperatorOwned), len(selected.RegisteredInactive))
		return nil
	}
	var counts runCounts
	if err := executeLanes(ctx, output, root, selected, counts.record); err != nil {
		return err
	}
	if err := counts.verdict(output); err != nil {
		return err
	}
	fmt.Fprintf(output, "validate -run: re-acquired %d cell(s)\n", counts.acquired)
	return nil
}

// executeLanes runs the same suites for a standalone sweep and the lanes phase of a cycle.
func executeLanes(ctx context.Context, output io.Writer, root string, selected Plan, record func(string, error) bool) error {
	suites := selected.Suites
	// Each commit due is read once, and asked of before planning and before each test and turn (dueReach).
	reach := selected.due
	if reach == nil {
		reach = newDueReach(ctx, root, false)
	}
	if err := selected.beforePlanning(reach); err != nil {
		return err
	}
	// The module's imports are read once a run, so a package that imports an edited one runs near it (SQA-716); a module
	// that cannot be listed orders by edits alone, and says so.
	retest := selected.Standing != nil
	// A yielding re-test checks direct edits and short tests first. Leave importers
	// in age order so a recurring dependency edit cannot monopolize a lane (SQA-808).
	// A pinned re-test advances the oldest debt within the lane as well as across lanes.
	oldestFirst := retest && (reach.pinned != nil || selected.Yields == nil)
	var imports map[string][]string
	if !retest && len(suites) > 0 {
		var importsErr error
		imports, importsErr = moduleImports(ctx, root)
		if importsErr != nil {
			fmt.Fprintf(output, "validate -run: the lanes order by edited packages alone: %v\n", importsErr)
		}
	}
	// Each lane's due steps are read before the lanes are ordered, so the lanes run as the one order takes them up, the
	// lane whose owed tests have waited longest for a verdict first (orderLanesWaitedLongestFirst, plan.CompareWaited).
	lanes := make([]dueLane, len(suites))
	for index, suite := range suites {
		if err := selected.beforePlanning(reach); err != nil {
			return err
		}
		var standing func(pkg, test string) landing.Standing
		if selected.Standing != nil {
			standing = func(pkg, test string) landing.Standing { return selected.Standing(suite.Name, pkg, test) }
		}
		lanes[index].suite = suite
		lanes[index].steps, lanes[index].left, lanes[index].failing = testSteps(root, suite, standing)
	}
	if err := selected.beforePlanning(reach); err != nil {
		return err
	}
	// A long lane needs the plan it computed, but can release the entire reach snapshot now.
	selected.Standing = nil
	lanes, err := orderKept(lanes, selected.LanesKept, orderLanesWaitedLongestFirst)
	if err != nil {
		return err
	}
	// All standing failures are already known. Judge the first before
	// taking any machine or card turn, even for an earlier lane.
	if at := slices.IndexFunc(lanes, func(lane dueLane) bool { return len(lane.failing) > 0 }); at > 0 {
		lanes[0], lanes[at] = lanes[at], lanes[0]
	}
	var running []string
	for _, suite := range suites {
		running = append(running, suite.Name)
	}
	var progress laneProgress
	keep, flushResults, err := resultKeeper(ctx, output, root, selected.LanesKept, running, &progress)
	if err != nil {
		return err
	}
	// Only a re-test reads standing. Publish all lanes once, then update the active one with its results.
	var owedBefore map[string]plan.TestResult
	if retest {
		owedBefore = progress.before
		progress.owed = map[string]plan.LaneOwed{}
		for _, lane := range lanes {
			progress.owed[lane.suite.Name] = lane.owes(owedBefore, lane.steps, nil, nil)
		}
		flushResults()
	}
	progress.before = nil
	reaches, err := reachKeeper(ctx, output, root, selected.LanesKept, len(suites) > 0)
	reach.keep(reaches.known)
	// flush writes what the run's tests kept so far, results and reaches, each record once, as a package, a lane or the
	// run ends; records writes them between a package's tests too, as their walls outgrow the writing (recordCadence).
	records := &recordCadence{write: func() { flushResults(); reaches.flush() }}
	flush := records.flush
	defer flush()
	if err != nil {
		return err
	}
	// The run's lane tests keep their test binaries, some hundreds of MB each, and coverage in a scratch of the run's
	// own, which goes with it (landing.LaneTest's Scratch), and which no sweep of the gate's folder empties while it
	// stands (landing.HoldOwnTemp).
	temp, err := landing.HoldOwnTemp()
	if err != nil {
		return err
	}
	defer func() { _ = temp.Release() }()
	laneScratch, err := os.MkdirTemp(temp.Dir(), "overgo-validate-lanes-")
	if err != nil {
		return err
	}
	defer func() {
		if err := os.RemoveAll(laneScratch); err != nil {
			fmt.Fprintf(output, "validate -run: the lane tests' scratch %s is not removed: %v\n", laneScratch, err)
		}
	}()
	// What each lane test says is kept whole in the checkout that keeps the lanes' results, as loop -run-tests keeps
	// its tests' (landing.TestOutputs), and a run that did not pass is kept apart from the test's next.
	var outputs *landing.TestOutputs
	if selected.LanesKept.Checkout() != "" {
		if outputs, err = landing.KeepTestOutputs(selected.LanesKept); err != nil {
			return err
		}
		defer func() {
			if err := outputs.Close(root, selected.LanesKept.Checkout()); err != nil {
				fmt.Fprintf(output, "validate -run: the lane tests' output is not all kept: %v\n", err)
			}
		}()
	}
	// yielded is the newer commit due the run yielded to before a test or its turn (Plan.Yields,
	// lanes-first/yield): no step after runs, and a lane after runs none.
	// failedFast names the first failing test that ended the lanes phase (SQA-618).
	var yielded, failedFast string
	machine := sync.OnceValue(plan.MachineIdentity)
	for _, lane := range lanes {
		suite := lane.suite
		// A lane after the run's stop does not run and stays due, its tests' results and reaches as they were (SQA-801).
		if _, halted := interrupted(ctx); halted != nil {
			fmt.Fprintf(output, "validate -run: cycle lane %s does not run: %v\n", suite.Name, halted)
			record("cycle lane "+suite.Name, halted)
			continue
		}
		if yielded != "" {
			fmt.Fprintf(output, "validate -run: cycle lane %s does not run: the run yielded to %.12s\n", suite.Name, yielded)
			continue
		}
		if failedFast != "" {
			fmt.Fprintf(output, "validate -run: cycle lane %s does not run: stopped at first failing test %s\n", suite.Name, failedFast)
			continue
		}
		fmt.Fprintf(output, "validate -run cycle lane %s\n", suite.Name)
		// A lane runs one test at a time (testSteps, runSteps), and on the card in the card's turn for each, given up
		// between its tests: a commit waited 81 min for a package that held the card (lanes-yield). A landing's tests wait
		// on none of its steps: they run in no turn of the machine (no-test-turn, SQA-732). The lane is judged by its
		// packages, each once over its steps (laneVerdict).
		left, failing := lane.left, lane.failing
		steps, orderErr := orderKept(lane.steps, selected.LanesKept, func(steps []laneStep, results map[string]plan.TestResult) []laneStep {
			return orderStepsNearestFirst(root, imports, steps, results, oldestFirst)
		})
		if orderErr != nil {
			return orderErr
		}
		total := 0
		for _, count := range left {
			total += count
		}
		if total > 0 {
			fmt.Fprintf(output, "validate -run: cycle lane %s leaves out %d tests whose passes nothing changed since reaches\n", suite.Name, total)
		}
		for index := range suite.Packages {
			if tests := failing[index]; len(tests) != 0 {
				failedFast = cmp.Or(failedFast, tests[0])
				fmt.Fprintf(output, "validate -run: cycle lane %s does not run %s: %v\n", suite.Name, strings.Join(tests, ", "), errStandingFailure)
			}
		}
		// A test its package reach owes, as what its last run executed cannot judge it, says why, so the re-test's cost of
		// the fallback is read from its log (selection-cleanup).
		for _, step := range steps {
			if step.fallback != "" {
				fmt.Fprintln(output, landing.OwedByPackageReach(suite.Name, testKey(step.path, step.test), step.fallback))
			}
			if step.unlisted != nil {
				fmt.Fprintf(output, "validate -run: cycle lane %s runs %s whole, its tests unlisted: %v\n", suite.Name, step.path, step.unlisted)
			}
		}
		runs, verdicts := make([]func() error, len(steps)), make([]error, len(steps))
		// stop ends the lane's steps at from, each from there on taking why as its verdict: a step the run will not
		// reach is judged by why it is not reached, so none keeps errNotRun, which laneVerdict counts as broken. Every
		// branch that ends the steps ends them here; the fail-fast one had left the rest errNotRun, and the cuda lane at
		// a03e880db3a7 joined 294 "did not run" lines to its one failure, which evicted it from the re-test's record
		// (SQA-747).
		stop := func(from int, why error) error {
			for rest := from; rest < len(steps); rest++ {
				verdicts[rest] = why
			}
			return errNoMoreSteps
		}
		environment := stepEnvironment(selected, suite.Environment)
		ranStep := false
		// stopped is why the run stops before step, its test or its turn: its stop, or a newer commit due that reaches the
		// test or whose changes cannot be read (dueReach.yieldsBefore); a commit due that reaches none of it is said once,
		// and the run runs on (SQA-824).
		stopped := func(step *laneStep) error {
			if _, halted := interrupted(ctx); halted != nil {
				return halted
			}
			if yielded == "" {
				due, err := selected.newerDue()
				if err != nil {
					return err
				}
				if due != "" {
					yields, why := reach.yieldsBefore(due, suite.Name, step)
					switch {
					case yields:
						yielded = due
						fmt.Fprintf(output, "validate -run: cycle lane %s yields to %.12s, a newer commit due: %s\n", suite.Name, due, why)
					case reach.runsOn(due):
						if reach.pinned != nil {
							fmt.Fprintf(output, "validate -run: %.12s leaves the runner unchanged, continuing the pinned sweep\n", due)
						} else {
							fmt.Fprintf(output, "validate -run: %.12s is due and reaches none of the tests asked of it, so the run keeps on at its own commit\n", due)
						}
					}
				}
			}
			if yielded != "" {
				return fmt.Errorf("%w %.12s", errYielded, yielded)
			}
			return nil
		}
		// As in a landing, take the machine before the card. If a newer commit is due, bypass the
		// remaining waits and let the step record the stop without running its test (SQA-805).
		purpose := "the cycle lane " + suite.Name
		usesCard := func(step laneStep) bool {
			if !landing.OnCard(suite.Environment) || selected.HoldsCard == nil {
				return false
			}
			// Only a re-test has a previous result here. Keep the CUDA test environment:
			// an unexpected context still queues in driver.ContextCreate. A mixed
			// speech package held a share for 388 seconds of CPU training.
			last := stepResult(step, owedBefore)
			return last.Lane != suite.Name || step.fallback != "" ||
				!landing.RanOnHost(reaches.known[testKey(step.path, step.test)], last, machine())
		}
		// longest is the longest test on the lane's record. A waiter for the card waits out the running test as it is, so a
		// turn that goes on no longer than this one test lasts keeps none waiting longer than it already could.
		longest := time.Duration(0)
		for _, result := range owedBefore {
			if result.Lane == suite.Name {
				longest = max(longest, result.Wall)
			}
		}
		// next is the step the lane comes to; ahead runs it and moves past it where it did not end the lane.
		next := 0
		ahead := func() error {
			err := runs[next]()
			if err == nil {
				next++
			}
			return err
		}
		// turn runs the next step, on the card in the card's turn, and in the same turn the steps after it that use the
		// card, as long as the turn may go on (shareCardTurn). It had been given up after each test, so beside a batch
		// that takes it for minutes at a time every test waited out an item: 25 tests in 5 h 25 min on 2026-12-19, and
		// 5968 min of waiting to 390 of work over the re-test's log (SQA-935).
		turn := func() error {
			if !usesCard(steps[next]) || stopped(&steps[next]) != nil {
				return ahead()
			}
			request := processcontrol.TurnRequest{Purpose: purpose, Output: os.Stderr, BeforeQueue: func() error { return stopped(&steps[next]) }}
			err := selected.HoldsCard(request, func(more func(longest time.Duration) bool) error {
				for {
					if err := ahead(); err != nil || next == len(steps) || !usesCard(steps[next]) || !more(longest) {
						return err
					}
				}
			})
			if errors.Is(err, errYielded) || errors.Is(err, errInterrupted) {
				// Admission stopped before taking the turn. Let the step record the remaining verdicts.
				return ahead()
			}
			return err
		}
		// answered are the steps whose test's outcome the run kept: a pass or a declared inapplicability pays what the
		// lane owes for it, and a failure stands in its place.
		answered := make([]bool, len(steps))
		if retest {
			progress.active = func() {
				progress.owed[suite.Name] = lane.owes(owedBefore, steps, answered, verdicts)
			}
		}
		for index, step := range steps {
			verdicts[index] = errNotRun(step)
			runs[index] = func() error {
				if why := stopped(&step); why != nil {
					return stop(index, why)
				}
				ranStep = true
				// A step runs as the gate's lane tests run (landing.RunLaneTest), a step of one test covered where its
				// result is kept, so what it executed is kept beside it (retries-keep-passes). A step runs to its end
				// though another process waits for the card's turn, which passes to it between steps (HoldsCard): a test
				// stopped for a waiter was thrown away and run again from its start, four GPU judge tests on 2026-12-06,
				// so a handoff costs the waiter the running test's end and repeats nothing (long-runs-resume-by-case).
				options, ended := watchedRun(ctx, output, outputs)
				tested, err := landing.RunLaneTest(ctx, landing.LaneTest{Root: root, Module: reaches.module, Scratch: laneScratch, Lane: suite, Package: step.path,
					Test: step.test, Environment: testEnvironment(environment), Spawns: plan.StillSpawns(root, step.path, reaches.known[testKey(step.path, step.test)]), Reads: true, Options: options,
					Outputs: outputs})
				report := tested.Report
				// A step the run's stop ended is unfinished, whatever go test said after the stop (judged, SQA-801): the
				// stop's SIGTERM at 11:48:32 on 2026-12-12 had kept TestUMT5EncodesOnTheCardAsTheHostDoes and the models
				// lane failed at d32c1f5f6 with a reach naming the machine alone, and turned the trunk red.
				err = judged(ctx, err)
				halted := unfinished(err)
				if err != nil && !errors.Is(err, testevidence.ErrInapplicable) {
					ended(report, err)
				}
				verdicts[index] = err
				if err != nil && !halted && len(report.Executions) == 0 && len(report.TestCosts()) == 0 {
					fmt.Fprintf(output, "validate -run: cycle lane %s stops: go test reported nothing, so no test is failed for it: %v\n", suite.Name, err)
					return stop(index, fmt.Errorf("%w: %w", errNoEvents, err))
				}
				// Each test is kept as it ends: what go test reported of it, and a step's own test that failed with no
				// report of its own, as a process its tree's bound ends writes none (lanes-record). Of a step the stop
				// ended, only what ended by its own verdict before the stop is kept, a failure among it (failedBefore);
				// its own test unreported stays due, its earlier result and reach as they were.
				passed, broke, inapplicable := plan.ReportResults(report)
				switch {
				case halted:
					broke = failedBefore(ctx, output, report, broke)
				case step.test != "" && err != nil && !errors.Is(err, testevidence.ErrInapplicable):
					broke = append(broke, testKey(step.path, step.test))
				}
				// The step's one test answered where a result of its own is kept, as its package names it.
				answered[index] = !halted || step.test != "" && slices.ContainsFunc(slices.Concat(passed, broke, inapplicable), func(key string) bool {
					return strings.HasSuffix(key, " "+step.test)
				})
				wall := stepWall(report, step)
				if tested.ReadsErr != nil {
					fmt.Fprintf(output, "validate -run: what %s read of the data is not kept, so its pass is held by the whole data root: %v\n", step.test, tested.ReadsErr)
				}
				keep(plan.TestResult{Lane: suite.Name, Wall: wall, Reads: tested.Reads}, passed...)
				keep(plan.TestResult{Lane: suite.Name, Failed: true, Wall: wall, Reads: tested.Reads}, broke...)
				keep(plan.TestResult{Lane: suite.Name, Inapplicable: true, Wall: wall, Reads: tested.Reads}, inapplicable...)
				// What the step's test executed is kept beside the result just kept, a failure's and an inapplicability's as
				// a pass's, so the trunk is red only while nothing it executed changed (landing.FailingTests), and a skip
				// reruns only when its guard, its test, its machine or what it read changed (landing.LaneTestRun, SQA-817).
				// A step go test reported nothing of returned above with no result, and keeps no reach either: its profile
				// is empty, which had read as a test that executed nothing (SQA-678).
				if step.test != "" && answered[index] {
					reaches.keep(step.path, step.test, tested)
				}
				if halted {
					flush()
					fmt.Fprintf(output, "validate -run: cycle lane %s stops unfinished at %s: %v\n", suite.Name, cmp.Or(step.test, step.path), err)
					return stop(index, err)
				}
				// A package's results and reaches are written as it ends, each record once: they had been rewritten whole
				// after each test, 11.4 MB a test, 26.6% of the cuda lane's time at 1168e7186 (SQA-711). Between its tests
				// they are written once the test wall kept since outgrows the writing (recordCadence, SQA-748).
				if index == len(steps)-1 || steps[index+1].pkg != step.pkg {
					flush()
				} else {
					records.ran(wall)
				}
				if err != nil && !errors.Is(err, testevidence.ErrInapplicable) {
					failedFast = step.test
					if failedFast == "" {
						if len(broke) > 0 {
							failedFast = broke[0]
						} else {
							failedFast = suite.Name
						}
					}
					if after := len(steps) - index - 1; after > 0 {
						fmt.Fprintf(output, "validate -run: cycle lane %s stops at its first failing test %s; %d of its tests after it do not run\n", suite.Name, failedFast, after)
					}
					return stop(index+1, fmt.Errorf("%w %s", errStoppedAfterFailure, failedFast))
				}
				failedFast = ""
				return nil
			}
		}
		// The machine's turn is taken for each turn's first step, so it is asked of that step.
		outer := func(work func() error) error {
			if selected.SharesMachine == nil || stopped(&steps[next]) != nil {
				return work()
			}
			return selected.SharesMachine(purpose, work)
		}
		// A turn of the card or the quiet machine that the run's stop ended is unfinished, as a step it ended is.
		var runErr error
		if failedFast != "" {
			stop(0, fmt.Errorf("%w %s", errStoppedAfterFailure, failedFast))
		} else {
			// A turn that moved past no step, as where the turn itself could not be taken, leaves that step not run.
			from := -1
			runErr = runSteps(outer, func() bool {
				if next == from {
					next++
				}
				from = next
				return next < len(steps)
			}, turn)
		}
		err := judged(ctx, runErr)
		// A failure to take a turn stands with the packages' failures, never beside an inapplicable verdict that would hide it.
		verdict := laneVerdict(steps, verdicts, left, failing)
		switch {
		case err == nil:
			err = verdict
		case !errors.Is(verdict, testevidence.ErrInapplicable):
			err = errors.Join(err, verdict)
		}
		if errors.Is(err, testevidence.ErrInapplicable) {
			// A lane none of whose tests applies here, as where the card they need is absent, measured nothing and failed
			// nothing: it is said, and neither fails the run, which had written a red verdict naming no failed test, nor
			// withholds the cells, which need what they need themselves (SQA-673).
			fmt.Fprintf(output, "validate -run: cycle lane %s declared inapplicable here: %v\n", suite.Name, err)
		} else {
			record("cycle lane "+suite.Name, err)
		}
		// Every lane that finished or ran a step before yielding keeps its own
		// lane result (plan.LaneTest): a yielded lane writes Yielded: true (not
		// Failed) so oldest-finished-first rotates it behind never-run lanes
		// while status and -next distinguish a yield from a failure (SQA-608, SQA-618).
		laneIncomplete := yielded != "" || unfinished(err) || slices.ContainsFunc(verdicts, unfinished)
		// The lane's record is held to the data as its tests' are: a lane whose tests cannot read it reads none
		// (plan.BarredFromData, SQA-744).
		var laneReads map[string]string
		if plan.BarredFromData(suite.Tags) {
			laneReads = map[string]string{}
		}
		switch {
		case !laneIncomplete && !errors.Is(err, testevidence.ErrInapplicable):
			keep(plan.TestResult{Failed: err != nil, Reads: laneReads}, testKey("", suite.Name))
		case laneIncomplete && ranStep:
			keep(plan.TestResult{Yielded: true, Reads: laneReads}, testKey("", suite.Name))
		}
		// The lane's results are written as it ends, its own verdict with them: written before it, the verdict of the
		// model-journey lane, which passed at 08:59, waited in memory until the next lane's first package ended at
		// 10:20, unseen by status and lost to a kill (SQA-748).
		flush()
		progress.active = nil
	}
	return nil
}

// cellCommand is the command that acquires one cell into store, and the
// environment it runs under beyond this process's own.
func cellCommand(cell ModelValidation, store string) (name string, args, environment []string, err error) {
	switch cell.Validation {
	case trainingProof:
		args, err = trainingRun(cell)
		name = "go"
	case projectionProof:
		args, err = projectionRun(cell)
		name = "go"
	default:
		name, args, err = reacquireCommand(cell, store)
	}
	if err == nil && store != "" {
		environment = append(slices.Clone(environment), dataroot.Env+"="+filepath.Dir(store))
	}
	return name, args, environment, err
}

// cellRunner runs one command as runCell does.
type cellRunner func(ctx context.Context, output io.Writer, root, name string, args []string, environment ...string) error

// preflightCells runs each cell's command as its measurement would, under
// clioptions.PreflightEnvironment, so each producer resolves what its
// measurement needs by its own code and stops where the measurement begins:
// a cell that would be refused is named before any cell is measured. A
// training proof's checkpoint output goes to scratch the preflight removes. A
// cell with no bound command is a refusal, as it is to the run. A cell whose
// producer is a go test has no point before its measurement and is named as
// checked only when measured.
func preflightCells(ctx context.Context, output io.Writer, root, storeRoot string, cells []Selected, run cellRunner) (err error) {
	scratch, err := os.MkdirTemp("", "overgo-validate-preflight-")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(scratch)) }()
	var refused, unchecked []string
	for index, sel := range cells {
		subject := fmt.Sprintf("%s %s", displayName(sel.ModelValidation), sel.Validation)
		name, args, environment, err := cellCommand(sel.ModelValidation, storeRoot)
		switch {
		case err != nil:
			refused = append(refused, fmt.Sprintf("%s: %v", subject, err))
			continue
		case len(args) > 0 && args[0] == "test":
			unchecked = append(unchecked, subject)
			continue
		}
		if at := slices.Index(args, "-out"); at >= 0 && at+1 < len(args) {
			args = slices.Clone(args)
			args[at+1] = filepath.Join(scratch, fmt.Sprint(index), "checkpoint")
		}
		fmt.Fprintf(output, "validate -run -preflight %d/%d: %s\n", index+1, len(cells), subject)
		if err := run(ctx, output, root, name, args, append(slices.Clone(environment), clioptions.PreflightEnvironment+"=1")...); err != nil {
			refused = append(refused, fmt.Sprintf("%s: %v", subject, err))
		}
	}
	if len(unchecked) > 0 {
		fmt.Fprintf(output, "validate -run -preflight: %d cell(s) measured by a go test are checked only when measured: %s\n", len(unchecked), strings.Join(unchecked, ", "))
	}
	if len(refused) > 0 {
		return fmt.Errorf("validate -run -preflight: %d of %d cell(s) would be refused:\n  %s", len(refused), len(cells), strings.Join(refused, "\n  "))
	}
	fmt.Fprintf(output, "validate -run -preflight: %d cell(s) ready, none measured\n", len(cells)-len(unchecked))
	return nil
}

// measureCell excludes only the successful observations the admitted command
// returns, every one it handed off: an inference measurement's longer prompts
// and warm request beside its first (SQA-739), and a training proof's session
// (acquireTraining). Failed attempts stay counted, including when cancellation
// follows publication. A projection proof hands off none: it publishes no
// serving observation a cell reads.
func measureCell(ctx context.Context, output io.Writer, storeRoot string, store *overgodb.Store, measure timedMeasurement, acquireCell func() ([]artifact.ID, error)) (contended bool, err error) {
	var attempts []artifact.ID
	reading, err := measure(ctx, output, func() error {
		var cause error
		attempts, cause = acquireCell()
		return cause
	})
	if len(reading.Competing) == 0 || store == nil || len(attempts) == 0 {
		return len(reading.Competing) != 0, err
	}
	writable, openErr := overgodb.Open(storeRoot)
	if openErr != nil {
		return true, errors.Join(err, openErr)
	}
	recorded, asideErr := scorecard.SetAsideContended(context.WithoutCancel(ctx), writable, attempts, reading.Competing)
	fmt.Fprintf(output, "validate -run: set aside %d serving attempt(s) measured beside %s\n", recorded, strings.Join(reading.Competing, ", "))
	return true, errors.Join(err, asideErr, writable.Close())
}

// untimedCell holds the machine shared around one active cell of the cycle or its fill.
func (plan Plan) untimedCell(ctx context.Context, purpose string, work func() error) error {
	if plan.SharesMachine == nil {
		return work()
	}
	return plan.SharesMachine(purpose, func() error {
		if plan.HoldsCard == nil {
			return work()
		}
		return landing.HoldLaneTurn(ctx, purpose, work)
	})
}

// shareCardTurn runs a lane's work of the run under ctx in the card's turn for purpose (landing.ShareLaneTurn): a cycle
// lane on the card (Plan.HoldsCard).
func shareCardTurn(ctx context.Context) func(processcontrol.TurnRequest, func(more func(longest time.Duration) bool) error) error {
	return func(request processcontrol.TurnRequest, work func(more func(longest time.Duration) bool) error) error {
		asked, again := time.Now(), false
		return landing.ShareLaneTurn(ctx, request, func() error {
			taken, refused := time.Now(), again
			again = true
			return work(func(longest time.Duration) bool {
				// A step run again with the whole card, its share refused memory, holds the whole for itself alone. A commit
				// attempt is let through after the running test, as before a turn is taken (processcontrol.BackgroundEnvironment).
				if refused || !goesOn(taken.Sub(asked), time.Since(taken), longest) {
					return false
				}
				attempts, err := processcontrol.TurnsHeld(processcontrol.AttemptTurnPrefix)
				return err == nil && len(attempts) == 0
			})
		})
	}
}

// goesOn says a lane's turn of the card, held so long after so long a wait, goes on to its next test: until it has held
// the card as long as it waited for it, so beside a batch that always wants it the lane has the card about half the
// time, and with no one waiting it gives the card up between tests as it always did; and never longer than the lane's
// longest test, whose record is empty on a first run.
func goesOn(waited, held, longest time.Duration) bool {
	return held < min(waited, longest)
}

// shareQuietMachine runs a lane's work of the run under ctx on the quiet machine's shared side for purpose, as overgo's
// workloads run (quietmachine.Run): a cycle lane's step (Plan.SharesMachine). The run's stop ends a wait behind a
// timed measurement at once, the work never started (SQA-832), as it ends a wait for the card's turn (shareCardTurn).
func shareQuietMachine(ctx context.Context) func(string, func() error) error {
	return func(purpose string, work func() error) error {
		return quietmachine.Run(ctx, purpose, os.Stderr, work)
	}
}

// stepEnvironment is the environment a lane's step runs its command under beyond this process's own: the lane's, and,
// where the plan's steps share the quiet machine (Plan.SharesMachine), the mark that their holder has it for them, so a
// workload can share its parent's hold. A timed command must obtain exclusive access separately.
func stepEnvironment(plan Plan, environment []string) []string {
	if plan.SharesMachine == nil {
		return environment
	}
	return append(slices.Clone(environment), quietmachine.HeldEnvironment+"="+quietmachine.HeldShared)
}

// cellEnvironment is the environment a cell's command runs under beyond this
// process's own. A timed cell's says that a holder has the quiet machine for
// it. The command is one of overgo's workloads, which wait for a timed
// measurement, and this one is the measurement's own.
func cellEnvironment(validation string, environment []string) []string {
	if !timedValidation(validation) {
		return environment
	}
	return append(slices.Clone(environment), quietmachine.HeldEnvironment+"="+quietmachine.HeldExclusive)
}

// timedValidation says whether a cell's result is a time the scorecard compares: the
// serving and capability measurements read first output, throughput and load, and the
// proofs that train read load, so a build or a test beside one slows what it reads. The
// benchmarks, the guards and the lanes read answers and memory, which a busy machine does not change.
func timedValidation(validation string) bool {
	switch validation {
	case trainingProof, projectionProof, servingValidation, "image-proof", "video-proof", videoUserSize, imageUserSize, "speech-proof", "vqa-proof", "specialized-proof":
		return true
	}
	return false
}

// readsServing says the validation publishes a serving attempt, including a timed training session.
func readsServing(validation string) bool {
	return timedValidation(validation) && validation != projectionProof
}

func userSizeValidation(validation string) bool {
	return validation == videoUserSize || validation == imageUserSize
}

// errNoLargerRequest marks a cell at the size a person asks for whose producer said the model states no size of its
// own, so there is no larger request than its verified one to measure (servingattempt.NoLargerRequest,
// user-size-inapplicable): the cell measures nothing and fails nothing, and the scorecard keeps no time at that size.
var errNoLargerRequest = errors.New("no larger request to measure")

// errProtocolCannotServe marks a benchmark cell whose evaluator refused its protocol, the model's generated answers
// naming no candidate (evaluation.ErrProtocolRefused): the cell measures nothing and fails nothing, and the model's
// cell under its other protocol is measured. Unlimited-OCR's chat-template mmlu-pro had failed every fill at 3a7b3877d,
// the OCR decoder answering " 1. The answer to the question" (ocr-domains).
var errProtocolCannotServe = errors.New("a protocol the model's output cannot serve")

// acquireEvaluation runs a benchmark cell's evaluator, naming it a file for a protocol's refusal
// (evaluation.RefusalEnvironment), and is errProtocolCannotServe with the refusal's words where the evaluator wrote one.
func acquireEvaluation(ctx context.Context, output io.Writer, root, name string, args []string, environment ...string) (records []artifact.ID, err error) {
	scratch, err := os.MkdirTemp("", "overgo-validate-evaluation-")
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(scratch)) }()
	path := filepath.Join(scratch, "refusal.txt")
	result := filepath.Join(scratch, "records.json")
	err = runCell(ctx, output, root, name, args, append(slices.Clone(environment), evaluation.RefusalEnvironment+"="+path, evaluation.RecordsEnvironment+"="+result)...)
	if refusal, read := os.ReadFile(path); read == nil {
		return nil, fmt.Errorf("%w: %s", errProtocolCannotServe, refusal)
	} else if !errors.Is(read, fs.ErrNotExist) {
		return nil, errors.Join(err, fmt.Errorf("the cell's refusal cannot be read: %w", read))
	}
	if err != nil {
		return nil, err
	}
	// A historical baseline worker hands off nothing. Its reads cannot
	// be attributed to any one evaluation in the store.
	if _, err = jsonfile.DecodeKept(result, &records); err != nil {
		return nil, err
	}
	for _, id := range records {
		if id.Kind() != artifact.KindEvaluation {
			return nil, fmt.Errorf("benchmark handed off %s instead of an evaluation", id)
		}
	}
	return records, nil
}

// youngCell is a timed cell a run measured, young in the run until the run has taken enough attempts of it: the recipe
// its attempts are recorded under, whether they are at the size a person asks for, and how it is measured again
// (measureYoung), with what its cells held when it last was (scorecard.OwnAttempts) and whether that measuring was
// taken beside other work. acquired counts it among its model's cells once it owes no attempt more, which a trained
// model's one measurement waits for (measuredCells).
type youngCell struct {
	subject   string
	recipe    artifact.ID
	userSize  bool
	measure   func() (contended bool, err error)
	acquired  func()
	last      map[runrecord.LoadStart]scorecard.Own
	contended bool
}

// modelCells counts each model's acquired cells, which say when a trained model has had its one measurement
// (measuredCells).
type modelCells map[artifact.ID]int

// acquire counts a cell a run acquired, or one a run of its cycle credits, among its model's: at once, or, for a timed
// cell the run measures again (measureYoung), once it owes no attempt more, as the young cell it returns does when again
// says so. A projection proof records no serving attempt for a cell of its own to read, so it is counted at once. A
// timed cell counted at its first measuring had stayed counted when a later one failed, so a trained model was marked
// measured over a failed repeat (SQA-777).
func (cells modelCells) acquire(sel Selected, subject string, measure func() (contended bool, err error)) (young youngCell, again bool) {
	if !readsServing(sel.Validation) {
		cells[sel.Model]++
		return youngCell{}, false
	}
	return youngCell{
		subject: subject, recipe: sel.Recipe, userSize: userSizeValidation(sel.Validation),
		measure: measure, acquired: func() { cells[sel.Model]++ },
	}, true
}

// errNoProgress marks a timed cell whose run holds no more attempts after one was taken and read: its cells cannot
// reach the attempts that read and judge them, so it is measured no more and fails by name.
var errNoProgress = errors.New("its run holds no more attempts after another was taken")

// measureYoung measures again, after the run's other cells, each timed cell the run has taken too few attempts of
// (scorecard.OwnAttempts), one pass over them at a time, until each holds enough: as many as its reading is the median
// of, three of a short timing and one of a training session or of a request at a person's size, so a reading is of the
// code its run ran and a step between two runs shows in the later one; and five attempts of its own under the
// environment it ran in, which judge it, so a cell first measured under an environment, as every device cell is once
// its environment names the libraries it ran on, is judged from the run that measured it so (scorecard.Reference).
// Each pass reads the store once and each attempt of a cell is taken after the run's other measurements, never
// straight after its own last: of the store's attempts to 2026-12-11, two of a recipe taken under ten minutes apart
// moved by a median 1.9% of its load and 15.5% of a whole output, where two taken ten minutes to two hours apart moved
// by 6.6% and 3.5%, as two in separate runs did (4.9% to 6.8% and 4.7% to 5.4%), so attempts taken back to back would
// read and judge a cell by a noise its later runs do not keep. A new attempt must grow the count for its own run
// (SQA-766, SQA-777). Dropped and partly resident loads can alternate on the same commit. The scorecard counts
// them separately, so compare each with its last count at that start. A changing preset still stalls on returning
// to a start with no more readings (errNoProgress).
// An attempt that lost part of its record reads nothing and counts as none (scorecard.Own.Lost),
// so a cell whose newest attempt lost one is never judged or counted, is measured again where the run has not measured
// it since, and fails by name, saying what it lost, where its last measuring was lost so: five such attempts had judged
// it (SQA-820).
// A measuring taken beside other work, whose attempt is set aside, is taken again on the next pass, and a cell measured
// so twice running fails by name (errMeasuredBesideWork), as a cell the run measured first does; a contended pass had
// dropped its cell short of its attempts with nothing said. One whose attempts no cell of its own reads is measured no
// more, and says so, and one whose measuring failed is measured no more, its failure recorded with its subject.
// A cell that owes no attempt more is counted among its model's (youngCell.acquired); one that failed, or that a run
// cancelled or a store unread left young, is not, so no trained model whose repeat failed has had its one measurement
// (SQA-777). A run with no store measures nothing again, and a run cancelled returns why: it had returned nothing, as
// a run that took every attempt does. Each measuring again is recorded in the run's cell progress as the cell it was,
// with its pass and the attempts it holds of those it needs, and its failure counted as the cell's (noteCells, SQA-776).
func measureYoung(ctx context.Context, output io.Writer, store *overgodb.Store, cells []youngCell, record func(subject string, err error) (broke bool)) error {
	// ended records a measuring again that ended on err, and ends it in the cells' progress as the cell it was.
	ended := func(subject string, err error) {
		broke := record(subject+", measured again", err)
		if broke {
			fmt.Fprintf(output, "validate -run: %s failed on repeat: %v\n", subject, err)
		}
		noteCells(ctx, output, func(progress *plan.CellProgress) { progress.End(broke) })
	}
	if store == nil {
		for _, cell := range cells {
			cell.acquired()
		}
		return nil
	}
	for pass := 1; len(cells) > 0; pass++ {
		if err := store.Refresh(ctx); err != nil {
			return err
		}
		own, err := scorecard.OwnAttempts(ctx, store)
		if err != nil {
			return err
		}
		var next []youngCell
		for _, cell := range cells {
			holds := own(cell.recipe, cell.userSize)
			last := cell.last[holds.Start]
			switch {
			case holds.Judged:
				cell.acquired()
				continue
			case holds.Newest == last.Newest && !cell.contended:
				fmt.Fprintf(output, "validate -run: %s is measured no more: its cells read no attempt its last measuring took\n", cell.subject)
				cell.acquired()
				continue
			case !cell.contended && holds.Run == last.Run && holds.Held <= last.Held:
				why := "so its cells never hold the attempts that read and judge them"
				if holds.Lost != "" {
					why = "since its newest attempt reads nothing, having lost part of its record: " + holds.Lost
				}
				ended(cell.subject, fmt.Errorf("%w: %d before it and %d after, of the run at %q with load start %q, %s", errNoProgress, last.Held, holds.Held, holds.Run, holds.Start, why))
				continue
			}
			// A run cancelled takes no attempt more, and the cells still young stay owed.
			if err := ctx.Err(); err != nil {
				return err
			}
			if cell.last == nil {
				cell.last = make(map[runrecord.LoadStart]scorecard.Own)
			}
			cell.last[holds.Start] = holds
			fmt.Fprintf(output, "validate -run again: %s, of which this run has taken %d attempts, too few to read and judge its cells\n", cell.subject, holds.Held)
			attempts := plan.RepeatAttempts{Held: holds.Held, RunNeeds: holds.RunNeeds, Readings: holds.Readings, ReadingsNeed: holds.ReadingsNeed}
			noteCells(ctx, output, func(progress *plan.CellProgress) { progress.Again(cell.subject, time.Now(), pass, attempts) })
			contended, err := cell.measure()
			switch err = judged(ctx, err); {
			case unfinished(err):
				// A measuring again the run's stop ended leaves its cell and the rest owed, none failed or ended (SQA-801).
				return err
			case err != nil:
				ended(cell.subject, err)
				continue
			case contended && cell.contended:
				fmt.Fprintf(output, "validate -run: %s was measured again beside other work both times, and its cells keep the attempts they had\n", cell.subject)
				ended(cell.subject, errMeasuredBesideWork)
				continue
			case contended:
				fmt.Fprintf(output, "validate -run: %s was measured again beside other work, so the next pass takes that measuring again\n", cell.subject)
			}
			noteCells(ctx, output, (*plan.CellProgress).Finish)
			cell.contended = contended
			next = append(next, cell)
		}
		cells = next
	}
	return nil
}

// noteCells records a transition of the cells' progress in the measurement run of the phase under ctx (recordsOf): a
// cell's start or end, or its measuring again, never while it runs. Outside a run it records nothing.
func noteCells(ctx context.Context, output io.Writer, change func(*plan.CellProgress)) {
	path := recordsOf(ctx).record
	if path == "" {
		return
	}
	if err := plan.RecordCells(path, change); err != nil {
		fmt.Fprintf(output, "validate -run: the run record %s does not keep the cells' progress: %v\n", path, err)
	}
}

// errMeasuredBesideWork marks a timed cell measured beside other work both times: no usable timing was taken, the
// scorecard keeps the times it had, and the cell earns no credit, so a resumed cycle measures it again on a quiet
// machine (contended-credit, SQA-481). It is neither a failure of the cell nor a measurement of it.
var errMeasuredBesideWork = errors.New("measured beside other work both times, the scorecard keeping the times it had and a resumed cycle measuring them again")

// watchedRun is how a go test run of the lanes or the cells, under ctx, is watched on output: each test named as it
// starts and each long test's wall reported, one that fails reported, and recorded in the run this is a phase of, as it
// fails (laneWatch); and, called once a run failed, what it left without a result and its diagnostics. A failure go test
// reports once the run is stopped, and a test the stop left without a result, are the stop's and no test's: each is
// said and none recorded failed (interrupted, SQA-801). Each test's whole output is named where outputs keeps it.
func watchedRun(ctx context.Context, output io.Writer, outputs *landing.TestOutputs) (testevidence.GoTestOptions, func(testevidence.GoTestReport, error)) {
	watch := newLaneWatch(ctx, output)
	watch.outputs = outputs
	options := testevidence.GoTestOptions{DiagnosticBytes: clioptions.DiagnosticTailBytes, Progress: func(done testevidence.PackageProgress) {
		fmt.Fprintf(output, "%s\t%s\t%s\n", done.Action, done.Package, done.Elapsed)
		watch.ran(done)
	}, Tests: func(progress testevidence.TestProgress) {
		if progress.Action == "fail" {
			if _, halted := interrupted(ctx); halted != nil {
				fmt.Fprintf(output, "validate -run: %s %s ended by the run's stop, which is no failure of its own: %v\n", progress.Package, progress.Test, halted)
				watch.sayKept(progress.Package, progress.Test)
				return
			}
		}
		watch.observe(progress)
	}}
	return options, func(report testevidence.GoTestReport, err error) {
		if _, halted := interrupted(ctx); halted != nil {
			fmt.Fprintf(output, "validate -run: the run's stop ended the step, so its open tests are kept as they were: %v\n", halted)
			watch.stopped()
		} else {
			watch.ended(err)
		}
		for _, diagnostic := range report.Diagnostics {
			fmt.Fprintf(output, "validate -run: diagnostic: %s\n", diagnostic)
		}
	}
}

// testEnvironment is the environment a go test of the lanes or the cells runs in: this process's, but for the run
// record it is a phase of, in which its own tests record nothing, and what it adds.
func testEnvironment(environment []string) []string {
	inherited := slices.DeleteFunc(os.Environ(), func(variable string) bool {
		return strings.HasPrefix(variable, clioptions.MeasurementRunEnvironment+"=")
	})
	return mergeEnvironment(inherited, environment)
}

// acquire runs one cell's command and says why it acquired nothing; a lane's tests run as the gate's
// (landing.RunLaneTest). A go test command is acquired by the outcomes it requires, never
// by its exit: it runs once with -json, and testevidence's report of that
// run's events must show each package the command names completing with a
// passing test its -run selector matches, as requiredPass judges. Its
// packages' progress and any failure's retained output go to output. Any
// other command is a producer whose exit is its own verdict: it publishes
// records or judges its own typed test report.
func acquire(ctx context.Context, output io.Writer, root, name string, args []string, environment ...string) (testevidence.GoTestReport, error) {
	if name != "go" || len(args) == 0 || args[0] != "test" {
		return testevidence.GoTestReport{}, runCell(ctx, output, root, name, args, environment...)
	}
	// The command is read as every verifier is, so its packages and selector
	// mean what they mean to testevidence.
	words := []string{name}
	for _, arg := range args {
		words = append(words, "'"+strings.ReplaceAll(arg, "'", `'\''`)+"'")
	}
	parsed, err := verifycmd.ParseVerify(strings.Join(words, " "))
	if err != nil {
		return testevidence.GoTestReport{}, err
	}
	invocation, selected := parsed.GoTests()[0], func(string) bool { return true }
	if invocation.Target != nil {
		selected = invocation.Target.MatchString
	}
	// Stop at the first failing test (SQA-618) so a multi-test command never spends hours running remaining tests after
	// a red.
	testArgs := slices.Insert(slices.Clone(args), 1, "-json")
	if !slices.Contains(testArgs, "-failfast") {
		testArgs = slices.Insert(testArgs, 2, "-failfast")
	}
	// A cell's output is kept as its tail alone: no file is written beside a timed measurement.
	options, ended := watchedRun(ctx, output, nil)
	report, err := testevidence.RunGoTestCommand(ctx, processcontrol.Command{Path: name, Args: testArgs, Dir: root, Env: testEnvironment(environment)}, options)
	if err != nil {
		ended(report, err)
	}
	return report, errors.Join(err, testevidence.RequiredPass(report, invocation.Packages, selected))
}

// runStop is how the run under a context stoppable gave was stopped: when, and why (a signal, processcontrol.SignalError,
// or a cancellation).
type runStop struct {
	at    time.Time
	cause error
}

// runStopKey is the key a run's context keeps where its stop is kept under (stoppable).
type runStopKey struct{}

// stoppable is parent for a run's work: it ends as parent ends, but only once the moment and cause of parent's end are
// kept under it (runStop), so every process the stop ends is ended after that moment, and every verdict the stop causes
// is reached after it (interrupted, judged, failedBefore). release lets parent go.
func stoppable(parent context.Context) (ctx context.Context, release func()) {
	kept := new(atomic.Pointer[runStop])
	ctx, cancel := context.WithCancelCause(context.WithValue(context.WithoutCancel(parent), runStopKey{}, kept))
	unwatch := context.AfterFunc(parent, func() {
		cause := context.Cause(parent)
		kept.Store(&runStop{at: time.Now(), cause: cause})
		cancel(cause)
	})
	return ctx, func() {
		unwatch()
		cancel(nil)
	}
}

// interrupted is when the run under ctx was stopped and why, wrapped in errInterrupted, the one home every site of the
// run asks (SQA-801); nil while it runs. Under a context no run keeps (stoppable), one that ended was stopped at a moment
// not known, so before every verdict asked of it.
func interrupted(ctx context.Context) (time.Time, error) {
	kept, keeps := ctx.Value(runStopKey{}).(*atomic.Pointer[runStop])
	if keeps {
		if stop := kept.Load(); stop != nil {
			return stop.at, fmt.Errorf("%w: %w", errInterrupted, stop.cause)
		}
		return time.Time{}, nil
	}
	if ctx.Err() != nil {
		return time.Time{}, fmt.Errorf("%w: %w", errInterrupted, context.Cause(ctx))
	}
	return time.Time{}, nil
}

// judged is err, the verdict of work under ctx that has just returned it, as the run takes it: unfinished where the run
// was stopped by then (interrupted), as a process the stop ended answers whatever it answers, and err itself otherwise.
// The run's own stop is told from a test's own death by the run's context alone: a test that crashes by its own signal
// (SIGSEGV, SIGABRT), or ends at a timeout of its own, ends while the run runs, and stays a failure.
func judged(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}
	if _, halted := interrupted(ctx); halted != nil {
		return fmt.Errorf("%w; it ended: %v", halted, err)
	}
	return err
}

// failedBefore are those of broke, tests a step's go test reported failed, whose failure it reported before the run
// under ctx was stopped (interrupted): test2json reports a test whose binary the stop ended as failed, which is the
// stop's verdict, not the test's, and a failure reported with no time it can be read at is no verdict either, said.
func failedBefore(ctx context.Context, output io.Writer, report testevidence.GoTestReport, broke []string) []string {
	stopped, _ := interrupted(ctx)
	ended := map[string]time.Time{}
	for _, test := range report.TestCosts() {
		if test.Action != "fail" || test.End == "" {
			continue
		}
		at, err := time.Parse(time.RFC3339Nano, test.End)
		if err != nil {
			fmt.Fprintf(output, "validate -run: %s %s failed at a time that cannot be read, which is no verdict: %v\n", test.Package, test.Name, err)
			continue
		}
		ended[plan.PassedTest(test.Package, test.Name)] = at
	}
	return slices.DeleteFunc(broke, func(key string) bool {
		at, reported := ended[key]
		return !reported || !at.Before(stopped)
	})
}

// errNoMoreSteps is what a step of runSteps answers when the steps after it are not to run: a run of the lanes that
// yielded to a newer commit due, or stopped at its first failure, takes no turn of the card and no side of the quiet
// machine for steps it will not run (SQA-438).
var errNoMoreSteps = errors.New("no more steps")

// runSteps runs step inside outer while any is left, outer holding what the step needs beside it (the quiet machine's shared side, and
// for a lane on the card the card's turn), so a waiter takes them between steps; it answers their errors together. A
// step that answers errNoMoreSteps ends it, and the step's answer is outer's: a step outer runs again with the whole card
// after a share of it was refused memory answers what the second run did, and the steps after it run where that passed
// (SQA-621).
func runSteps(outer func(work func() error) error, left func() bool, step func() error) error {
	var failed error
	for left() {
		ran := outer(step)
		if errors.Is(ran, errNoMoreSteps) {
			break
		}
		failed = errors.Join(failed, ran)
	}
	return failed
}

// linkedRun gives a command this one starts with go run the link flags linked, which its tool is built with (runTool):
// the execution identities this one was linked with, as both are built from one tree, and a plain go run would hold
// none and give again nothing a process before it answered. Any other command is left as it is, a go test above all: a
// test's build keeps no answer beyond its process.
func linkedRun(name string, args []string, linked string) []string {
	if linked == "" || name != "go" || len(args) == 0 || args[0] != "run" {
		return args
	}
	return slices.Insert(slices.Clone(args), 1, "-ldflags="+linked)
}

// runToolsKey is the key a run's context keeps its tools under, a *gosource.Binaries: each go run of a tool a command of
// the run starts through runCell runs as the binary the tools build of the tool once for the run (runTool). The
// preflight and the cells had started go run for every cell, which loaded the module, hashed its sources and checked or
// linked the tool again each time, for five tools (SQA-756).
type runToolsKey struct{}

// coverKey is the key a covered run's context keeps the packages its tools count the execution of under (captureReach),
// a string: each tool it starts is the run's covered build of it (runTool), made once for the run beside the timed one.
type coverKey struct{}

// runTool is the binary tools build of the tool a go run's arguments run, from the checkout at root, and the
// arguments the binary is given. The cell's command stays the go run it names, which its credit keys by the build
// identity of the package commandBuild names (cellCode), so a credit earned under go run stands for the binary, built
// from that package in the same checkout and as go run builds it: under the flags the command gives go run, linked with
// this command's execution identities (linkedRun), with no version control stamp, which a binary holding one reads for
// the commit it runs where go run's reads the checkout's (runrecord.ExecutableCodeCommit, capabilityruntime's
// codeScope), and without the symbol table and debug information, which go run's leaves out. A go run whose package
// commandBuild cannot name is refused, as its credit is. Under a covered run's context (coverKey) it is the tool's
// covered build, counting what the packages named there execute, which no timed run starts.
func runTool(ctx context.Context, tools *gosource.Binaries, root string, args []string) (string, []string, error) {
	command := linkedRun("go", args, strings.TrimSpace("-s -w "+inferencesurface.Linked()))
	named := commandBuild(command)
	if named == nil {
		return "", nil, fmt.Errorf("go %s names no package of the module to build", strings.Join(args, " "))
	}
	at := slices.Index(command, named[len(named)-1])
	flags := []string{"-buildvcs=false"}
	if cover, _ := ctx.Value(coverKey{}).(string); cover != "" {
		flags = slices.Insert(flags, 0, "-cover", "-coverpkg="+cover)
	}
	binary, err := tools.Binary(ctx, root, nil, slices.Concat(flags, command[1:at+1])...)
	return binary, command[at+1:], err
}

// mergeEnvironment merges extra into base, replacing OVERGO_DATA_ROOT cleanly
// through dataroot.EnvWith when extra binds it.
func mergeEnvironment(base, extra []string) []string {
	env := slices.Clone(base)
	for _, entry := range extra {
		if dataRoot, ok := strings.CutPrefix(entry, dataroot.Env+"="); ok {
			env = dataroot.EnvWith(env, dataRoot)
			continue
		}
		env = append(env, entry)
	}
	return env
}

// runCell executes one re-acquisition command at the repository root through the
// process owner, with environment added to this process's; the invoked
// producer guards its own device admission. A go run of a tool runs as the binary the
// run ctx is the context of builds of it once (runToolsKey), or, started outside a run,
// as one built for this command alone. A command that fails is answered by the
// error it ended on (clioptions.CommandCause), which it writes to a file of its own:
// its standard error whole had led with a producer's preamble, which the run's record
// kept for the cause (SQA-695).
func runCell(ctx context.Context, output io.Writer, root, name string, args []string, environment ...string) (err error) {
	if name == "go" && len(args) > 0 && args[0] == "run" {
		tools, held := ctx.Value(runToolsKey{}).(*gosource.Binaries)
		if !held {
			tools = &gosource.Binaries{}
			defer func() { err = errors.Join(err, tools.Remove()) }()
		}
		if name, args, err = runTool(ctx, tools, root, args); err != nil {
			return err
		}
	}
	errorFile, err := os.CreateTemp("", "overgo-validate-cell-*.error")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.Remove(errorFile.Name())) }()
	if err := errorFile.Close(); err != nil {
		return err
	}
	stderr := new(processcontrol.TailWriter)
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path: name, Args: args, Dir: root, Env: mergeEnvironment(os.Environ(), append(slices.Clone(environment), clioptions.ErrorFileEnvironment+"="+errorFile.Name())),
		Stdout: output, Stderr: io.MultiWriter(output, stderr),
	})
	if err != nil {
		return fmt.Errorf("%w: %s", err, clioptions.CommandCause(errorFile.Name(), stderr.Tail()))
	}
	if receipt.ExitCode != 0 {
		return fmt.Errorf("exit=%d: %s", receipt.ExitCode, clioptions.CommandCause(errorFile.Name(), stderr.Tail()))
	}
	return nil
}

// acquireServing owns the producer's result file until actual child completion.
// A failed command may still have published attempts, so read its handoff
// before returning the execution error. A successful command must name at
// least one, and each it names must be a serving observation: it returns every
// one (servingattempt.OutputEnvironment).
func acquireServing(ctx context.Context, output io.Writer, root, name string, args []string, environment ...string) (attempts []artifact.ID, err error) {
	scratch, err := os.MkdirTemp("", "overgo-validate-serving-")
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(scratch)) }()
	path := filepath.Join(scratch, "attempt.json")
	environment = append(slices.Clone(environment), servingattempt.OutputEnvironment+"="+path)
	err = runCell(ctx, output, root, name, args, environment...)
	attempts, readErr := servingattempt.ReadHandoff(path)
	if errors.Is(readErr, os.ErrNotExist) && err != nil {
		return nil, err
	}
	if reason, said := servingattempt.NoLarger(path); errors.Is(readErr, os.ErrNotExist) && said {
		return nil, fmt.Errorf("%w: %s", errNoLargerRequest, reason)
	}
	if readErr == nil && len(attempts) == 0 {
		readErr = errors.New("producer named no serving observation")
	}
	if readErr == nil && slices.ContainsFunc(attempts, func(attempt artifact.ID) bool { return attempt.Kind() != artifact.KindEvidence }) {
		readErr = fmt.Errorf("producer named %v, not serving observations alone", attempts)
	}
	if readErr != nil {
		return nil, errors.Join(err, fmt.Errorf("serving attempt handoff: %w", readErr))
	}
	return attempts, err
}

// acquireTraining owns this invocation's scratch until actual child completion,
// then credits only the exact fresh proof the child handed off. Active aliases
// and another concurrent same-recipe run cannot substitute for that result. It
// returns the serving observations the proof's verified run depends on, its
// session's, which the cell's measurement sets aside when it was taken beside
// other work as it does a serving cell's (measureCell): a proof that returned
// none had left its contended session live in its cells (SQA-766). A verified
// run that depends on none is refused, as a serving producer that names none is.
func acquireTraining(ctx context.Context, output io.Writer, root string, store *overgodb.Store, cell ModelValidation, name string, args []string, environment ...string) (attempts []artifact.ID, err error) {
	if store == nil {
		return nil, errors.New("training proof acquisition requires the selected store")
	}
	at := slices.Index(args, "-out")
	if at < 0 || at+1 >= len(args) {
		return nil, errors.New("training proof command names no checkpoint output")
	}
	scratch, err := os.MkdirTemp("", "overgo-validate-proof-")
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(scratch)) }()
	if err := store.Refresh(ctx); err != nil {
		return nil, err
	}
	_, before := store.Head()
	args = slices.Clone(args)
	args[at+1] = filepath.Join(scratch, "checkpoint")
	path := filepath.Join(scratch, "verification.json")
	environment = append(slices.Clone(environment), trainingworkflow.VerificationOutputEnvironment+"="+path)
	err = runCell(ctx, output, root, name, args, environment...)
	if err = errors.Join(err, store.Refresh(context.WithoutCancel(ctx))); err != nil {
		return nil, err
	}
	attempts, handoff, err := provenAttempts(ctx, store, cell.Recipe, path, before)
	if err != nil {
		return nil, err
	}
	fmt.Fprintf(output, "validate -run: acquired training proof %s/%s\n", handoff.Gate, handoff.Run)
	return attempts, nil
}

// provenAttempts are the serving observations the verified run of the training proof handed off at path depends on,
// its session's: the handoff (trainingworkflow.VerificationOutputEnvironment) must name a gate and run that verify
// recipeID (runrecord.VerifyGateRun), each introduced to store after the head sequence before the proof started, and
// the run must depend on one at least. A proof's measurement and a restoration control's training trial take its
// attempts so, as a serving producer's are handed off (servingattempt.OutputEnvironment).
func provenAttempts(ctx context.Context, store *overgodb.Store, recipeID artifact.ID, path string, before uint64) ([]artifact.ID, modelrecipe.Verification, error) {
	var handoff modelrecipe.Verification
	if err := jsonfile.DecodeStrict(path, &handoff); err != nil {
		return nil, handoff, fmt.Errorf("training proof handoff: %w", err)
	}
	verified, err := runrecord.VerifyGateRun(ctx, store, recipeID, handoff.Gate, handoff.Run)
	if err != nil {
		return nil, handoff, fmt.Errorf("training proof handoff: %w", err)
	}
	for _, id := range []artifact.ID{handoff.Gate, handoff.Run} {
		introduced, found, err := store.ArtifactIntroduction(ctx, id)
		if err != nil {
			return nil, handoff, err
		}
		if !found || introduced.Sequence <= before {
			return nil, handoff, errors.New("training proof handoff predates this producer attempt")
		}
	}
	var attempts []artifact.ID
	for _, input := range verified.Run.Inputs {
		described, found, err := store.Artifact(ctx, input)
		if err != nil {
			return nil, handoff, err
		}
		if found && described.Schema == runrecord.ServingObservationSchema {
			attempts = append(attempts, input)
		}
	}
	if len(attempts) == 0 {
		return nil, handoff, fmt.Errorf("training proof handoff: run %s depends on no serving observation of its session", handoff.Run)
	}
	return attempts, handoff, nil
}

// displayName names a cell by its model name when present, else its identity.
func displayName(cell ModelValidation) string {
	if cell.ModelName != "" {
		return cell.ModelName
	}
	return cell.Model.String()
}

// laneProgress shares the starting results and the active lane's current debt with the result writer.
type laneProgress struct {
	before map[string]plan.TestResult
	owed   map[string]plan.LaneOwed
	active func()
}

// resultKeeper keeps a run's lane tests' results as each ends (plan.RecordResults), at the commit root holds, which
// may be a worktree of the trunk's, in the state of the checkout kept, so a run cut short or yielded keeps what it ran
// (lanes-record); it keeps nothing where none is kept, no lane runs (lanes, the names of those the run runs), or the
// checkout holds uncommitted changes, whose results are no commit's (gitauthority.CleanHead). A lane kept whole that is
// neither one the re-test runs nor one this run runs is retired, and the record drops it (SQA-749).
func resultKeeper(ctx context.Context, output io.Writer, root string, kept processlock.Trunk, lanes []string, progress *laneProgress) (keep func(outcome plan.TestResult, tests ...string), flush func(), err error) {
	none := func(plan.TestResult, ...string) {}
	if kept.Checkout() == "" || len(lanes) == 0 {
		return none, func() {}, nil
	}
	live := slices.Concat(landing.RetestLaneNames(ctx), lanes)
	commit, clean, err := gitauthority.CleanHead(ctx, root)
	if err != nil {
		return nil, nil, err
	}
	if !clean {
		fmt.Fprintf(output, "validate -run: the checkout holds uncommitted changes, so no result is kept as %.12s's\n", commit)
		return none, func() {}, nil
	}
	// The whole data root is walked for a result that kept no reads alone, once a run: a lane whose tests cannot read the
	// data keeps empty reads (landing.RunLaneTest), and walked none of it (SQA-744).
	dataDigest := sync.OnceValues(plan.CurrentDataDigest)
	// failed are the tests whose kept result is a failure: a run that clears one keeps it at once, so no end of the run,
	// a kill among them, leaves a cleared failure kept, which the next run would order first (SQA-723).
	before, err := plan.ReadTestResults(kept)
	if err != nil {
		return nil, nil, err
	}
	progress.before = before
	failed := map[string]bool{}
	for test, result := range before {
		failed[test] = result.Failed
	}
	// Results wait here until flush writes them, as a package, the lane or the run ends, or as the walls of the tests
	// kept outgrow the writing (recordCadence).
	pending := map[string]plan.TestResult{}
	flush = func() {
		if len(pending) != 0 && progress.active != nil {
			progress.active()
		}
		for name, debt := range progress.owed {
			debt.Commit, debt.Read = commit, time.Now()
			progress.owed[name] = debt
		}
		if err := plan.RecordResults(kept, pending, progress.owed, live...); err != nil {
			fmt.Fprintf(output, "validate -run: the results of %d tests and progress of %d lanes are not kept: %v\n", len(pending), len(progress.owed), err)
		}
		clear(progress.owed)
		clear(pending)
	}
	keep = func(outcome plan.TestResult, tests ...string) {
		outcome.Commit, outcome.Ended = commit, time.Now()
		if len(tests) > 0 && outcome.Reads == nil {
			digest, err := dataDigest()
			if err != nil {
				fmt.Fprintf(output, "validate -run: the results of %s are not kept: the data root's digest: %v\n", strings.Join(tests, ", "), err)
				return
			}
			outcome.DataDigest = digest
		}
		cleared := false
		for _, test := range tests {
			pending[test] = outcome
			cleared = cleared || failed[test] && !outcome.Failed
			failed[test] = outcome.Failed
		}
		if cleared {
			flush()
		}
	}
	return keep, flush, nil
}

// recordCadence says when a run writes what its tests kept, its results and reaches (write): at each flush, as a
// package, a lane or the run ends, and between a package's tests once the test wall kept since the last writing
// outgrows what that writing took (ran), each writing's own wall measured as it ends. The two costs are held at par: a
// writing is made once the work a kill would take to run again exceeds what writing it costs, so persisting never costs
// more than the work it keeps and a kill between tests loses no more finished work than a writing costs, with no
// interval or multiple chosen by hand. Millisecond tests stay batched as SQA-711 batched them, a writing of the 10 MB
// records taking ~100 ms, while a GPU test of minutes is written as it ends: 68 internal/latentvideo passes, 30 min of
// the card, had waited in memory for their package's end (SQA-748). Before its first writing the run knows no cost, so
// its first test of any wall is written at once, which measures it.
type recordCadence struct {
	write func()
	// cost is the wall the last writing took, and unwritten the test wall kept since.
	cost, unwritten time.Duration
}

// flush writes what the run's tests kept since the last writing, measuring what it takes.
func (records *recordCadence) flush() {
	began := time.Now()
	records.write()
	records.cost, records.unwritten = time.Since(began), 0
}

// ran counts a test's wall as kept and unwritten, writing what is kept once that outgrows the last writing's cost.
func (records *recordCadence) ran(wall time.Duration) {
	if records.unwritten += wall; records.unwritten > records.cost {
		records.flush()
	}
}

// keptReaches is where a run's lane tests keep what they executed: the module their runs cover, none where nothing is
// kept, what each test's last kept reach says, and the commit the run is at.
type keptReaches struct {
	module, commit string
	kept           processlock.Trunk
	known          map[string]plan.TestReach
	output         io.Writer
	// pending are the reaches kept since the last flush, written together as the run's records are (recordCadence).
	pending map[string]plan.ExecutedReach
}

// reachKeeper is where a run keeps what each lane test executed, beside its result, in the state of the checkout kept
// (plan.RecordTestReach), at the commit root holds; none where none is kept, no lane runs, or the checkout holds
// uncommitted changes (gitauthority.CleanHead).
func reachKeeper(ctx context.Context, output io.Writer, root string, kept processlock.Trunk, lanes bool) (keptReaches, error) {
	if kept.Checkout() == "" || !lanes {
		return keptReaches{}, nil
	}
	commit, clean, err := gitauthority.CleanHead(ctx, root)
	if err != nil || !clean {
		return keptReaches{}, err
	}
	known, err := plan.ReadTestReach(kept)
	if err != nil {
		return keptReaches{}, err
	}
	return keptReaches{module: gomodule.Declared(root), kept: kept, commit: commit, known: known, output: output, pending: map[string]plan.ExecutedReach{}}, nil
}

// keep keeps the reach of the test of pkg at the run's commit: what it executed, or the machine it ran on alone
// (landing.LaneTestRun), said for an inapplicability as for any result; nothing where nothing is kept.
func (reaches keptReaches) keep(pkg, test string, tested landing.LaneTestRun) {
	if reaches.module == "" {
		return
	}
	if tested.ReachErr != nil {
		fmt.Fprintf(reaches.output, "validate -run: what %s %s executed is not read, so its result keeps the machine it ran on alone: %v\n", pkg, test, tested.ReachErr)
	}
	reach := tested.Reach
	reach.Commit = reaches.commit
	reaches.pending[testKey(pkg, test)] = reach
}

// flush writes the reaches kept since the last flush, in one reading and one writing of the record.
func (reaches keptReaches) flush() {
	if len(reaches.pending) == 0 {
		return
	}
	if err := plan.RecordTestReaches(reaches.kept, reaches.pending); err != nil {
		fmt.Fprintf(reaches.output, "validate -run: what %d tests executed is not kept: %v\n", len(reaches.pending), err)
	}
	clear(reaches.pending)
}

// cleanStaleScratch removes only abandoned pid-<pid>-* scratch directories
// whose owning process has exited, so concurrent tests holding live scratch
// directories are never wiped mid-run (SQA-622). A scratch folder not made yet holds none.
func cleanStaleScratch(scratch string) error {
	entries, err := os.ReadDir(scratch)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("validate -run: the scratch folder: %w", err)
	}
	for _, entry := range entries {
		name := entry.Name()
		rest, ok := strings.CutPrefix(name, "pid-")
		if !ok {
			continue
		}
		pidStr, _, hasDash := strings.Cut(rest, "-")
		if !hasDash {
			continue
		}
		if !textcheck.Only(pidStr, textcheck.Digits) {
			continue // no run's scratch: a run names its folder by its process
		}
		pid, parseErr := strconv.Atoi(pidStr)
		if parseErr != nil {
			return fmt.Errorf("validate -run: the scratch folder %s names no process: %w", name, parseErr)
		}
		if pid > 0 && !processcontrol.ProcessAlive(pid) {
			if err := os.RemoveAll(filepath.Join(scratch, name)); err != nil {
				return fmt.Errorf("validate -run: an ended run's scratch: %w", err)
			}
		}
	}
	return nil
}
