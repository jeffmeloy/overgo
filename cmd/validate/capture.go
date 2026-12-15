package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/gitauthority"
	"overgo/internal/gomodule"
	"overgo/internal/landing"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/scorecard"
)

// captured says a cell's measurement hands off every attempt its command publishes (acquireServing), so a covered run of
// it can set all of its own aside (scorecard.SetAsideCaptured): the serving and capability cells. Any other cell's run
// publishes a record the scorecard reads, and is judged by everything its build names.
func captured(cell ModelValidation) bool {
	return timedValidation(cell.Validation) && cell.Validation != projectionProof && cell.Validation != trainingProof
}

// captureCell reads what the cell measured, subject, executes (captureReach) by attempt, its command's arguments args,
// whose measurement passed after measured, the cell recorded as the run's current one, so the run's progress names it
// while its covered run runs. A cell whose newest reach was kept under the inputs it consumes now and still says all it
// executes, by the rule its credit and its choice read (cellCredit.executedReach), is not run again: every passed cell
// had run covered, 0.8 to 1.5 times its measurement, at code its last covered run had already read (SQA-793). A reach
// that cannot be judged, and one kept under other inputs, which may run other code, are read again.
func captureCell(ctx context.Context, output io.Writer, root string, credit *cellCredit, cell ModelValidation, subject string, args []string, measured time.Duration, attempt func(ctx context.Context, environment []string) error) {
	build := commandBuild(args)
	_, command, err := boundCommand(cell, credit.Store)
	var inputs string
	if err == nil {
		inputs, err = reachInputs(root, cell, args, command, map[string]string{})
	}
	if err != nil {
		inputs = ""
		fmt.Fprintf(output, "validate -run: what %s consumes cannot be read, so what it executes is read again: %v\n", subject, err)
	}
	held, err := credit.executedReach(cell, build, inputs)
	if held != "" {
		fmt.Fprintf(output, "validate -run: what %s executes is the reach a covered run kept, %s, none of whose code has changed, so it is not read again\n", subject, held)
		return
	}
	if err != nil {
		fmt.Fprintf(output, "validate -run: the reach kept of %s cannot be judged, so it is read again: %v\n", subject, err)
	}
	noteCells(ctx, output, func(progress *plan.CellProgress) { progress.Start(subject+coveredRun, time.Now()) })
	fmt.Fprintf(output, "validate -run: reading what %s executes, in a covered run no reading is taken from\n", subject)
	if err := captureReach(ctx, root, cellIdentity(cell), build, inputs, measured, attempt); err != nil {
		fmt.Fprintf(output, "validate -run: what %s executed is not read, so any change to what its command builds measures it again: %v\n", subject, err)
	}
}

// coveredRun ends the subject a cell's progress names while its covered run runs (captureCell), as ", measured again"
// ends a measuring again's.
const coveredRun = ", in its covered run"

// reachInputs names what cell's command, given args, consumes beside its code, as its reach is kept under: what its
// credit keys it by beside the code (cellKey) and the checkout's files it reads (repositoryInputs). The data root's files
// it reads are not named: no reach is read before its run notes them.
func reachInputs(root string, cell ModelValidation, args []string, command string, memo map[string]string) (string, error) {
	files, err := repositoryInputs(root, cell, args, memo)
	if err != nil || cell.Withheld != "" {
		return "", err
	}
	return fmt.Sprintf("%x", sha256.Sum256([]byte(cellKey(cell)+" "+command+" "+files))), nil
}

// captureReach runs a cell's command once more after its measurement passed, from the run's builds that count what they
// execute (coverKey, over the module of the checkout at root), under a coverage folder each of its processes of the
// module's code writes its counters to, every child of the top one named there (processcontrol.CoverFolderEnvironment,
// GOCOVERDIR), and keeps what they executed (plan.CommandReach) as the reach of the cell named identity, whose command
// builds build, in the trunk's state, with the commit the checkout holds, what the command consumed beside its code
// (inputs, reachInputs), how long its measurement took (measured) and how long this run took. attempt runs the command
// as the measurement did, in ctx, whose tools are the covered ones, with the environment entries it is given. The run is
// never timed, and the timed run's binaries are not these; both are the run's tools (runToolsKey), each built once a
// run. A run that fails, a checkout with uncommitted changes and a run whose processes do not account for what they
// executed keep a reach that names nothing, so a cell's newest reach is never one of an earlier measurement than its
// last whose executed code or inputs have since moved (captureCell).
func captureReach(ctx context.Context, root, identity string, build []string, inputs string, measured time.Duration, attempt func(ctx context.Context, environment []string) error) (err error) {
	kept, err := processlock.RepositoryTrunkOf(ctx, root)
	if err != nil || kept.Checkout() == "" {
		return err
	}
	reach := plan.ExecutedReach{Spawns: true, Build: strings.Join(build, " "), Inputs: inputs, Measured: measured}
	defer func() { err = errors.Join(err, plan.RecordCellReach(kept, identity, reach)) }()
	commit, clean, err := gitauthority.CleanHead(ctx, root)
	if err != nil || !clean {
		return errors.Join(err, errors.New("the checkout holds uncommitted changes, which no commit names"))
	}
	folder, err := os.MkdirTemp("", "overgo-cell-cover-*")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(folder)) }()
	started := time.Now()
	if err := attempt(context.WithValue(ctx, coverKey{}, gomodule.Declared(root)+"/..."), []string{processcontrol.CoverFolderEnvironment + "=" + folder, "GOCOVERDIR=" + folder}); err != nil {
		return fmt.Errorf("the covered run failed: %w", err)
	}
	read, err := plan.CommandReach(root, gomodule.Declared(root), folder)
	if err != nil {
		return err
	}
	read.Commit, read.Build, read.Inputs, read.Measured, read.Capture = commit, reach.Build, inputs, measured, time.Since(started)
	reach = read
	return nil
}

// captureServing is the attempt of a serving or capability cell's covered run (captureReach): its command run as its
// measurement runs it (acquireServing), under environment, which holds no quiet machine for it, so it runs as any
// workload does, and every attempt it published set aside (scorecard.SetAsideCaptured) in the store at storeRoot.
func captureServing(output io.Writer, root, storeRoot, name string, args, environment []string) func(ctx context.Context, cover []string) error {
	return func(ctx context.Context, cover []string) error {
		attempts, err := acquireServing(ctx, output, root, name, args, slices.Concat(environment, cover)...)
		if len(attempts) == 0 {
			return err
		}
		writable, openErr := overgodb.Open(storeRoot)
		if openErr != nil {
			return errors.Join(err, openErr)
		}
		_, asideErr := scorecard.SetAsideCaptured(context.WithoutCancel(ctx), writable, attempts)
		return errors.Join(err, asideErr, writable.Close())
	}
}

// replayReach replays the cells' kept reaches against the trunk's history in the checkout at root, reading records and
// history alone and running nothing: for each cell whose last two measurements each kept a reach that names what they
// executed (plan.CellReach), and each commit on the trunk's first-parent line after the earlier's up to the later's,
// whether the cell's whole build and what the earlier executed would each have chosen it against the earlier's commit
// (codeReach.moved). Only the endpoints have observed commands. An intermediate revision or an endpoint without
// matching inputs counts as reached by both rules and earns no savings. It reports the cells executed reach
// saves, the time their measurements took against what the covered runs took, and every miss: a cell executed reach left
// standing while the later reach says it executed code that changed (landing.ExecutionHolds); a miss fails it. The
// closures are read in the checkout as it is, and a change to what a cell's command reads of the checkout, which both
// rules choose by alike, is not replayed.
func replayReach(ctx context.Context, output io.Writer, root string) error {
	kept, err := processlock.TrunkOf(ctx, root)
	if err != nil {
		return err
	}
	cells, err := plan.CellReach(kept)
	if err != nil {
		return err
	}
	code := &codeReach{ctx: ctx, root: root, closures: map[string]map[string]bool{}, listed: map[string][]string{}, executionAt: landing.ExecutionHolds(ctx, root)}
	var pairs, replayed, whole, executed, unknown int
	var saved, cost time.Duration
	var missed []string
	for _, identity := range slices.Sorted(maps.Keys(cells)) {
		reaches := cells[identity]
		if len(reaches) < 2 || slices.ContainsFunc(reaches, func(reach plan.TestReach) bool { return reach.Spawns || len(reach.Executed) == 0 }) {
			continue
		}
		earlier, later := reaches[0], reaches[1]
		pairs++
		cost += earlier.Capture + later.Capture
		listed, err := gitauthority.Query(ctx, root, "rev-list", "--first-parent", "--reverse", earlier.Commit+".."+later.Commit)
		if err != nil {
			return err
		}
		build := strings.Fields(earlier.Build)
		for at := range strings.FieldsSeq(string(listed)) {
			replayed++
			if at != later.Commit || !artifact.ValidHexDigest(earlier.Inputs) || earlier.Inputs != later.Inputs ||
				earlier.Build == "" || earlier.Build != later.Build || earlier.Machine == "" || earlier.Machine != later.Machine {
				unknown++
				whole++
				executed++
				continue
			}
			changed, err := code.changedTo(earlier.Commit, at)
			if err != nil {
				return err
			}
			byBuild, err := code.moved(build, at, earlier.Commit, changed, nil)
			if err != nil {
				return err
			}
			byExecution, err := code.moved(build, at, earlier.Commit, changed, &earlier)
			if err != nil {
				return err
			}
			if byBuild {
				whole++
			}
			if byExecution {
				executed++
				continue
			}
			if byBuild {
				saved += earlier.Measured
			}
			if holds, _, err := code.executionAt(at, earlier.Commit, later); err != nil || !holds {
				missed = append(missed, fmt.Sprintf("the cell %s at %s: what it executed at %s changed since %s", identity, at, later.Commit, earlier.Commit))
			}
		}
	}
	fmt.Fprintf(output, "validate -replay-reach: %d cell(s) with two reaches, %d cell commit(s) replayed: the whole build chose %d, executed reach %d, so %d saved\n",
		pairs, replayed, whole, executed, whole-executed)
	fmt.Fprintf(output, "validate -replay-reach: %d lacked matching command, build, machine or input evidence and were counted by both\n", unknown)
	fmt.Fprintf(output, "validate -replay-reach: the saved cells' measurements took %s and the covered runs %s, net %s\n", saved, cost, saved-cost)
	if len(missed) > 0 {
		return fmt.Errorf("validate -replay-reach: %d miss(es):\n  %s", len(missed), strings.Join(missed, "\n  "))
	}
	if replayed == unknown {
		fmt.Fprintln(output, "validate -replay-reach: inconclusive, no comparable cells")
	} else {
		fmt.Fprintln(output, "validate -replay-reach: no miss among comparable cells")
	}
	return nil
}
