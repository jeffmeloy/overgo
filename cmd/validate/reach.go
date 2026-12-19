package main

import (
	"context"
	"crypto/sha256"
	"fmt"
	"slices"
	"strings"
	"sync"

	"overgo/internal/gitauthority"
	"overgo/internal/landing"
	"overgo/internal/pathidentity"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/scorecard"
)

// boundCommand identifies the ordered arguments and environment before
// per-attempt scratch, coverage and logging paths are allocated. Quoting
// each string preserves argument boundaries and arbitrary path bytes.
func boundCommand(cell ModelValidation, store string) (args []string, digest string, err error) {
	name, args, env, err := cellCommand(cell, store)
	if err != nil {
		return nil, "", err
	}
	command := fmt.Sprintf("%q %q %q", name, args, cellEnvironment(cell.Validation, env))
	return args, fmt.Sprintf("%x", sha256.Sum256([]byte(command))), nil
}

// reached keeps the command identities of eligible cells that the cycle
// measures or leaves standing. Publication takes them from the phase itself.
func (plan Plan) reached(ctx context.Context, root, store string, compared *scorecard.Record, registered []ModelValidation) (Plan, error) {
	chosen, stood, err := reachedCells(ctx, root, store, compared, registered)
	if err != nil {
		return Plan{}, err
	}
	plan.commands = make(map[string]string, len(plan.Run))
	plan.Run = slices.Clone(plan.Run)
	for index, sel := range plan.Run {
		cell := sel.ModelValidation
		if cell.Withheld != "" {
			continue
		}
		_, digest, err := boundCommand(cell, store)
		if err != nil {
			// Dry runs name the refusal too. Leave it unbound and due for
			// preflight alongside every other selected command.
			plan.Run[index].Reason = fmt.Sprintf("run: cannot form the command: %v", err)
			continue
		}
		plan.commands[cellKey(cell)] = digest
	}
	run := plan.Run
	plan = plan.Chosen(chosen, compared)
	// The cells of the run that only their reach leaves unmeasured, which a cycle's cells phase counts on it (executeMeasured).
	for _, sel := range run {
		same := func(other Selected) bool {
			return cellIdentity(other.ModelValidation) == cellIdentity(sel.ModelValidation)
		}
		if stood[cellKey(sel.ModelValidation)] && !slices.ContainsFunc(plan.Run, same) {
			plan.stood = append(plan.stood, sel.ModelValidation)
		}
	}
	return plan, nil
}

// reachedCells says which cells, of those registered, a change since the commit the scorecard record compared measured
// can move. A cell is moved by a change to the code its command's binary runs (codeReach.moved: a changed file its build
// compiles or embeds, judged by what a covered run of the cell executed where one at that commit said all it did, the
// kernels and the module's requirements), by one its command reads of the checkout (commandReads), or by a change
// to its bound command. Each is read from the command the cell runs, never from a table by task: one
// package a task and five command directories without their imports had left out what cmd/evaluate and cmd/recipe import
// beside the task's own package, so an edit to the evaluation, the serving attempt or the capability runtime reached no
// cell that runs it, and its row was published unchosen with the reading it had (SQA-780). A cell whose command cannot
// be read, or runs no Go build of this checkout, is reached: what would move it is unknown. Without a record every cell
// is reached. stood are the keys of the cells a change to their whole build would have moved and what a covered run of
// them executed leaves standing: the measurements their reaches spare.
func reachedCells(ctx context.Context, root, storeRoot string, compared *scorecard.Record, registered []ModelValidation) (chosen func(ModelValidation) bool, stood map[string]bool, err error) {
	if compared == nil || compared.Commit == "" {
		return func(ModelValidation) bool { return true }, nil, nil
	}
	code, err := newCodeReach(ctx, root)
	if err != nil {
		return nil, nil, err
	}
	changed, err := code.changed(compared.Commit)
	if err != nil {
		return nil, nil, err
	}
	// A checkout whose commands cannot be listed chooses no cells: its run stops on the refusal, and carries none
	// unchosen.
	reached, stood := map[string]bool{}, map[string]bool{}
	for _, cell := range registered {
		if cell.Withheld != "" {
			continue
		}
		moved, byReach, err := reaches(code, compared, storeRoot, cell, changed)
		if err != nil {
			return nil, nil, err
		}
		if moved {
			reached[cellKey(cell)] = true
		}
		if byReach {
			stood[cellKey(cell)] = true
		}
	}
	// A cell binding could not judge has no key (cellKey), and runs whatever a run of it found before.
	return func(cell ModelValidation) bool { return cell.Withheld != "" || reached[cellKey(cell)] }, stood, nil
}

// reaches says one of the files changed since the commit base moves cell (reachedCells), and, of a cell none moves,
// whether only what a covered run of it executed says so (stood): its whole build has changed.
func reaches(code *codeReach, compared *scorecard.Record, storeRoot string, cell ModelValidation, changed []string) (moved, stood bool, err error) {
	args, digest, err := boundCommand(cell, storeRoot)
	build := commandBuild(args)
	if err != nil || build == nil || compared.Commands[cellKey(cell)] != digest {
		// What would move a command that cannot be formed, or builds nothing of this checkout, is unknown: the cell
		// is chosen, and its run refuses by name a command it cannot form (preflightCells).
		return true, false, nil
	}
	reads, err := commandReads(code.root, cell, args)
	if err != nil {
		return false, false, fmt.Errorf("the files %s %s reads: %w", cell.Model, cell.Validation, err)
	}
	if slices.ContainsFunc(changed, func(file string) bool { return readBy(reads, file) }) {
		return true, false, nil
	}
	base := compared.Commit
	reach, err := code.reach(cell, build, base)
	if err != nil {
		return false, false, err
	}
	if reach != nil {
		inputs, err := reachInputs(code.root, cell, args, digest, map[string]string{})
		if err != nil {
			return false, false, err
		}
		if reach.Inputs != inputs {
			reach = nil
		}
	}
	if moved, err = code.moved(build, "HEAD", base, changed, reach); err != nil || moved || reach == nil {
		return moved, false, err
	}
	stood, err = code.moved(build, "HEAD", base, changed, nil)
	return false, stood, err
}

// codeReach is the one rule a cell's credit (cellCode) and its choice (reachedCells) read of whether a change moves the
// code its command runs, in the checkout at root, so no cell is credited by one and chosen by the other for one change:
// a changed file the closure of its command's build names (scorecard.CommandClosure, its compiled, excluded and embedded
// files) moves it, unless a covered run of the cell, at the commit the change is read from, said all it executed
// (plan.CellReach), and the change, read by the rule a lane test's reach is read by (landing.ExecutionHolds), changed
// none of it, no package-level code or path outside a package the closure names, and neither the kernels nor the module's
// requirements (scorecard.TouchesSurface). A cell with no such reach, and one whose changes cannot be read, is judged by
// every file its build names, as before. Each closure, listing of changes and reading of the record is made once.
type codeReach struct {
	ctx         context.Context
	root        string
	closures    map[string]map[string]bool
	listed      map[string][]string
	machine     func() string
	executionAt func(at, base string, reach plan.TestReach) (bool, []string, error)
	// kept is the checkout whose state keeps the cells' reaches, none where none is read; cells are those last read,
	// while the record is as stamp says it was.
	kept  processlock.Trunk
	stamp string
	cells map[string][]plan.TestReach
}

// commandReach shares command closures and commit comparisons within a run.
func commandReach(ctx context.Context, root string) *codeReach {
	return &codeReach{ctx: ctx, root: root, closures: map[string]map[string]bool{}, listed: map[string][]string{},
		machine: sync.OnceValue(plan.MachineIdentity), executionAt: landing.ExecutionHolds(ctx, root)}
}

// newCodeReach is the rule for the checkout at root, reading the cells' reaches kept in its trunk's state
// (processlock.RepositoryTrunkOf), where the run keeps them (captureReach). A checkout with uncommitted changes, whose code
// no commit names, reads none; an unreadable record reads as none, its cells judged by all they build.
func newCodeReach(ctx context.Context, root string) (*codeReach, error) {
	code := commandReach(ctx, root)
	kept, err := processlock.RepositoryTrunkOf(ctx, root)
	if err != nil || kept.Checkout() == "" {
		return code, err
	}
	if _, clean, err := gitauthority.CleanHead(ctx, root); err != nil || !clean {
		return code, err
	}
	code.kept = kept
	return code, nil
}

// cellReaches are the cells' reaches as the record holds them now (plan.CellReach), read again whenever it was written
// since, as a run's covered runs write it between one cell's credit and the next; none where no record is kept, and an
// error where one is kept and cannot be read.
func (code *codeReach) cellReaches() (map[string][]plan.TestReach, error) {
	if code.kept.Checkout() == "" {
		return nil, nil
	}
	stamp := ""
	info, kept, err := pathidentity.Present(processlock.TestReach.Path(code.kept))
	if err != nil {
		return nil, err
	}
	if kept {
		stamp = fmt.Sprint(info.Size(), info.ModTime().UnixNano())
	}
	if code.cells == nil || stamp != code.stamp {
		cells, err := plan.CellReach(code.kept)
		if err != nil {
			return nil, err
		}
		code.cells, code.stamp = cells, stamp
	}
	return code.cells, nil
}

// changed are the paths changed from base to the checkout's HEAD (changedTo).
func (code *codeReach) changed(base string) ([]string, error) { return code.changedTo(base, "HEAD") }

// changedTo are the paths changed from base to the commit at, a renamed file under both its names, listed once.
func (code *codeReach) changedTo(base, at string) ([]string, error) {
	if listed, read := code.listed[base+".."+at]; read {
		return listed, nil
	}
	listed, err := gitauthority.Query(code.ctx, code.root, "diff", "--name-only", "--no-renames", "-z", base, at)
	if err != nil {
		return nil, err
	}
	// A renamed file is listed under both its names (--no-renames): the name it leaves may be a source only the tree
	// before held.
	code.listed[base+".."+at] = strings.FieldsFunc(string(listed), func(separator rune) bool { return separator == 0 })
	return code.listed[base+".."+at], nil
}

// reach is the newest reach kept of cell where it says all a covered run of its command executed, of the build it runs
// now, on this machine, at the commit at (at any commit where at is empty); none for a go test, whose own tests no
// coverage of the module counts, and none otherwise.
func (code *codeReach) reach(cell ModelValidation, build []string, at string) (*plan.TestReach, error) {
	reaches, err := code.cellReaches()
	if err != nil {
		return nil, err
	}
	kept := reaches[cellIdentity(cell)]
	if len(kept) == 0 || slices.Contains(build, "-test") {
		return nil, nil
	}
	newest := kept[len(kept)-1]
	if newest.Spawns || len(newest.Executed) == 0 || newest.Commit == "" || at != "" && newest.Commit != at ||
		newest.Build != strings.Join(build, " ") || newest.Machine != code.machine() {
		return nil, nil
	}
	return &newest, nil
}

// moved says the paths changed from base to at move the code build's binary runs: a changed file its closure names
// (TouchesSurface), judged, where reach is a cell's reach at base, by what it executed (landing.ExecutionHolds). Changes
// that cannot be read move it.
func (code *codeReach) moved(build []string, at, base string, changed []string, reach *plan.TestReach) (bool, error) {
	// Nothing changed moves nothing, and its closure need not be listed: a cell's reach read at the commit it was kept
	// at, as the next run at that commit reads it (captureCell).
	if len(changed) == 0 {
		return false, nil
	}
	named := strings.Join(build, " ")
	closure, listed := code.closures[named]
	if !listed {
		var err error
		if closure, err = scorecard.CommandClosure(code.ctx, code.root, build...); err != nil {
			return false, err
		}
		code.closures[named] = closure
	}
	built := func(file string) bool { return scorecard.TouchesSurface(code.root, file, closure) }
	if !slices.ContainsFunc(changed, built) || reach == nil {
		return slices.ContainsFunc(changed, built), nil
	}
	holds, paths, err := code.executionAt(at, base, *reach)
	surface := func(file string) bool { return scorecard.TouchesSurface(code.root, file, nil) }
	return err != nil || !holds || slices.ContainsFunc(paths, built) || slices.ContainsFunc(changed, surface), nil
}

// executed names what cell's command runs by the commit a covered run of it said all it executed at, where nothing that
// run executed has changed in the code since (moved); none where no such reach is kept, and the cell's code is named by
// its whole build (cellCode).
func (code *codeReach) executed(cell ModelValidation, build []string, inputs string) (string, error) {
	reach, err := code.reach(cell, build, "")
	if err != nil || reach == nil || inputs == "" || reach.Inputs != inputs {
		return "", err
	}
	// A commit whose changes to HEAD cannot be listed moves it.
	changed, err := code.changed(reach.Commit)
	moved := err != nil
	if !moved {
		if moved, err = code.moved(build, "HEAD", reach.Commit, changed, reach); err != nil {
			return "", err
		}
	}
	if moved {
		return "", nil
	}
	return executedAt + reach.Commit, nil
}

// readBy says file is one of reads, the paths a command reads, or stands under one read whole: a file deleted from a
// tree a command reads is a change to what it reads.
func readBy(reads []string, file string) bool {
	for _, read := range reads {
		if file == read || strings.HasPrefix(file, strings.TrimSuffix(read, "/")+"/") {
			return true
		}
	}
	return false
}
