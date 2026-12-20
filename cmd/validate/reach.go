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
	reach, err := reachedCells(ctx, root, store, compared, registered)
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
	plan = plan.Chosen(reach.chosen, compared)
	// The cells of the run that only their reach leaves unmeasured, which a cycle's cells phase counts on it (executeMeasured).
	for _, sel := range run {
		same := func(other Selected) bool {
			return cellIdentity(other.ModelValidation) == cellIdentity(sel.ModelValidation)
		}
		if reach.stood[cellKey(sel.ModelValidation)] && !slices.ContainsFunc(plan.Run, same) {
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
// be read, or runs no Go build of this checkout, is reached: what would move it is unknown. Without a record, or with
// one read under another driver or device library than this machine has now (SQA-932), every cell is reached.
func reachedCells(ctx context.Context, root, storeRoot string, compared *scorecard.Record, registered []ModelValidation) (cellReach, error) {
	if compared == nil || compared.Commit == "" || compared.MachineIdentity != plan.MachineIdentity() {
		return cellReach{every: true}, nil
	}
	code, err := newCodeReach(ctx, root)
	if err != nil {
		return cellReach{}, err
	}
	changed, err := code.changed(compared.Commit)
	if err != nil {
		return cellReach{}, err
	}
	// A checkout whose commands cannot be listed chooses no cells: its run stops on the refusal, and carries none
	// unchosen.
	reach := cellReach{why: map[string]string{}, stood: map[string]bool{}}
	for _, cell := range registered {
		if cell.Withheld != "" {
			continue
		}
		why, byReach, err := reaches(code, compared, storeRoot, cell, changed)
		if err != nil {
			return cellReach{}, err
		}
		if why != "" {
			reach.why[cellKey(cell)] = why
		}
		if byReach {
			reach.stood[cellKey(cell)] = true
		}
	}
	return reach, nil
}

// cellReach is what reachedCells says of the registered cells against a record: why, by its key (cellKey), each cell a
// change since the record's commit can move, and stood, the keys of the cells a change to their whole build would have
// moved and what a covered run of them executed leaves standing, the measurements their reaches spare. With no record
// every cell is reached.
type cellReach struct {
	every bool
	why   map[string]string
	stood map[string]bool
}

// chosen says the cell is reached. A cell binding could not judge has no key (cellKey), and runs whatever a run of it
// found before.
func (reach cellReach) chosen(cell ModelValidation) bool {
	return reach.every || cell.Withheld != "" || reach.why[cellKey(cell)] != ""
}

// reaches says why one of the files changed since the commit base moves cell (reachedCells), nothing where none does,
// and, of a cell none moves, whether only what a covered run of it executed says so (stood): its whole build has
// changed. A cell judged by its whole build because no covered run of it at the record's commit says all it executed
// under the inputs it has now is said to be: its reach is not known, so it is widened.
func reaches(code *codeReach, compared *scorecard.Record, storeRoot string, cell ModelValidation, changed []string) (why string, stood bool, err error) {
	args, digest, err := boundCommand(cell, storeRoot)
	build := commandBuild(args)
	// What would move a command that cannot be formed, or builds nothing of this checkout, is unknown: the cell is
	// chosen, and its run refuses by name a command it cannot form (preflightCells).
	switch kept, bound := compared.Commands[cellKey(cell)]; {
	case err != nil:
		return "its command cannot be formed: " + err.Error(), false, nil
	case build == nil:
		return "its command builds nothing of this checkout, so what moves it is not known", false, nil
	case !bound:
		return "the record names no command of the cell as it is registered now", false, nil
	case kept != digest:
		return "its command is not the one the record names", false, nil
	}
	return code.reaches(cell, args, digest, compared.Commit, changed)
}

// reaches says why one of the files changed since the commit base moves what cell's command, given args and bound as
// digest, reads of the checkout or runs, and whether what a covered run of it executed alone leaves it standing (stood).
func (code *codeReach) reaches(cell ModelValidation, args []string, digest, base string, changed []string) (why string, stood bool, err error) {
	if why, err := code.readsChanged(cell, args, changed); err != nil || why != "" {
		return why, false, err
	}
	build := commandBuild(args)
	reach, err := code.reach(cell, build, base)
	if err != nil {
		return "", false, err
	}
	if reach != nil {
		inputs, err := reachInputs(code.root, cell, args, digest, map[string]string{})
		if err != nil {
			return "", false, err
		}
		if reach.Inputs != inputs {
			reach = nil
		}
	}
	why, err = code.movedBy(build, "HEAD", base, changed, reach)
	if err != nil || reach == nil {
		if why != "" {
			why += "; no covered run of the cell at the record's commit says what it executed, so it is judged by all its command builds"
		}
		return why, false, err
	}
	if why != "" {
		return why, false, nil
	}
	stood, err = code.moved(build, "HEAD", base, changed, nil)
	return "", stood, err
}

// readsChanged names the first of the files changed that cell's command, given args, reads of the checkout
// (commandReads), nothing where it reads none.
func (code *codeReach) readsChanged(cell ModelValidation, args, changed []string) (string, error) {
	reads, err := commandReads(code.root, cell, args)
	if err != nil {
		return "", fmt.Errorf("the files %s %s reads: %w", cell.Model, cell.Validation, err)
	}
	if at := slices.IndexFunc(changed, func(file string) bool { return readBy(reads, file) }); at >= 0 {
		return changed[at] + ", which its command reads, changed", nil
	}
	return "", nil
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

// uncommitted are the paths the checkout holds otherwise than its HEAD, a renamed file under both its names, and those it
// holds that git neither tracks nor ignores.
func (code *codeReach) uncommitted() ([]string, error) {
	var paths []string
	for _, listing := range [][]string{{"diff", "--name-only", "--no-renames", "-z", "HEAD"}, {"ls-files", "--others", "--exclude-standard", "--full-name", "-z"}} {
		listed, err := gitauthority.Query(code.ctx, code.root, listing...)
		if err != nil {
			return nil, err
		}
		paths = append(paths, strings.FieldsFunc(string(listed), func(separator rune) bool { return separator == 0 })...)
	}
	return paths, nil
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
	why, err := code.movedBy(build, at, base, changed, reach)
	return why != "", err
}

// movedBy says what of the paths changed from base to at moves the code build's binary runs (moved), nothing where
// nothing does.
func (code *codeReach) movedBy(build []string, at, base string, changed []string, reach *plan.TestReach) (string, error) {
	// Nothing changed moves nothing, and its closure need not be listed: a cell's reach read at the commit it was kept
	// at, as the next run at that commit reads it (captureCell).
	if len(changed) == 0 {
		return "", nil
	}
	named := strings.Join(build, " ")
	closure, listed := code.closures[named]
	if !listed {
		var err error
		if closure, err = scorecard.CommandClosure(code.ctx, code.root, build...); err != nil {
			return "", err
		}
		code.closures[named] = closure
	}
	built := func(file string) bool { return scorecard.TouchesSurface(code.root, file, closure) }
	first := slices.IndexFunc(changed, built)
	if first < 0 {
		return "", nil
	}
	if reach == nil {
		return changed[first] + ", which its command builds, changed", nil
	}
	holds, paths, err := code.executionAt(at, base, *reach)
	surface := func(file string) bool { return scorecard.TouchesSurface(code.root, file, nil) }
	switch {
	case err != nil:
		return "what changed in the code its covered run executed cannot be read: " + err.Error(), nil
	case !holds:
		return "code its covered run executed changed", nil
	}
	if shared := slices.IndexFunc(changed, surface); shared >= 0 {
		return changed[shared] + ", which every command's computation reads, changed", nil
	}
	if level := slices.IndexFunc(paths, built); level >= 0 {
		return paths[level] + ", which changes a package its command builds at the package's level, changed", nil
	}
	return "", nil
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
