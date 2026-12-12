package main

import (
	"context"
	"fmt"
	"path"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/scorecard"
)

// validateDirectory holds the code that builds every cell's command, its arguments and its environment (cellCommand).
// No record keeps the command a reading was taken by, so a change there may have changed any cell's, and reaches all.
const validateDirectory = "cmd/validate"

// reachedCells says which cells, of those registered, a change since the commit the scorecard record compared measured
// can move. A cell is moved by a changed file its command's binary is built from (scorecard.CommandClosure over
// commandBuild, the build its credit holds by: every package it links, what they embed, and for go test the tests
// compiled in), by one its command reads of the checkout (commandReads), by the kernels and the module's requirements
// (scorecard.TouchesSurface), and by the code that builds its command (validateDirectory). Each is read from the command
// the cell runs, never from a table by task: one package a task and five command directories without their imports had
// left out what cmd/evaluate and cmd/recipe import beside the task's own package, so an edit to the evaluation, the
// serving attempt or the capability runtime reached no cell that runs it, and its row was published unchosen with the
// reading it had (SQA-780). A cell whose command cannot be read, or runs no Go build of this checkout, is reached: what
// would move it is unknown. Without a record every cell is reached.
func reachedCells(ctx context.Context, root, storeRoot string, compared *scorecard.Record, registered []ModelValidation) (func(ModelValidation) bool, error) {
	if compared == nil || compared.Commit == "" {
		return func(ModelValidation) bool { return true }, nil
	}
	listed, err := gitauthority.Query(ctx, root, "diff", "--name-only", "--no-renames", "-z", compared.Commit, "HEAD")
	if err != nil {
		return nil, err
	}
	// A renamed file is listed under both its names (--no-renames): the name it leaves may be a source only the tree
	// before held.
	changed := strings.FieldsFunc(string(listed), func(separator rune) bool { return separator == 0 })
	// Each build's closure is listed once. A checkout whose commands cannot be listed chooses no cells: its run stops
	// on the refusal, and carries none unchosen.
	closures := map[string]map[string]bool{}
	reached := map[string]bool{}
	for _, cell := range registered {
		if cell.Withheld != "" {
			continue
		}
		moved, err := reaches(ctx, root, storeRoot, cell, changed, closures)
		if err != nil {
			return nil, err
		}
		if moved {
			reached[cellKey(cell)] = true
		}
	}
	// A cell binding could not judge has no key (cellKey), and runs whatever a run of it found before.
	return func(cell ModelValidation) bool { return cell.Withheld != "" || reached[cellKey(cell)] }, nil
}

// reaches says one of the changed files moves cell (reachedCells), reading the closure of its command's build from
// closures, and listing it there where no cell before it ran that build.
func reaches(ctx context.Context, root, storeRoot string, cell ModelValidation, changed []string, closures map[string]map[string]bool) (bool, error) {
	_, args, _, err := cellCommand(cell, storeRoot)
	build := commandBuild(args)
	if err != nil || build == nil {
		// What would move a command that cannot be formed, or builds nothing of this checkout, is unknown: the cell
		// is chosen, and its run refuses by name a command it cannot form (preflightCells).
		return true, nil
	}
	named := strings.Join(build, " ")
	closure, listed := closures[named]
	if !listed {
		if closure, err = scorecard.CommandClosure(ctx, root, build...); err != nil {
			return false, err
		}
		closures[named] = closure
	}
	reads, err := commandReads(root, cell, args)
	if err != nil {
		return false, fmt.Errorf("the files %s %s reads: %w", cell.Model, cell.Validation, err)
	}
	for _, file := range changed {
		if scorecard.TouchesSurface(root, file, closure) || buildsCommands(file) || readBy(reads, file) {
			return true, nil
		}
	}
	return false, nil
}

// buildsCommands says file is code of the package that builds cells' commands, compiled into validate: any file of its
// directory but a test (gosource.Unlisted), its Go, its assembly were it to hold any, and what it embeds.
func buildsCommands(file string) bool {
	return path.Dir(file) == validateDirectory && gosource.Unlisted(file)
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
