package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"unicode"

	"overgo/internal/landing"
	"overgo/internal/plan"
)

// listedTest says a line go test -list prints names a test, an example or a fuzz target, which -run selects: one word,
// where the line it ends with names the package and its time.
func listedTest(line string) bool {
	name := strings.TrimSpace(line)
	return name != "" && !strings.ContainsFunc(name, unicode.IsSpace) &&
		(strings.HasPrefix(name, "Test") || strings.HasPrefix(name, "Example") || strings.HasPrefix(name, "Fuzz"))
}

// laneStep is one go test run of a lane: its arguments, the place among the lane's packages of the package it runs,
// and the one test it runs, none where it runs its package whole.
type laneStep struct {
	arguments []string
	pkg       int
	test      string
}

// testSteps are the steps a lane run package by package takes (lanes-yield): each package's tests one at a time, the
// package's arguments with -run naming one test, as go test -list lists them with the lane's flags, tags and
// environment, so the card and the test turn pass to a waiting commit or probe between tests; in the run at
// c79cfc121 one package held them 1 h 26 min. A test current says is current is left out (lanes-record), and current
// is nil where every test runs. A package that cannot be listed, or lists no test, runs whole, its run saying what
// failed, except in a lane that names its tests (its -run, laneTestPrefix), where a package with none of them, as
// cmd/server in the model-journey lane, takes no step. The steps run in the lane's own order, and left is how many tests of each package, by its place, were left
// out, each a pass the package holds (laneVerdict).
func testSteps(ctx context.Context, root string, packages [][]string, environment []string, current func(pkg, test string) bool) (steps []laneStep, left map[int]int, inventory []plan.LaneTestEntry) {
	left = map[int]int{}
	for pkg, arguments := range packages {
		pkgPath := arguments[len(arguments)-1]
		names, err := listedTests(ctx, root, arguments, environment)
		if err == nil && len(names) == 0 && laneTestPrefix(arguments) != "" {
			continue
		}
		if err != nil || len(names) == 0 {
			steps = append(steps, laneStep{arguments: arguments, pkg: pkg})
			continue
		}
		for _, name := range names {
			inventory = append(inventory, plan.LaneTestEntry{Package: pkgPath, Name: name})
			if current != nil && current(pkgPath, name) {
				left[pkg]++
				continue
			}
			steps = append(steps, laneStep{arguments: oneTest(arguments, name), pkg: pkg, test: name})
		}
	}
	return steps, left, inventory
}

// listedTests are the tests, examples and fuzz targets a package step runs, its arguments the go command's with the
// package last: of a step built with tags or naming its tests by prefix, those landing.LaneTests reads from its test
// files (the gate's own list), and of one with neither, those go test lists.
func listedTests(ctx context.Context, root string, arguments, environment []string) ([]string, error) {
	pkg := len(arguments) - 1
	tags, prefix := laneFlag(arguments, "-tags"), laneTestPrefix(arguments)
	if tags != "" || prefix != "" {
		return landing.LaneTests(root, arguments[pkg], strings.Split(tags, ","), prefix)
	}
	var listed bytes.Buffer
	listing := slices.Concat(arguments[:pkg], []string{"-list", "."}, arguments[pkg:])
	if err := runCell(ctx, &listed, root, "go", listing, environment...); err != nil {
		return nil, err
	}
	var names []string
	for line := range strings.Lines(listed.String()) {
		if listedTest(line) {
			names = append(names, strings.TrimSpace(line))
		}
	}
	return names, nil
}

// laneFlag is the value a package step's arguments give flag, before the package; empty where they give none.
func laneFlag(arguments []string, flag string) string {
	at := slices.Index(arguments[:len(arguments)-1], flag)
	if at < 0 || at+2 > len(arguments)-1 {
		return ""
	}
	return arguments[at+1]
}

// laneTestPrefix is the name a lane's tests begin with where its -run names them so, ^ and a name (the model-journey
// lane's ^TestModelJourney); empty where it names none.
func laneTestPrefix(arguments []string) string {
	prefix, anchored := strings.CutPrefix(laneFlag(arguments, "-run"), "^")
	if !anchored || prefix == "" || strings.ContainsFunc(prefix, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_' }) {
		return ""
	}
	return prefix
}

// oneTest is a package step's arguments running only the test named, in place of the lane's own -run.
func oneTest(arguments []string, name string) []string {
	pkg := len(arguments) - 1
	if at := slices.Index(arguments[:pkg], "-run"); at >= 0 && at+1 < pkg {
		step := slices.Clone(arguments)
		step[at+1] = "^" + name + "$"
		return step
	}
	return slices.Concat(arguments[:pkg], []string{"-run", "^" + name + "$"}, arguments[pkg:])
}

// laneVerdict judges a lane's steps, each step's verdict as acquire gave it, as the lane's packages were judged run
// whole (lanes-verdict): a package passes when a step of it passed and none failed, is inapplicable when declared
// exclusions alone answered, and fails when a step failed; a pass in one package lends another nothing. The lane fails
// when a package failed, its error then wrapping no errInapplicable, so a failure is never reported as inapplicable;
// else it passes when a package passed, and is inapplicable when none did and a package was. Judged test by test, a package whose one test declared itself
// inapplicable had been an inapplicable lane, and one with a failure beside such a test an inapplicable lane too. A
// package a test of which was left out as current (testSteps' left) holds that pass: left out, a package's passes had
// left its optional probes, which declare themselves inapplicable, to answer for it, and the lane, inapplicable, ended
// the measurement before its cells (SQA-523).
func laneVerdict(steps []laneStep, verdicts []error, left map[int]int) error {
	var failed, declared, halted []error
	answered := false
	packages := 0
	for _, step := range steps {
		packages = max(packages, step.pkg+1)
	}
	// A package whose tests were all left out as current took no step, and its place may lie past every step's
	// (SQA-676: the deferred cuda lane's packages after ./internal/adaptiveparity were all current, and the lane read as
	// inapplicable).
	for pkg := range left {
		packages = max(packages, pkg+1)
	}
	for pkg := range packages {
		passed, broke, excluded, yielded := left[pkg] > 0, []error(nil), []error(nil), []error(nil)
		for index, step := range steps {
			switch verdict := verdicts[index]; {
			case step.pkg != pkg:
			case verdict == nil:
				passed = true
			case errors.Is(verdict, errInapplicable):
				excluded = append(excluded, verdict)
			case unfinished(verdict):
				yielded = append(yielded, verdict)
			default:
				broke = append(broke, verdict)
			}
		}
		answered = answered || passed
		switch {
		case len(broke) > 0:
			failed = append(failed, broke...)
		case len(yielded) > 0:
			// A package the run yielded before it finished neither passed nor failed (lanes-first/yield).
			halted = append(halted, yielded[0])
		case !passed:
			declared = append(declared, excluded...)
		}
	}
	if len(failed) > 0 {
		return errors.Join(failed...)
	}
	if len(halted) > 0 {
		return halted[0]
	}
	// A package whose tests all declared themselves inapplicable here lends the lane nothing and takes nothing from it:
	// the lane passes on the packages that passed or were current, and is inapplicable only where none did, as where the
	// card its tests need is absent (SQA-673: ./internal/adaptiveparity, whose tagged tests apply only on Windows, made
	// Linux's cuda lane inapplicable once the lanes listed tagged tests alone).
	if answered {
		return nil
	}
	return errors.Join(declared...)
}

// packageFinishes settles each package of a lane run package by package (an index into its Each) the moment it
// finishes without a failure or a yield (finish): a package whose tests were all left out as passes still current at
// once, and any other when its last step ends having passed or declared itself inapplicable, before the next step
// waits on a turn, so a landing that reads what is owed while the run waits sees it settled (SQA-657: the run kept
// them only when the whole lane run returned, after the landing had read).
type packageFinishes struct {
	remaining map[int]int
	broken    map[int]bool
	finish    func(pkg int)
}

// newPackageFinishes counts each package's steps and settles at once each package left wholly current.
func newPackageFinishes(steps []laneStep, left map[int]int, finish func(pkg int)) *packageFinishes {
	finishes := &packageFinishes{remaining: map[int]int{}, broken: map[int]bool{}, finish: finish}
	for _, step := range steps {
		finishes.remaining[step.pkg]++
	}
	for _, pkg := range slices.Sorted(maps.Keys(left)) {
		if left[pkg] > 0 && finishes.remaining[pkg] == 0 {
			finish(pkg)
		}
	}
	return finishes
}

// ended takes a step of pkg that ended with verdict, settling pkg when it was its last and none of its steps failed or
// yielded.
func (finishes *packageFinishes) ended(pkg int, verdict error) {
	if verdict != nil && !errors.Is(verdict, errInapplicable) {
		finishes.broken[pkg] = true
	}
	if finishes.remaining[pkg]--; finishes.remaining[pkg] == 0 && !finishes.broken[pkg] {
		finishes.finish(pkg)
	}
}

// errYielded is the verdict of a step a run of the lanes did not run because it yielded to a newer commit due
// (lanes-first/yield): its package neither passes nor fails, and the lane is not passed.
var errYielded = errors.New("yielded to the newer commit due")

// errNoEvents is the verdict of a step whose go test reported no package and no test: the go command failed before
// any test ran (its work folder gone, SQA-647), so the run, not a test, failed; no test is failed for it, the lane is
// unfinished as a yielded one is, and its commit stays due.
var errNoEvents = errors.New("go test reported no package and no test")

// unfinished is whether verdict leaves its step neither passed nor failed: yielded, or a go test that reported nothing.
func unfinished(verdict error) bool {
	return errors.Is(verdict, errYielded) || errors.Is(verdict, errNoEvents)
}

// errNotRun is the verdict of a lane's step before it runs, which a step that never ran keeps: it lends its package no
// pass.
func errNotRun(step laneStep) error {
	return fmt.Errorf("go %s did not run", strings.Join(step.arguments, " "))
}
