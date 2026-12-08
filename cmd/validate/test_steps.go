package main

import (
	"errors"
	"fmt"
	"strings"

	"overgo/internal/landing"
	"overgo/internal/testevidence"
)

// laneStep is one go test run of a lane: its arguments, the package it runs and its place among the lane's packages,
// and the one test it runs, none where it runs its package whole.
type laneStep struct {
	arguments []string
	path      string
	pkg       int
	test      string
}

// testSteps are the steps a lane takes (lanes-yield): each of its packages' tests one at a time, as the lane lists and
// runs them (landing.CycleLane's Tests and Run, the gate's list), so the card and the test turn pass to a waiting
// commit or probe between tests; in the run at c79cfc121 one package held them 1 h 26 min. A test current says is
// current is left out (lanes-record), and current is nil where every test runs. A package whose tests cannot be read
// runs whole, its run saying what failed; one that holds none of the lane's tests, as cmd/server in the model-journey
// lane, takes no step. The steps run in the lane's own order, and left is how many tests of each package, by its
// place, were left out, each a pass the package holds (laneVerdict).
func testSteps(root string, lane landing.CycleLane, current func(pkg, test string) bool) (steps []laneStep, left map[int]int) {
	left = map[int]int{}
	for index, pkg := range lane.Packages {
		names, err := lane.Tests(root, pkg)
		if err != nil {
			steps = append(steps, laneStep{arguments: lane.Run(pkg, ""), path: pkg, pkg: index})
			continue
		}
		for _, name := range names {
			if current != nil && current(pkg, name) {
				left[index]++
				continue
			}
			steps = append(steps, laneStep{arguments: lane.Run(pkg, name), path: pkg, pkg: index, test: name})
		}
	}
	return steps, left
}

// laneVerdict judges a lane's steps, each step's verdict as acquire gave it, as the lane's packages were judged run
// whole (lanes-verdict): a package passes when a step of it passed and none failed, is inapplicable when declared
// exclusions alone answered, and fails when a step failed; a pass in one package lends another nothing. The lane fails
// when a package failed, its error then wrapping no testevidence.ErrInapplicable, so a failure is never reported as inapplicable;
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
			case errors.Is(verdict, testevidence.ErrInapplicable):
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
