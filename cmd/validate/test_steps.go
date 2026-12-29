package main

import (
	"errors"
	"fmt"
	"strings"

	"overgo/internal/landing"
	"overgo/internal/testevidence"
)

// laneStep is one go test run of a lane: its arguments, the package it runs and its place among the lane's packages,
// the one test it runs, none where it runs its package whole, why it is due and whether package reach judged it.
type laneStep struct {
	arguments  []string
	path       string
	pkg        int
	test       string
	due        string
	missedCase string
	overlap    bool
	fallback   landing.ReachFallback
	// unlisted is why the package's tests could not be listed, so the step runs it whole.
	unlisted error
}

func dueReason(standing landing.Standing) string {
	why := standing.Due
	if why == "" {
		why = "unknown"
	}
	if standing.Fallback != "" && !strings.Contains(why, string(standing.Fallback)) {
		why += " (package fallback because " + string(standing.Fallback) + ")"
	}
	if standing.Failed {
		why += " after a previous failure"
	}
	return why
}

// testSteps are the steps a lane takes (lanes-yield): each of its packages' tests one at a time, as the lane lists and
// runs them (landing.CycleLane's Tests and Run, the gate's list), so the card's turn is given up between tests; in the
// run at c79cfc121 one package held it 1 h 26 min. A test whose last result
// standing says still holds is left out (lanes-record), and standing is nil where every test runs: a pass that holds
// is a pass the package holds, counted in left by the package's place, and a failure that holds fails again at the
// inputs it failed at, named in failing (no-rerun-at-same-inputs: a test that failed was run again by every re-test,
// at the inputs it failed at). A package whose tests cannot be read runs whole, its run saying what failed; one that
// holds none of the lane's tests, as cmd/server in the model-journey lane, takes no step. The steps run in the lane's
// own order (laneVerdict).
func testSteps(root string, lane landing.CycleLane, standing func(pkg, test string) landing.Standing) (steps []laneStep, left map[int]int, failing map[int][]string) {
	left, failing = map[int]int{}, map[int][]string{}
	for index, pkg := range lane.Packages {
		names, err := lane.Tests(root, pkg)
		if err != nil {
			steps = append(steps, laneStep{arguments: lane.Run(pkg, ""), path: pkg, pkg: index, due: "unknown, package tests unlisted", unlisted: err})
			continue
		}
		for _, name := range names {
			stands := landing.Standing{Due: "full lane requested"}
			if standing != nil {
				stands = standing(pkg, name)
			}
			switch {
			case stands.Holds && stands.Failed:
				failing[index] = append(failing[index], testKey(pkg, name))
			case stands.Holds:
				left[index]++
			default:
				steps = append(steps, laneStep{arguments: lane.Run(pkg, name), path: pkg, pkg: index, test: name, due: dueReason(stands), fallback: stands.Fallback, missedCase: stands.MissedCase, overlap: stands.Overlap})
			}
		}
	}
	return steps, left, failing
}

// laneVerdict judges a lane's steps, each step's verdict as acquire gave it, as the lane's packages were judged run
// whole (lanes-verdict): a package passes when a step of it passed and none failed, is inapplicable when declared
// exclusions alone answered, and fails when a step failed or a test of it left out fails still (failing); a pass in one package lends another nothing. The lane fails
// when a package failed, its error then wrapping no testevidence.ErrInapplicable, so a failure is never reported as inapplicable;
// else it passes when a package passed, and is inapplicable when none did and a package was. Judged test by test, a package whose one test declared itself
// inapplicable had been an inapplicable lane, and one with a failure beside such a test an inapplicable lane too. A
// package a test of which was left out as current (testSteps' left) holds that pass: left out, a package's passes had
// left its optional probes, which declare themselves inapplicable, to answer for it, and the lane, inapplicable, ended
// the measurement before its cells (SQA-523).
func laneVerdict(steps []laneStep, verdicts []error, left map[int]int, failing map[int][]string) error {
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
	for pkg := range failing {
		packages = max(packages, pkg+1)
	}
	for pkg := range packages {
		passed, broke, excluded, yielded := left[pkg] > 0, []error(nil), []error(nil), []error(nil)
		if len(failing[pkg]) > 0 {
			broke = append(broke, fmt.Errorf("%s %w", strings.Join(failing[pkg], ", "), errStandingFailure))
		}
		for index, step := range steps {
			switch verdict := verdicts[index]; {
			case step.pkg != pkg:
			case verdict == nil:
				passed = true
			case errors.Is(verdict, testevidence.ErrInapplicable):
				excluded = append(excluded, verdict)
			case unfinished(verdict):
				yielded = append(yielded, verdict)
			case errors.Is(verdict, errStoppedAfterFailure):
				// A step the lane did not run after its first failure lends its package nothing, neither a pass nor a
				// failure: the failure that stopped it is the lane's verdict, named alone (SQA-747).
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

// errStandingFailure is the verdict of a test left out whose failure still holds: nothing it ran or read changed since
// it failed, so it would fail again, and the trunk stays red until a change reaches it.
var errStandingFailure = errors.New(landing.StandingFailure)

// errYielded is the verdict of a step a run of the lanes passed over because a newer commit due reaches its test, or
// cannot be read (lanes-first/yield): its package neither passes nor fails, the lane is not passed, and the steps
// after it run.
var errYielded = errors.New("yielded to the newer commit due")

// errNoEvents is the verdict of a step whose go test reported no package and no test: the go command failed before
// any test ran (its work folder gone, SQA-647), so the run, not a test, failed; no test is failed for it, the lane is
// unfinished as a yielded one is, and its commit stays due.
var errNoEvents = errors.New("go test reported no package and no test")

// errStoppedAfterFailure is the verdict of a step a lane did not run because a test before it failed (SQA-618): the
// lane fails on that test alone, and the step neither passes nor fails its package (SQA-747: as errNotRun, every test
// after the cuda lane's one failure at a03e880db3a7 was joined to its verdict as a failure of its own). It leaves its
// lane finished, unlike unfinished's: a lane that failed is failed, never yielded.
var errStoppedAfterFailure = errors.New("not run: a sibling test failed")

// errInterrupted is the verdict of work the run's own stop ended, a signal (processcontrol.SignalError) or a cancellation
// of its context (interrupted): it neither passes nor fails, keeps no result and no reach, takes no credit, and stays
// due, its lane unfinished as a yielded one is (SQA-801: SIGTERM to the re-test at 11:48:32 on 2026-12-12 kept a test
// and its lane failed, wiped the test's reach and turned the trunk red).
var errInterrupted = errors.New("interrupted by the run's stop before its verdict")

// unfinished is whether verdict leaves its step neither passed nor failed: yielded, a go test that reported nothing, or
// interrupted by the run's stop.
func unfinished(verdict error) bool {
	return errors.Is(verdict, errYielded) || errors.Is(verdict, errNoEvents) || errors.Is(verdict, errInterrupted)
}

// errNotRun is the verdict of a lane's step before it runs, which a step whose turn was never taken keeps (runSteps
// goes on past a turn refused): it lends its package no pass, and fails it. A step the run passes over takes errYielded
// instead, and a step the lane ends before takes why it ended: the run's stop, a go test that reported nothing, or
// stopped after a failure.
func errNotRun(step laneStep) error {
	return fmt.Errorf("go %s did not run", strings.Join(step.arguments, " "))
}
