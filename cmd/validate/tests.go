package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/landing"
	"overgo/internal/processcontrol"
	"overgo/internal/testevidence"
)

// testRunner runs go test with args, package patterns after any flags, and reads its events.
type testRunner func(args []string) (testevidence.GoTestReport, error)

// runTests is validate -tests: the repository's hermetic test lane, the one
// continuous integration runs, with no -short: a lane, not a setting, places
// a slow test. It makes incomplete evidence explicit: a failed or unfinished
// test, or a skip no inapplicable classification owns, refuses the run, and
// classified skips stay visible without being credited. Over the whole tree
// (./..., the default) it runs root's whole-tree tests too, found as the
// invariants stage finds them (landing.WholeTreeRun): ./... builds none of
// them, and CI had vetted them alone (SQA-729).
func runTests(root string, packages []string, output io.Writer, runner testRunner) error {
	if len(packages) == 0 {
		packages = []string{"./..."}
	}
	for _, pkg := range packages {
		if strings.TrimSpace(pkg) == "" || strings.HasPrefix(pkg, "-") {
			return fmt.Errorf("validate -tests: package arguments only; got %q", pkg)
		}
	}
	runs := [][]string{packages}
	if slices.Contains(packages, "./...") {
		whole, err := landing.WholeTreeRun(root)
		if err != nil {
			return fmt.Errorf("validate -tests: finding the whole-tree tests: %w", err)
		}
		if whole != nil {
			runs = append(runs, whole)
		}
	}
	var refused error
	for _, args := range runs {
		refused = errors.Join(refused, checkTests(args, output, runner))
	}
	return refused
}

// checkTests runs one go test of runTests and requires its evidence complete.
func checkTests(args []string, output io.Writer, runner testRunner) error {
	report, runErr := runner(args)
	evidenceErr := testevidence.RequireComplete(report)
	if evidenceErr == nil && report.PassedPackages+report.NoTestPackages == 0 {
		evidenceErr = errors.New("no completed test packages")
	}
	if runErr != nil || evidenceErr != nil {
		if runErr != nil {
			fmt.Fprintf(output, "validate -tests: go test failed: %v\n", runErr)
		}
		if evidenceErr != nil {
			fmt.Fprintf(output, "validate -tests: evidence rejected: %v\n", evidenceErr)
		}
		for _, failed := range report.Failed {
			fmt.Fprintf(output, "validate -tests: failed: %s\n", failed)
		}
		for _, unfinished := range report.Unfinished {
			fmt.Fprintf(output, "validate -tests: unfinished: %s\n", unfinished)
		}
		for _, diagnostic := range report.Diagnostics {
			fmt.Fprintf(output, "validate -tests: diagnostic: %s\n", diagnostic)
		}
		for _, skipped := range report.Skipped {
			fmt.Fprintf(output, "validate -tests: unclassified skip: %s\n", skipped)
		}
		return fmt.Errorf("validate -tests: the test evidence of go test %s is incomplete", strings.Join(args, " "))
	}
	_, err := fmt.Fprintf(output,
		"validate -tests: PASS packages=%d tests=%d classified_skips=%d no_test_packages=%d of go test %s (skips are visible, not credited)\n",
		report.PassedPackages, report.PassedTests, len(report.ClassifiedSkipped), report.NoTestPackages, strings.Join(args, " "),
	)
	return err
}

// runGoTest runs go test with args in directory, the working directory where it is empty, and reads its events.
func runGoTest(ctx context.Context, directory string, args []string) (testevidence.GoTestReport, error) {
	args = append([]string{"test", "-json", "-count=1"}, args...)
	return testevidence.RunGoTestCommand(ctx, processcontrol.Command{Path: "go", Args: args, Dir: directory}, testevidence.GoTestOptions{DiagnosticBytes: clioptions.DiagnosticTailBytes})
}
