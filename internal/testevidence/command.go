package testevidence

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"time"

	"overgo/internal/processcontrol"
)

// GoTestOptions binds evidence, diagnostics and progress. No clock ends a run: the process's end, or its caller's
// cancellation, does (no-clocks/own-budgets).
type GoTestOptions struct {
	Short           bool
	DiagnosticBytes int
	Observe         func(string, bool) error
	// Progress receives each package's terminal event as the stream reports
	// it, in stream order, before the report is complete.
	Progress func(PackageProgress)
	// Tests receives each top-level test's start and end as the stream reports them, in stream order.
	Tests func(TestProgress)
	// Output receives each piece of output go test attributes to a top-level test, its subtests' included, as the
	// stream reports it, in stream order: Package, Test and Output, with the action "output".
	Output func(TestProgress)
}

// PackageProgress is one package's terminal event: the action go test
// reported (pass, fail or skip) and the elapsed time it measured.
type PackageProgress struct {
	Package string
	Action  string
	Elapsed time.Duration
}

// TestProgress is a top-level test's lifecycle event: run when it starts, and the action that ended it (pass, fail
// or skip) with the elapsed time go test measured. A failed test carries the tail of its output and its subtests',
// up to GoTestOptions.DiagnosticBytes, so its failure is read as it fails, not when the whole command ends.
type TestProgress struct {
	Package, Test, Action string
	Elapsed               time.Duration
	Output                string
}

// String is the progress as a log line says it: run and the test as it starts, and how it ended with its time.
func (progress TestProgress) String() string {
	if progress.Action == "run" {
		return "run " + progress.Package + " " + progress.Test
	}
	return fmt.Sprintf("%s %s %s (%.1fs)", progress.Action, progress.Package, progress.Test, progress.Elapsed.Seconds())
}

// testProgressObserver sends each top-level test's start and end to options.Tests, keeping the newest
// options.DiagnosticBytes of each running test's output for its failure, and each piece of that output to
// options.Output.
func testProgressObserver(options GoTestOptions) func(goTestEvent) {
	tests, output, tail := options.Tests, options.Output, options.DiagnosticBytes
	if tests == nil && output == nil {
		return func(goTestEvent) {}
	}
	outputs := map[string][]byte{}
	return func(event goTestEvent) {
		top, _, _ := strings.Cut(event.Test, "/")
		key := event.Package + " " + top
		if top != "" && event.Action == "output" && output != nil {
			output(TestProgress{Package: event.Package, Test: top, Action: event.Action, Output: event.Output})
		}
		if tests == nil {
			return
		}
		if top != "" && event.Action == "output" && tail > 0 {
			kept := append(outputs[key], event.Output...)
			outputs[key] = kept[max(len(kept)-tail, 0):]
		}
		if top == "" || top != event.Test || !slices.Contains([]string{"run", "pass", "fail", "skip"}, event.Action) {
			return
		}
		progress := TestProgress{Package: event.Package, Test: event.Test, Action: event.Action}
		if event.Elapsed != nil && *event.Elapsed > 0 {
			progress.Elapsed = time.Duration(*event.Elapsed * float64(time.Second))
		}
		if event.Action == "fail" {
			progress.Output = string(outputs[key])
		}
		if event.Action != "run" {
			delete(outputs, key)
		}
		tests(progress)
	}
}

// packageProgressObserver forwards every event to next and each package
// terminal event to progress.
func packageProgressObserver(progress func(PackageProgress), next func(goTestEvent)) func(goTestEvent) {
	if progress == nil {
		return next
	}
	return func(event goTestEvent) {
		next(event)
		if event.Test != "" || event.Action != "pass" && event.Action != "fail" && event.Action != "skip" {
			return
		}
		report := PackageProgress{Package: event.Package, Action: event.Action}
		if event.Elapsed != nil && *event.Elapsed > 0 {
			report.Elapsed = time.Duration(*event.Elapsed * float64(time.Second))
		}
		progress(report)
	}
}

// RunGoTestCommand drains a test process through the bounded evidence parser.
// The caller owns command arguments, environment, diagnostic budget and verdict.
func RunGoTestCommand(ctx context.Context, command processcontrol.Command, options GoTestOptions) (GoTestReport, error) {
	if options.DiagnosticBytes <= 0 {
		return GoTestReport{}, errors.New("test diagnostics must be positive")
	}
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	observe, flush := queuedPackageUpdates(options.Observe)
	reader, writer := io.Pipe()
	defer reader.Close()
	command.Stdout, command.Stderr = writer, writer
	supervised, err := processcontrol.Start(ctx, command)
	if err != nil {
		return GoTestReport{}, err
	}
	finished := make(chan error, 1)
	go func() {
		receipt, err := supervised.Wait(ctx)
		if receipt.ExitCode != 0 {
			err = errors.Join(err, fmt.Errorf("test process exited with status %d", receipt.ExitCode))
		}
		writer.Close()
		finished <- err
	}()
	reading := options
	reading.Observe = observe
	report, parseErr := ReadGoTestJSON(reader, reading)
	if parseErr != nil {
		cancel(parseErr)
	}
	// Even an oversized or unreadable event must not strand a writer on a full pipe.
	_, drainErr := io.Copy(io.Discard, reader)
	runErr := <-finished
	return report, errors.Join(parseErr, drainErr, runErr, context.Cause(ctx), flush())
}
