// Package planverify executes plan acceptance commands and validates their
// evidence with the immutable classifier contracts in runrecord.
package planverify

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"sync"

	"overgo/internal/clioptions"
	"overgo/internal/gitauthority"
	"overgo/internal/processcontrol"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testevidence"
	"overgo/internal/testskip"
)

// ErrFailed marks a verifier whose command exited unsuccessfully, so a caller
// can tell a failed check from an absent one without reading the message.
var ErrFailed = errors.New("FAILED")

// ErrAssertion marks a failed verifier in which a test failed. A go test run
// that failed before any test ran, its package not building, and a command
// that runs no go test are ErrFailed alone.
var ErrAssertion = fmt.Errorf("%w on an assertion", ErrFailed)

// ErrVacuous marks a verifier whose command succeeded without running
// anything, which is what a check naming a test that does not exist does.
var ErrVacuous = errors.New("VACUOUS")

// Execute runs one plan verifier from directory and validates that a
// successful process produced non-vacuous evidence. It runs the command once.
// Overrides bind caller-owned inputs without changing the acceptance command.
func Execute(ctx context.Context, directory, command string, overrides []string) (runrecord.VerdictClass, error) {
	return ExecuteShowing(ctx, directory, command, overrides, nil, nil)
}

// ExecuteShowing is Execute with the check's progress written to shown as it runs, when shown is given: each line a
// command prints of its own, and of a go test's JSON each package's verdict and each failed test, every one marked
// "verify: ". A long check then reports where its caller watches, not at its end alone: a cycle's lanes ran six hours
// as a landing's check and printed nothing until a page answered a journey with a refusal (2026-11-14). began, where
// given, is called as a go test's test binary starts, each package's start in go test's JSON, so a caller times the
// tests apart from the build before them; a check that runs no go test of its own calls began as it starts.
func ExecuteShowing(ctx context.Context, directory, command string, overrides []string, shown io.Writer, began func()) (runrecord.VerdictClass, error) {
	if ctx == nil {
		return "", errors.New("verification context is nil")
	}
	command = strings.TrimSpace(command)
	if command == "" {
		return "", errors.New("verification command is empty")
	}
	shell, err := clioptions.POSIXShell()
	if err != nil {
		return "", err
	}
	parsed, err := runrecord.ParseVerify(command)
	if err != nil {
		return "", err
	}
	if parsed.BuildsCardTags() && !slices.ContainsFunc(overrides, func(entry string) bool { return strings.HasPrefix(entry, "OVERGO_CUDA_TEST=") }) {
		overrides = append(overrides, "OVERGO_CUDA_TEST=1")
	}
	if slices.ContainsFunc(parsed.Segments, handsAShellAString) {
		return "", fmt.Errorf("%w: the check hands a shell a command string, which hides what it runs from the parse and its evidence from the check; run each command as its own", ErrFailed)
	}
	tests := parsed.GoTests()
	// An empty -run or a skipped test can exit zero. Inspect its evidence
	// before spending a card turn on the next command. Keep shell state,
	// comments and control flow intact for everything except plain tests.
	if !parsed.Composite && len(tests) > 1 && len(tests) == len(parsed.Segments) && !strings.ContainsAny(command, "#\r\n") {
		for _, test := range tests {
			if _, err := ExecuteShowing(ctx, directory, test.Source, overrides, shown, began); err != nil {
				return "", err
			}
		}
		return runrecord.ClassifyVerifyCommand(command), nil
	}
	environment := append(gitauthority.RepositoryEnvironment(), overrides...)
	structuredGoTest := len(tests) != 0
	// A check that runs no go test of its own (a wrapper command, a shell pipeline) starts no test
	// binary go test's JSON would say began, so its caller's clock starts with the check (overrun-every-check): on
	// 2026-11-24 moss-page/pictures' undo run hung 32 minutes in a browser check and nothing said so.
	if !structuredGoTest && began != nil {
		began()
	}
	executable := parsed.RunCommand(command)
	first, err := executeShell(ctx, shell, directory, executable, environment, shown, began)
	if err != nil {
		detail, failed := clioptions.Tail(first, clioptions.DiagnosticTailBytes), ErrFailed
		failures, unread := testevidence.FailureSummary(first)
		if unread != nil {
			// The raw output stays the detail, with why its go test events do not read.
			detail += "\nits go test events are unread: " + unread.Error()
		} else if failures != "" {
			// The structured summary names the failed tests and their assertion
			// tails; it replaces the raw output wall, and the exit cause above
			// stays the authority. A failed test is named "package: test", a
			// package that failed before any test by its path alone.
			detail = testevidence.FailedTests + failures
			if named, _, _ := strings.Cut(failures, "\n"); strings.Contains(named, ": ") {
				failed = ErrAssertion
			}
		} else if named := reportedFailedTests(first); named != "" {
			detail = testevidence.FailedTests + named
			if strings.Contains(named, ": ") {
				failed = ErrAssertion
			}
		}
		return "", fmt.Errorf("%w: %v: %s", failed, err, detail)
	}
	if structuredGoTest {
		err = testevidence.VerifyGoTestEvidence(command, first)
	} else {
		// The parse found no go test in the command, whatever its text names.
		err = testskip.VerifyOutput(false, first)
	}
	if err != nil {
		return "", fmt.Errorf("%w: %v", ErrVacuous, err)
	}
	// A check runs once (cheap-first/form): a second run of every host check, held to agree with the first, doubled
	// each check's time, and no refusal recorded nor any commit names a run that disagreed.
	return runrecord.ClassifyVerifyCommand(command), nil
}

// progressLines shows a check's output a whole line at a time as it arrives: a line of go test's JSON as the package
// verdict or failed test it reports, or nothing, and any other line as it is; and it calls began, where given, as a
// package's test binary starts.
type progressLines struct {
	mu      sync.Mutex
	shown   io.Writer
	began   func()
	partial []byte
}

// Write takes the next of the command's output and shows each line it completes.
func (progress *progressLines) Write(data []byte) (int, error) {
	progress.mu.Lock()
	defer progress.mu.Unlock()
	progress.partial = append(progress.partial, data...)
	for {
		line, rest, found := bytes.Cut(progress.partial, []byte("\n"))
		if !found {
			break
		}
		progress.show(line)
		progress.partial = append(progress.partial[:0], rest...)
	}
	return len(data), nil
}

// flush shows a last line the command left unterminated.
func (progress *progressLines) flush() {
	progress.mu.Lock()
	defer progress.mu.Unlock()
	if len(progress.partial) > 0 {
		progress.show(progress.partial)
		progress.partial = nil
	}
}

func (progress *progressLines) show(line []byte) {
	line = bytes.TrimRight(line, "\r")
	var event struct {
		Action, Package, Test string
		Elapsed               float64
	}
	// A line that is no go test event is the test's own output, shown below.
	if strictjson.Kind(line) == strictjson.KindObject {
		if err := json.Unmarshal(line, &event); err != nil {
			fmt.Fprintf(progress.shown, "verify: %s (no go test event: %v)\n", line, err)
			return
		}
	}
	if event.Action != "" {
		switch {
		case event.Test == "" && event.Action == "start" && progress.began != nil:
			progress.began()
		case event.Test == "" && slices.Contains([]string{"pass", "fail", "skip"}, event.Action):
			fmt.Fprintf(progress.shown, "verify: %s\t%s\t%.1fs\n", event.Action, event.Package, event.Elapsed)
		case event.Test != "" && event.Action == "fail":
			fmt.Fprintf(progress.shown, "verify: fail\t%s\t%s\n", event.Package, event.Test)
		}
		return
	}
	if len(bytes.TrimSpace(line)) > 0 {
		fmt.Fprintf(progress.shown, "verify: %s\n", line)
	}
}

// reportedFailedTests returns the summary line a test-running command
// prints after testevidence.FailedTests, or empty when none was
// printed (for example a discovery or build failure before any test ran).
func reportedFailedTests(output string) string {
	for line := range strings.Lines(output) {
		if rest, ok := strings.CutPrefix(strings.TrimSpace(line), testevidence.FailedTests); ok {
			if trimmed := strings.TrimSpace(rest); trimmed != "" {
				return trimmed
			}
		}
	}
	return ""
}

// handsAShellAString says a segment runs a shell on a command string (sh -c, bash -c): what the string runs, a go
// test among it, is a word to the parse, so neither its -json evidence nor its tests' passing is read.
func handsAShellAString(segment runrecord.VerifySegment) bool {
	return len(segment.Fields) > 1 && slices.Contains([]string{"sh", "bash"}, segment.Fields[0]) && slices.Contains(segment.Fields[1:], "-c")
}

func executeShell(ctx context.Context, shell, directory, command string, environment []string, shown io.Writer, began func()) (string, error) {
	var output bytes.Buffer
	var sink io.Writer = &output
	if shown != nil || began != nil {
		progress := &progressLines{shown: shown, began: began}
		if shown == nil {
			progress.shown = io.Discard
		}
		defer progress.flush()
		sink = io.MultiWriter(&output, progress)
	}
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path: shell, Args: []string{"-c", command}, Dir: directory, Env: environment,
		Stdout: sink, Stderr: sink,
	})
	if err != nil {
		return output.String(), err
	}
	if receipt.ExitCode != 0 {
		return output.String(), fmt.Errorf("exit code %d", receipt.ExitCode)
	}
	return output.String(), nil
}
