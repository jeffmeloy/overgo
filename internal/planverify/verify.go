// Package planverify executes plan acceptance commands and validates their
// evidence with the immutable classifier contracts in verifycmd.
package planverify

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"

	"overgo/internal/clioptions"
	"overgo/internal/gitauthority"
	"overgo/internal/processcontrol"
	"overgo/internal/strictjson"
	"overgo/internal/testevidence"
	"overgo/internal/testskip"
	"overgo/internal/verifycmd"
	"overgo/internal/worklease"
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
func Execute(ctx context.Context, directory, command string, overrides []string) (verifycmd.VerdictClass, error) {
	return Verifier{}.Execute(ctx, directory, command, overrides)
}

// Verifier runs a check with its caller's progress reporting and device turn.
type Verifier struct {
	Shown io.Writer
	Began func()
	// CUDA holds the device across adjacent plain card test commands.
	CUDA func(func() error) error
	// Test may execute one plain invocation with equivalent lane evidence.
	// If it declines, the shell runs the original command.
	Test func(verifycmd.VerifySegment) (bool, error)
}

// Execute reports each package verdict and failed test to Shown. Began
// marks the start of each test binary, or of a command with no test binary.
func (v Verifier) Execute(ctx context.Context, directory, command string, overrides []string) (verifycmd.VerdictClass, error) {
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
	parsed, err := verifycmd.ParseVerify(command)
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
	cuda := func(test verifycmd.VerifySegment) bool {
		return v.CUDA != nil && test.BuildsCardTags()
	}
	// A chain of go commands alone is run a command at a time too: a gap read or another go run between or after its
	// tests is a process of its own, as each test is, so the first host test's evidence is read before a model test
	// takes the card or a gap is read. heldout-images' check, a host test, a model test and a gap read, went whole to
	// one shell: with the host test skipped, the model test and the gap read both ran, the model test with no turn of
	// the card, before the check was refused. Commands that are not tests run together, in the shell's own && chain.
	chain := !parsed.Composite && len(tests) > 0 && !strings.ContainsAny(command, "#\r\n") && !slices.ContainsFunc(parsed.Segments, leavesShellState)
	plain := chain && len(tests) == len(parsed.Segments)
	if chain && (len(parsed.Segments) > 1 || cuda(tests[0])) {
		single := v
		single.CUDA = nil // a command inherits its group's turn
		const host, device, other = 0, 1, 2
		kind := func(segment verifycmd.VerifySegment) int {
			switch {
			case segment.Kind != verifycmd.SegmentGoTest:
				return other
			case cuda(segment):
				return device
			}
			return host
		}
		for rest := parsed.Segments; len(rest) > 0; {
			group, count := kind(rest[0]), 1
			for count < len(rest) && kind(rest[count]) == group {
				count++
			}
			commands := make([]string, count)
			for index, segment := range rest[:count] {
				commands[index] = segment.Source
			}
			if group == other {
				commands = []string{strings.Join(commands, " && ")}
			}
			run := func() error {
				for _, one := range commands {
					if _, err := single.Execute(ctx, directory, one, overrides); err != nil {
						return err
					}
				}
				return nil
			}
			if group == device {
				err = v.CUDA(run)
			} else {
				err = run()
			}
			if err != nil {
				return "", err
			}
			rest = rest[count:]
		}
		return verifycmd.ClassifyVerifyCommand(command), nil
	}
	if plain && len(tests) == 1 && v.Test != nil {
		if ran, err := v.Test(tests[0]); err != nil {
			return "", err
		} else if ran {
			return verifycmd.ClassifyVerifyCommand(command), nil
		}
	}
	// A check answers for the tree, whoever asks: it is given no session's lane role, worker or mode (SQA-923).
	environment := worklease.WithoutSession(append(gitauthority.RepositoryEnvironment(), overrides...))
	structuredGoTest := len(tests) != 0
	// A check that runs no go test of its own (a wrapper command, a shell pipeline) starts no test
	// binary go test's JSON would say began, so its caller's clock starts with the check (overrun-every-check): on
	// 2026-11-24 moss-page/pictures' undo run hung 32 minutes in a browser check and nothing said so.
	if !structuredGoTest && v.Began != nil {
		v.Began()
	}
	// -count=1 disables Go's cache log. One shared -test.testlogfile would
	// let parallel packages truncate one another's evidence. Go passes the
	// binary and arguments to -exec, so sh sees them as $0 and "$@".
	executable, logReads := parsed.RunCommand(command)
	if logReads {
		dir, err := os.MkdirTemp("", "overgo-verify-reads-*")
		if err != nil {
			return "", err
		}
		defer os.RemoveAll(dir)
		environment = append(environment, "OVERGO_VERIFY_READS="+dir,
			verifycmd.TestExecEnvironment+`=sh -c 'exec "$0" -test.testlogfile="$OVERGO_VERIFY_READS/$$" "$@"'`)
	}
	first, err := executeShell(ctx, shell, directory, executable, environment, v.Shown, v.Began)
	if err != nil {
		detail, failed := clioptions.Tail(first, clioptions.DiagnosticTailBytes), ErrFailed
		failures, assertion, unread := testevidence.VerifierFailure(first)
		if unread != nil {
			detail += "\nits go test events are unread: " + unread.Error()
		} else if failures != "" {
			detail = testevidence.FailedTests + failures
			if assertion {
				failed = ErrAssertion
			}
		} else if strings.Contains(strings.TrimSpace(first), "\n") {
			detail = CauseLine(first) + "\n" + detail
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
	return verifycmd.ClassifyVerifyCommand(command), nil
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

// handsAShellAString says a segment runs a shell on a command string (sh -c, bash -c): what the string runs, a go
// test among it, is a word to the parse, so neither its -json evidence nor its tests' passing is read.
func handsAShellAString(segment verifycmd.VerifySegment) bool {
	return len(segment.Fields) > 1 && slices.Contains([]string{"sh", "bash"}, segment.Fields[0]) && slices.Contains(segment.Fields[1:], "-c")
}

// leavesShellState says a segment may leave the shell something its next command reads: any command but go, which is a
// process of its own. A cd, an export or a function is the shell's, and a chain holding one stays in one shell.
func leavesShellState(segment verifycmd.VerifySegment) bool {
	return len(segment.Fields) == 0 || segment.Fields[0] != "go"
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

// CauseLine returns the command's last diagnostic for the one line kept by
// landing and undo. A failing go run appends its own status after the cause.
func CauseLine(output string) string {
	for {
		output = strings.TrimSpace(output)
		last := strings.LastIndexByte(output, '\n')
		line := strings.TrimSpace(output[last+1:])
		status, wrapper := strings.CutPrefix(line, "exit status ")
		if !wrapper || last < 0 {
			return clioptions.Tail(line, clioptions.DiagnosticTailBytes)
		}
		if code, err := strconv.ParseUint(status, 10, 32); err != nil || code == 0 {
			return clioptions.Tail(line, clioptions.DiagnosticTailBytes)
		}
		output = output[:last]
	}
}
