package clioptions

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"slices"
	"strings"

	"overgo/internal/envsetting"
	"overgo/internal/fsatomic"
	"overgo/internal/processcontrol"
)

const (
	// DiagnosticTailBytes bounds command failure details by the bound a child's
	// diagnostic tail keeps (processcontrol.DiagnosticTailBytes).
	DiagnosticTailBytes = processcontrol.DiagnosticTailBytes
	// OutputFileMode is the owner-writable, world-readable mode every
	// generated output file is written with.
	OutputFileMode = os.FileMode(0o644)
	// OutputDirectoryMode is the traversable mode for generated output
	// directories.
	OutputDirectoryMode = fsatomic.DirectoryMode
	// PrivateFileMode is the owner-only mode for local state that can contain
	// command arguments, failure context, or other non-published evidence.
	PrivateFileMode = os.FileMode(0o600)
	// ErrorFileEnvironment names a file a failing command also writes its
	// final error to, so a supervisor reads the refusal without parsing output.
	ErrorFileEnvironment = "OVERGO_ERROR_FILE"
	// CycleCreditEnvironment names the file an improvement cycle keeps the cells it
	// acquired in: a validate -run that sets it skips each cell an earlier run of the
	// same cycle, the same commit into the same store, already acquired, so a cycle
	// cut short by its time limit continues from the cell it stopped at. The cycle
	// sets it for its cells and its fill; a run by hand does not.
	CycleCreditEnvironment = "OVERGO_CYCLE_CREDIT"
	// PreflightEnvironment names the setting that runs a measurement's
	// producer only to the point its measurement begins (Ready): what it
	// resolves before then, by the code the measurement runs, is checked, and
	// nothing is measured. A cycle runs every cell's producer so before its
	// first cell.
	PreflightEnvironment = "OVERGO_PREFLIGHT"
	// MeasurementRunEnvironment names the record of the measurement run a
	// validate -run is a phase of (plan.MeasurementRun): each lane test that
	// fails is added to it as it fails. The cycle sets it; a run by hand does
	// not, and records nothing.
	MeasurementRunEnvironment = "OVERGO_MEASUREMENT_RUN"
	// RecordExactPinsEnvironment names the setting, "1", under which a test a
	// person runs by hand records an exact output pin its checkout lacks, where
	// the output's parity with its reference holds (mediatest.HoldExactPin).
	// Without it a test reads the pins and writes nothing. No check carries it:
	// a landing's gate and validate drop it as they start (ChecksRecordNothing).
	RecordExactPinsEnvironment = "OVERGO_RECORD_EXACT_PINS"
)

// ChecksRecordNothing drops from this process's environment the setting that
// lets a test write to its checkout (RecordExactPinsEnvironment), so nothing
// the process starts inherits it from the session that started the process:
// a check runs in a checkout that is thrown away, and a record written there
// passes the check and is lost. A landing's gate and validate call it as they
// start.
func ChecksRecordNothing() error { return os.Unsetenv(RecordExactPinsEnvironment) }

// preflight is whether this command runs to its Ready and no further.
var preflight bool

// errReady ends a preflight where its measurement would begin; Main exits
// with it as a success.
var errReady = errors.New("preflight: ready, nothing measured")

// Ready is called where a producer's measurement begins, after everything it
// resolves first. It returns nil, or, under PreflightEnvironment, the error
// Main ends the command with as a success.
func Ready() error {
	if preflight {
		return errReady
	}
	return nil
}

// Preflighting reports whether this command runs as a preflight: a producer whose setup before Ready repeats work its
// measurement does again does that setup only then.
func Preflighting() bool { return preflight }

// Main: common command error exit. The error file and the preflight are this
// command's alone: its subprocesses do not inherit the names.
func Main(run func() error) {
	errorFile := envsetting.Neutral(ErrorFileEnvironment, "says where a command writes its final error")
	_ = os.Unsetenv(ErrorFileEnvironment)
	preflight = envsetting.Neutral(PreflightEnvironment, "stops a command at its preflight, before anything is computed") != ""
	_ = os.Unsetenv(PreflightEnvironment)
	if err := run(); err != nil {
		if errors.Is(err, errReady) {
			fmt.Fprintln(os.Stdout, errReady)
			return
		}
		fmt.Fprintln(os.Stderr, err)
		if errorFile != "" {
			_ = os.WriteFile(errorFile, []byte(err.Error()), PrivateFileMode)
		}
		if errors.Is(err, processcontrol.ErrResourceBusy) {
			os.Exit(processcontrol.ResourceBusyExitCode)
		}
		if errors.Is(err, processcontrol.ErrDeviceMemory) {
			os.Exit(processcontrol.DeviceMemoryExitCode)
		}
		if errors.Is(err, processcontrol.ErrIncompleteRun) {
			os.Exit(processcontrol.IncompleteRunExitCode)
		}
		os.Exit(1)
	}
}

// CommandCause is what a command started with ErrorFileEnvironment naming errorFile ended on, on one line: the error it
// wrote there (Main), else, from one that ended outside Main's error path, the panic line of its output, else that
// output's last line, since a panic ends with a stack frame and not its cause. It is the one reader of a child's error:
// a cell's command had been read by its standard error whole, whose first line, a producer's preamble, named the
// failure (SQA-695: hostmath's calibration line stood for an Unlimited-OCR projection proof's).
func CommandCause(errorFile, output string) string {
	// A command that wrote no error file ended outside Main's error path; one whose file cannot be read says so.
	switch data, err := os.ReadFile(errorFile); {
	case errors.Is(err, fs.ErrNotExist):
	case err != nil:
		return "its error file cannot be read: " + err.Error()
	case len(bytes.TrimSpace(data)) != 0:
		return strings.Join(strings.Fields(string(data)), " ")
	}
	lines := strings.Split(strings.TrimSpace(output), "\n")
	if at := slices.IndexFunc(lines, func(line string) bool { return strings.HasPrefix(line, "panic: ") }); at >= 0 {
		return strings.TrimSpace(lines[at])
	}
	return strings.TrimSpace(lines[len(lines)-1])
}

// Command declares the help identity a FlagSet cannot infer: a command's
// purpose, its intended audience, and the operation constraints that shape valid
// invocations. The owner declares them once so explicit help and the executed
// flags stay the same source.
type Command struct {
	Name        string
	Purpose     string
	Audience    string
	Constraints []string
}

// ParseCommandLine parses the process arguments against flags with the same
// help handling as ParseForHelp, so a command with no separately testable
// argument slice keeps the os.Args boundary in one place.
func (c Command) ParseCommandLine(flags *flag.FlagSet, out io.Writer) (handled bool, err error) {
	return c.ParseForHelp(flags, os.Args[1:], out)
}

// ParseForHelp parses args against flags, which must use flag.ContinueOnError,
// rendering help from the registered flags. On -h or -help it reports
// handled=true so the caller returns successfully without opening a store,
// loading a model, or mutating anything; a genuine parse error is returned with
// the same usage guidance already written to out so the caller exits non-zero.
func (c Command) ParseForHelp(flags *flag.FlagSet, args []string, out io.Writer) (handled bool, err error) {
	flags.SetOutput(out)
	flags.Usage = func() { c.WriteUsage(flags, out) }
	switch err := flags.Parse(args); {
	case err == nil:
		return false, nil
	case errors.Is(err, flag.ErrHelp):
		return true, nil
	default:
		return false, err
	}
}

// WriteUsage renders the command purpose, audience, operation constraints, and
// the registered flags with their types and defaults, so help reflects exactly
// what execution parses.
func (c Command) WriteUsage(flags *flag.FlagSet, out io.Writer) {
	fmt.Fprintf(out, "%s: %s\n", c.Name, c.Purpose)
	if strings.TrimSpace(c.Audience) != "" {
		fmt.Fprintf(out, "audience: %s\n", c.Audience)
	}
	for _, constraint := range c.Constraints {
		fmt.Fprintf(out, "constraint: %s\n", constraint)
	}
	fmt.Fprintln(out, "flags:")
	previous := flags.Output()
	flags.SetOutput(out)
	flags.PrintDefaults()
	flags.SetOutput(previous)
}

// MainNamed preserves the command prefix while sharing exit mechanics.
func MainNamed(name string, run func() error) {
	Main(func() error {
		if err := run(); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		return nil
	})
}

// MainWithArguments runs a command as MainNamed does, run reading the process's arguments after the command's name and
// writing to its standard output.
func MainWithArguments(name string, run func(args []string, output io.Writer) error) {
	MainNamed(name, func() error { return run(os.Args[1:], os.Stdout) })
}

// RunSubcommand dispatches args, the subcommand's name and then its flags and arguments, to the named tool of command,
// which parses its flags on a set named for it.
func RunSubcommand(command string, subcommands map[string]func(flags *flag.FlagSet, args []string) error, args []string) error {
	names := strings.Join(slices.Sorted(maps.Keys(subcommands)), ", ")
	if len(args) == 0 {
		return fmt.Errorf("%s needs a subcommand: %s", command, names)
	}
	run, known := subcommands[args[0]]
	if !known {
		return fmt.Errorf("%s %q is not a subcommand; subcommands: %s", command, args[0], names)
	}
	return run(flag.NewFlagSet(command+" "+args[0], flag.ContinueOnError), args[1:])
}

// Tail bounds diagnostic output while retaining its most recent bytes.
func Tail(text string, limit int) string {
	if len(text) <= limit {
		return text
	}
	return "..." + text[len(text)-limit:]
}

// CombinedOutputIn runs one command from an explicit working directory.
func CombinedOutputIn(directory string, env []string, name string, args ...string) (string, error) {
	output, err := processcontrol.CombinedOutput(context.Background(), processcontrol.Command{
		Path: name,
		Args: args,
		Dir:  directory,
		Env:  env,
	})
	return string(output), err
}

// POSIXShell resolves the repository command shell on supported hosts.
func POSIXShell() (string, error) {
	shell, err := processcontrol.LookPath("sh")
	if err != nil {
		return "", fmt.Errorf("POSIX shell unavailable: %w", err)
	}
	return shell, nil
}

// WriteJSON: one JSON document.
func WriteJSON(writer io.Writer, value any) error {
	return json.NewEncoder(writer).Encode(value)
}

// WritePrettyJSON: indented JSON document.
func WritePrettyJSON(writer io.Writer, value any) error {
	encoder := json.NewEncoder(writer)
	encoder.SetIndent("", "  ")
	return encoder.Encode(value)
}

// OutputGenerated: check, update, or print generated data.
func OutputGenerated(data []byte, path string, check, update bool, stale string, writer io.Writer) error {
	if check {
		current, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if !bytes.Equal(current, data) {
			return errors.New(stale)
		}
		return nil
	}
	if update {
		_, err := WriteChanged(path, data)
		return err
	}
	_, err := writer.Write(data)
	return err
}

// WriteChanged writes data to the file unless the file already holds it, and reports whether it wrote: rewriting the
// same bytes moves the file's time, and go test reruns every suite that reads it (SQA-991: a landing's derive rewrote
// both compatibility matrices as they stood, and three whole-tree packages ran again, 9.6 s of each landing).
func WriteChanged(path string, data []byte) (bool, error) {
	switch previous, err := os.ReadFile(path); {
	case errors.Is(err, fs.ErrNotExist):
	case err != nil:
		return false, err
	case bytes.Equal(previous, data):
		return false, nil
	}
	return true, WriteOutputFile(path, data)
}

// WriteOutputFile writes a command-owned public artifact.
func WriteOutputFile(path string, data []byte) error {
	return os.WriteFile(path, data, OutputFileMode)
}

// EnsureOutputDirectory creates a command-owned output path.
func EnsureOutputDirectory(path string) error {
	return os.MkdirAll(path, OutputDirectoryMode)
}
