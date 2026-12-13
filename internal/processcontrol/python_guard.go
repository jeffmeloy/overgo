package processcontrol

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os/exec"
	"path"
	"slices"
	"strings"
)

// ErrPythonForbidden reports that a runtime process launch attempted to execute
// a Python interpreter or a .py script entry point.
var ErrPythonForbidden = errors.New("processcontrol: executing Python or .py scripts is forbidden at runtime")

// ErrCommandNotFound is LookPath's answer for a command no folder of the path holds (exec.ErrNotFound), the one name
// a caller outside the process homes tests it by.
var ErrCommandNotFound = exec.ErrNotFound

// LookPath searches for an executable named file in the directories named by
// the PATH environment variable.
func LookPath(file string) (string, error) {
	return exec.LookPath(file)
}

// Output runs command under supervision and returns its standard output, failing
// when the command cannot start or exits with a nonzero status.
func Output(ctx context.Context, command Command) ([]byte, error) {
	var stdout, stderr bytes.Buffer
	command.Stdout = &stdout
	command.Stderr = &stderr
	receipt, err := Run(ctx, command)
	if err != nil {
		return stdout.Bytes(), err
	}
	if receipt.ExitCode != 0 {
		if msg := strings.TrimSpace(stderr.String()); msg != "" {
			return stdout.Bytes(), fmt.Errorf("exit status %d: %s", receipt.ExitCode, msg)
		}
		return stdout.Bytes(), fmt.Errorf("exit status %d", receipt.ExitCode)
	}
	return stdout.Bytes(), nil
}

// CombinedOutput runs command under supervision and returns its combined
// standard output and standard error, failing on start failure or nonzero exit.
func CombinedOutput(ctx context.Context, command Command) ([]byte, error) {
	var combined bytes.Buffer
	command.Stdout = &combined
	command.Stderr = &combined
	receipt, err := Run(ctx, command)
	if err != nil {
		return combined.Bytes(), err
	}
	if receipt.ExitCode != 0 {
		return combined.Bytes(), fmt.Errorf("exit status %d", receipt.ExitCode)
	}
	return combined.Bytes(), nil
}

// RunOfflineReferencePython runs an explicitly selected offline Python
// reference generator (such as internal/trainingprogram/ctcoracle) outside the
// runtime Python refusal. Production runtime, server, training, and gate code
// must never call this helper.
func RunOfflineReferencePython(ctx context.Context, command Command) (Receipt, error) {
	command.allowOfflineReferencePython = true
	return Run(ctx, command)
}

var pythonLaunchers = []string{
	"env", "sh", "bash", "dash", "zsh", "cmd", "powershell", "pwsh",
	"uv", "conda", "poetry", "pipenv", "pipx", "pytest",
}

// validateNoPython refuses executing a Python interpreter or a .py/.pyw entry
// directly, via a shell/launcher wrapper, or as a script argument to a non-git
// command.
func validateNoPython(executable string, args []string) error {
	if isPythonExecutable(executable) || isPythonScript(executable) {
		return fmt.Errorf("%w: %q", ErrPythonForbidden, executable)
	}
	base := normalizedBase(executable)
	if slices.Contains(pythonLaunchers, base) {
		for _, arg := range args {
			for _, token := range splitShellTokens(arg) {
				if isPythonExecutable(token) || isPythonScript(token) {
					return fmt.Errorf("%w: %q via %q", ErrPythonForbidden, token, executable)
				}
			}
		}
		return nil
	}
	if base != "git" {
		for _, arg := range args {
			if isPythonScript(arg) {
				return fmt.Errorf("%w: %q via %q", ErrPythonForbidden, arg, executable)
			}
		}
	}
	return nil
}

func normalizedBase(value string) string {
	trimmed := strings.Trim(strings.TrimSpace(value), `"'`)
	if trimmed == "" {
		return ""
	}
	base := strings.ToLower(path.Base(strings.ReplaceAll(trimmed, `\`, "/")))
	if base == "" || base == "." || base == "/" {
		return ""
	}
	return base
}

func isPythonExecutable(value string) bool {
	base := normalizedBase(value)
	if base == "" {
		return false
	}
	switch base {
	case "python", "python2", "python3", "py", "pythonw", "python3w":
		return true
	}
	return strings.HasPrefix(base, "python3.") || strings.HasPrefix(base, "python2.")
}

func isPythonScript(value string) bool {
	trimmed := strings.Trim(strings.TrimSpace(value), `"'`)
	if trimmed == "" {
		return false
	}
	ext := strings.ToLower(path.Ext(strings.ReplaceAll(trimmed, `\`, "/")))
	return ext == ".py" || ext == ".pyw"
}

func splitShellTokens(value string) []string {
	return strings.FieldsFunc(value, func(r rune) bool {
		switch r {
		case ' ', '\t', '\n', '\r', ';', '&', '|', '(', ')', '"', '\'', '`':
			return true
		default:
			return false
		}
	})
}
