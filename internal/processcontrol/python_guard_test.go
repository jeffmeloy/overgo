package processcontrol

import (
	"errors"
	"testing"
)

// TestProcessControlRefusesPythonAtRuntime verifies SQA-536: Start, Run, and
// StartDetached refuse Python interpreters and .py entry points at runtime
// (including through shells/launchers or runtime variables), while normal Go
// and git commands succeed and RunOfflineReferencePython provides the explicit
// opt-in path for offline reference generators.
func TestProcessControlRefusesPythonAtRuntime(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		path string
		args []string
	}{
		{"python", "python", []string{"-c", "print(1)"}},
		{"python3", "python3", []string{"--version"}},
		{"python3.12-fullpath", "/usr/bin/python3.12", []string{"script.py"}},
		{"windows-python-exe", `C:\Python311\python.exe`, []string{"-V"}},
		{"py-launcher", "py.exe", []string{"-3"}},
		{"direct-py-script", "./tool/run.py", nil},
		{"env-python", "/usr/bin/env", []string{"python3", "run.py"}},
		{"sh-python", "sh", []string{"-c", "python3 -c 'print(1)'"}},
		{"bash-script", "bash", []string{"-c", "./capture.py --out /tmp/x"}},
		{"tool-py-arg", "mytool", []string{"main.py"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if _, err := Start(t.Context(), Command{Path: tc.path, Args: tc.args}); !errors.Is(err, ErrPythonForbidden) {
				t.Fatalf("Start(%q, %v) = %v; want ErrPythonForbidden", tc.path, tc.args, err)
			}
			if _, err := Run(t.Context(), Command{Path: tc.path, Args: tc.args}); !errors.Is(err, ErrPythonForbidden) {
				t.Fatalf("Run(%q, %v) = %v; want ErrPythonForbidden", tc.path, tc.args, err)
			}
			if _, err := StartDetached(Command{Path: tc.path, Args: tc.args}); !errors.Is(err, ErrPythonForbidden) {
				t.Fatalf("StartDetached(%q, %v) = %v; want ErrPythonForbidden", tc.path, tc.args, err)
			}
		})
	}

	// Non-Python commands (including git inspecting a .py path) are allowed.
	if err := validateNoPython("git", []string{"status", "--", "main.py"}); err != nil {
		t.Fatalf("git inspecting a .py path was refused: %v", err)
	}
	if _, err := Output(t.Context(), Command{Path: "go", Args: []string{"version"}}); err != nil {
		t.Fatalf("Output(go version) failed: %v", err)
	}

	// RunOfflineReferencePython bypasses ErrPythonForbidden (failing only on missing binary).
	if _, err := RunOfflineReferencePython(t.Context(), Command{Path: "definitely-missing-python3-oracle-binary"}); errors.Is(err, ErrPythonForbidden) {
		t.Fatalf("RunOfflineReferencePython returned ErrPythonForbidden: %v", err)
	}
}
