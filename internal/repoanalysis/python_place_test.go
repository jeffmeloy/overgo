package repoanalysis

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

const (
	// pythonSuffix ends the name of a Python file.
	pythonSuffix = ".py"
	// pythonPlace holds untracked scripts that capture golden references.
	pythonPlace = "scripts/python_golden_references/"
	// recordedEulerSource is the exact upstream capture that the Euler fixture
	// identifies by SHA-256 and reads as provenance data.
	recordedEulerSource = "internal/routedlm/testdata/sensenova_euler_step_oracle.py"
)

// pythonPathspecs select every Python file, wherever it is.
var pythonPathspecs = []string{"*" + pythonSuffix}

// validatePythonPlace keeps executable reference scripts outside the
// tracked tree. The Euler oracle keeps its exact capture as fixture data.
func validatePythonPlace(ctx context.Context, root string) error {
	scripts, err := checkoutFiles(ctx, root, pythonPathspecs)
	if err != nil {
		return err
	}
	var findings []error
	for _, script := range scripts {
		if script == recordedEulerSource {
			continue
		}
		findings = append(findings, fmt.Errorf("python file %s is tracked, or would be if added: the one place for Python is %s, which git ignores; move it there, or write the tool in Go", script, pythonPlace))
	}
	return errors.Join(findings...)
}

// TestPythonLivesOnlyInItsIgnoredPlace refuses tracked or trackable Python
// outside the single fixture whose source the Euler test verifies.
func TestPythonLivesOnlyInItsIgnoredPlace(t *testing.T) {
	t.Parallel()
	testcheck.NoError(t, validatePythonPlace(t.Context(), "../.."))
	root := t.TempDir()
	git := func(arguments ...string) {
		t.Helper()
		command := exec.CommandContext(t.Context(), "git", append([]string{"-C", root}, arguments...)...)
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("git %s: %v: %s", strings.Join(arguments, " "), err, output)
		}
	}
	write := func(name, content string) {
		testcheck.WriteTextFile(t, root, name, content, 0o600)
	}
	git("init", "--quiet")
	write(".gitignore", "/"+pythonPlace+"\n")
	write(pythonPlace+"golden.py", "print('a golden reference')\n")
	write("internal/model/model.go", "package model\n")
	if err := validatePythonPlace(t.Context(), root); err != nil {
		t.Fatalf("a script in the ignored place was refused: %v", err)
	}
	write("internal/model/testdata/golden.py", "print('tracked')\n")
	write(recordedEulerSource, "# The verified fixture source.\n")
	git("add", "internal/model/testdata/golden.py", recordedEulerSource)
	write("tools/stray.py", "print('not yet added')\n")
	err := validatePythonPlace(t.Context(), root)
	if err == nil {
		t.Fatal("a tracked script and an untracked one outside the ignored place both passed")
	}
	for _, refused := range []string{"internal/model/testdata/golden.py", "tools/stray.py"} {
		if !strings.Contains(err.Error(), "python file "+refused+" ") {
			t.Errorf("%s was not refused: %v", refused, err)
		}
	}
	for _, admitted := range []string{pythonPlace + "golden.py", recordedEulerSource} {
		if strings.Contains(err.Error(), admitted) {
			t.Errorf("the allowed source %s was refused: %v", admitted, err)
		}
	}
}
