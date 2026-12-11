package testevidence

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"strings"

	"overgo/internal/processcontrol"
	"overgo/internal/testlog"
)

// ReadsOf runs the tests of the package pkg in the module at directory, with the go test arguments given (-run, tags),
// once and with no kept pass, and returns what its test binary read (testlog.Reads), from the binary's own test log
// (-test.testlogfile). A failed run returns its output as the error, what it read beside it.
func ReadsOf(ctx context.Context, directory, pkg string, arguments ...string) (testlog.Reads, error) {
	var listed bytes.Buffer
	if _, err := processcontrol.Run(ctx, processcontrol.Command{Path: "go", Args: []string{"list", "-f", "{{.Dir}}", pkg}, Dir: directory, Stdout: &listed}); err != nil {
		return testlog.Reads{}, fmt.Errorf("testevidence: list %s: %w", pkg, err)
	}
	packageDir := strings.TrimSpace(listed.String())
	logged, err := os.CreateTemp("", "overgo-test-reads-*.log")
	if err != nil {
		return testlog.Reads{}, err
	}
	logPath := logged.Name()
	defer os.Remove(logPath)
	if err := logged.Close(); err != nil {
		return testlog.Reads{}, err
	}
	var output bytes.Buffer
	args := append(append([]string{"test", pkg, "-count=1"}, arguments...), "-args", "-test.testlogfile="+logPath)
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{Path: "go", Args: args, Dir: directory, Stdout: &output, Stderr: &output})
	if err == nil && receipt.ExitCode != 0 {
		err = fmt.Errorf("testevidence: the tests of %s failed: %s", pkg, strings.TrimSpace(output.String()))
	}
	reads, readErr := testlog.Read(logPath, packageDir)
	return reads, errors.Join(err, readErr)
}
