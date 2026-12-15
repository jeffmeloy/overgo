package bookstudio

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"overgo/internal/processcontrol"
)

// LookTool resolves an external executable (e.g. ffmpeg, ffprobe, nvidia-smi) on PATH
// without importing os/exec outside Overgo's processcontrol home.
func LookTool(name string) (string, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		return "", fmt.Errorf("empty executable name")
	}
	if strings.ContainsAny(name, `/\`) {
		if isExecutableFile(name) {
			return name, nil
		}
		return "", fmt.Errorf("executable %q not found", name)
	}
	exts := []string{""}
	if runtime.GOOS == "windows" && filepath.Ext(name) == "" {
		exts = []string{".exe", ".bat", ".cmd"}
	}
	for _, dir := range filepath.SplitList(os.Getenv("PATH")) {
		if dir == "" {
			dir = "."
		}
		for _, ext := range exts {
			cand := filepath.Join(dir, name+ext)
			if isExecutableFile(cand) {
				return cand, nil
			}
		}
	}
	return "", fmt.Errorf("executable %q not found in PATH", name)
}

func isExecutableFile(path string) bool {
	info, err := os.Stat(path)
	if err != nil || info.IsDir() {
		return false
	}
	if runtime.GOOS == "windows" {
		return true
	}
	return info.Mode()&0o111 != 0
}

// runToolCombined runs an external binary under Overgo's processcontrol supervisor and returns
// combined stdout+stderr bytes. Cancellation terminates the entire process tree.
func runToolCombined(ctx context.Context, path string, args ...string) ([]byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	var combined bytes.Buffer
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path:   path,
		Args:   args,
		Stdout: &combined,
		Stderr: &combined,
	})
	if err != nil {
		return combined.Bytes(), err
	}
	if receipt.ExitCode != 0 {
		return combined.Bytes(), fmt.Errorf("%s exited with code %d", filepath.Base(path), receipt.ExitCode)
	}
	return combined.Bytes(), nil
}

// runToolStdout runs an external binary under Overgo's processcontrol supervisor and returns
// stdout bytes separately from stderr.
func runToolStdout(ctx context.Context, path string, args ...string) ([]byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	var stdout, stderr bytes.Buffer
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path:   path,
		Args:   args,
		Stdout: &stdout,
		Stderr: &stderr,
	})
	if err != nil {
		return stdout.Bytes(), fmt.Errorf("%w (%s)", err, truncateText(stderr.String(), 200))
	}
	if receipt.ExitCode != 0 {
		return stdout.Bytes(), fmt.Errorf("%s exited with code %d (%s)", filepath.Base(path), receipt.ExitCode, truncateText(stderr.String(), 200))
	}
	return stdout.Bytes(), nil
}
