// Package testlog reads what a test binary read from its own test log (-test.testlogfile), the log go test keeps a pass
// by. It imports nothing of the module but envsetting, so what reads a log, a held suite's end (suitetest.OwnReads) and
// the landing's reach among them, adds no run records, stores or models to the closure of the tests that end through
// it: read through testevidence, it had added 49 packages to processcontrol's test closure, and every held suite missed
// go test's cache on edits to them (SQA-765).
package testlog

import (
	"bufio"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/envsetting"
)

// Reads are what one package's test binary read while it ran, from the binary's own test log: each file it opened,
// each path it looked at, with whether it was there, and each environment variable it read, with its value. How a pass
// holds a read is its keeper's to say: the data root's by each path's size and time (plan.DataReadDigest), which reads
// none of a model's gigabytes (SQA-718). What a process the tests start reads (a git, a go build) is in no log, as go
// test's cache does not see it either (observed-inputs/measure).
type Reads struct {
	// Opened is each file the binary opened, by its absolute path.
	Opened map[string]bool
	// Looked is each path the binary looked at (stat), absolute, to whether it was there when the run ended.
	Looked map[string]bool
	// Environment is each variable the binary read, to its value in the run.
	Environment map[string]string
}

// Read reads the test log at path (lines "open <path>", "stat <path>", "getenv <name>", "chdir <path>"), its relative
// paths taken from the package's folder, packageDir, where go test runs the binary, or the folder it changed to.
func Read(path, packageDir string) (Reads, error) {
	file, err := os.Open(path)
	if err != nil {
		return Reads{}, err
	}
	defer file.Close()
	reads := Reads{Opened: map[string]bool{}, Looked: map[string]bool{}, Environment: map[string]string{}}
	working := packageDir
	lines := bufio.NewScanner(file)
	lines.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for lines.Scan() {
		kind, argument, found := strings.Cut(lines.Text(), " ")
		if !found {
			continue
		}
		absolute := argument
		if !filepath.IsAbs(absolute) {
			absolute = filepath.Join(working, argument)
		}
		switch kind {
		case "getenv":
			reads.Environment[argument] = envsetting.Neutral(argument, "a test binary's variable is reported with the value the run had")
		case "chdir":
			working = absolute
		case "stat":
			_, statErr := os.Stat(absolute)
			reads.Looked[absolute] = statErr == nil
		case "open":
			reads.Opened[absolute] = true
		}
	}
	return reads, lines.Err()
}
