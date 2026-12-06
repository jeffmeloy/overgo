package landing

import (
	"bufio"
	"context"
	"errors"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
)

// RealDataLane names, in the lanes a landing puts off (DeferredLanes), the packages whose tests that read the real data
// root it left for its commit's re-test (real-data-tests-after-commit). internal/audioparity's acceptances, which load
// real ASR models on the processor, had run in the native test stage of 5 of 8 landings for 205 to 245 s each, a README
// change's among them.
const RealDataLane = "real-data"

// realDataRecord keeps, in the checkout's process state, each package's tests that resolved the real data root when the
// native test stage last ran them (dataroot.ReadersEnvironment), by package pattern ("./internal/x"); an empty name is a
// resolution outside any test, which puts the whole package after the commit.
const realDataRecord = "real_data_tests.json"

// modulePackages are the packages of the change's tree as go list names them, by pattern ("./internal/x").
func (l *landing) modulePackages(ctx context.Context) ([]string, error) {
	listed, err := l.runIn(ctx, l.stageRoot(), nil, "go", "list", "./...")
	if err != nil {
		return nil, err
	}
	module := modulePath(l.stageRoot())
	var packages []string
	for line := range strings.Lines(listed) {
		importPath := strings.TrimSpace(line)
		if relative, inModule := strings.CutPrefix(importPath, module+"/"); inModule {
			packages = append(packages, "./"+relative)
		} else if importPath == module {
			packages = append(packages, ".")
		}
	}
	return packages, nil
}

// realDataReaders reads the record of the checkout at root, none where none is kept.
func realDataReaders(root string) (map[string][]string, error) {
	record := map[string][]string{}
	err := jsonfile.Decode(filepath.Join(root, processlock.StateDirectory, realDataRecord), &record)
	if errors.Is(err, fs.ErrNotExist) {
		return map[string][]string{}, nil
	}
	return record, err
}

// keepRealDataReaders adds to the record of the checkout at root the tests the lines of noted name (dataroot's
// ReadersEnvironment file), each package of module by its pattern, each test once. A test is never taken out:
// one that stops reading the real data root runs after the commit still, where every test it was put off for runs.
func keepRealDataReaders(root, noted, module string) error {
	file, err := os.Open(noted)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	defer file.Close()
	record, err := realDataReaders(root)
	if err != nil {
		return err
	}
	lines := bufio.NewScanner(file)
	for lines.Scan() {
		importPath, test, found := strings.Cut(lines.Text(), "\t")
		relative, inModule := strings.CutPrefix(importPath, module+"/")
		if !found || !inModule {
			continue
		}
		pattern := "./" + relative
		if !slices.Contains(record[pattern], test) {
			record[pattern] = append(record[pattern], test)
			slices.Sort(record[pattern])
		}
	}
	if err := lines.Err(); err != nil {
		return err
	}
	if err := processlock.EnsureStateDirectory(root); err != nil {
		return err
	}
	return jsonfile.Write(filepath.Join(root, processlock.StateDirectory, realDataRecord), record, clioptions.PrivateFileMode)
}

// realDataRuns are the native test stage's runs over packages, given the record and the packages the change edits: a
// package whose recorded tests read the real data root and which the change does not edit runs alone with them skipped,
// and one recorded as reading it outside any test runs not at all, each put off to the commit's re-test; the rest run
// together. With nothing to put off, the stage runs every package as one run of ./... as it always did.
func realDataRuns(packages []string, record map[string][]string, edited map[string]bool) (runs [][]string, putOff []string) {
	alone := map[string][]string{}
	for _, pkg := range packages {
		if tests := record[pkg]; len(tests) > 0 && !edited[pkg] {
			alone[pkg] = tests
		}
	}
	if len(alone) == 0 {
		return [][]string{{"./..."}}, nil
	}
	var together []string
	for _, pkg := range packages {
		if _, held := alone[pkg]; !held {
			together = append(together, pkg)
		}
	}
	if len(together) > 0 {
		runs = append(runs, together)
	}
	for _, pkg := range slices.Sorted(maps.Keys(alone)) {
		putOff = append(putOff, pkg)
		if slices.Contains(alone[pkg], "") {
			continue
		}
		runs = append(runs, []string{"-skip", "^(" + strings.Join(alone[pkg], "|") + ")$", pkg})
	}
	return runs, putOff
}
