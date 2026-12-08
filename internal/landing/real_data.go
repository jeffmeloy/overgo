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
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
)

// RealDataLane names, in the lanes a landing puts off (DeferredLanes), the packages whose tests that read the real data
// root it left for its commit's re-test (real-data-tests-after-commit). internal/audioparity's acceptances, which load
// real ASR models on the processor, had run in the native test stage of 5 of 8 landings for 205 to 245 s each, a README
// change's among them.
const RealDataLane = "real-data"

// realDataRecord keeps, in the checkout's process state, each package's top-level tests that resolved the gate's own
// data root when the native test stage last ran them (dataroot.ReadersEnvironment), by package pattern
// ("./internal/x"). It replaced real_data_tests.json, which also held tests that resolved a temporary root, helpers
// no -skip names, and resolutions placed by their package alone (SQA-649).
const realDataRecord = "real_data_readers.json"

// modulePackages are the packages of the change's tree as go list names them, by pattern ("./internal/x").
func (l *landing) modulePackages(ctx context.Context) ([]string, error) {
	listed, err := l.runIn(ctx, l.stageRoot(), nil, "go", "list", "./...")
	if err != nil {
		return nil, err
	}
	module := ModulePath(l.stageRoot())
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

// RealDataReaders reads the record of the checkout at root, the tests a landing skips before its commit by package, which
// the re-test owes; none where none is kept.
func RealDataReaders(root string) (map[string][]string, error) {
	record := map[string][]string{}
	err := jsonfile.Decode(filepath.Join(root, processlock.StateDirectory, realDataRecord), &record)
	if errors.Is(err, fs.ErrNotExist) {
		return map[string][]string{}, nil
	}
	return record, err
}

// readsRealData says path lies in the data root at root, outside the scratch tests make their own roots and stores in.
func readsRealData(root, path string) bool {
	inside := func(directory string) bool {
		relative, err := filepath.Rel(directory, path)
		return err == nil && filepath.IsLocal(relative)
	}
	return strings.TrimSpace(root) != "" && inside(root) && !inside(dataroot.ForBase(root).Scratch())
}

// keepRealDataReaders adds to the record of the checkout at root the tests the lines of noted name (dataroot's
// ReadersEnvironment file) that read data in dataRoot, the gate's own, each package of module by its pattern, each test
// once, and says how many tests and packages the record holds. A test is never taken out: one that stops reading the
// real data root runs after the commit still, where every test it was put off for runs.
func keepRealDataReaders(root, noted, module, dataRoot string) (tests, packages int, err error) {
	record, err := RealDataReaders(root)
	if err != nil {
		return 0, 0, err
	}
	count := func() (tests, packages int, err error) {
		for _, held := range record {
			tests += len(held)
		}
		return tests, len(record), nil
	}
	file, err := os.Open(noted)
	if errors.Is(err, fs.ErrNotExist) {
		return count()
	}
	if err != nil {
		return 0, 0, err
	}
	defer file.Close()
	lines := bufio.NewScanner(file)
	for lines.Scan() {
		fields := strings.Split(lines.Text(), "\t")
		if len(fields) != 3 || !strings.HasPrefix(fields[1], "Test") || !readsRealData(dataRoot, fields[2]) {
			continue
		}
		relative, inModule := strings.CutPrefix(fields[0], module+"/")
		if !inModule {
			continue
		}
		pattern := "./" + relative
		if !slices.Contains(record[pattern], fields[1]) {
			record[pattern] = append(record[pattern], fields[1])
			slices.Sort(record[pattern])
		}
	}
	if err := lines.Err(); err != nil {
		return 0, 0, err
	}
	if err := processlock.EnsureStateDirectory(root); err != nil {
		return 0, 0, err
	}
	if err := jsonfile.Write(filepath.Join(root, processlock.StateDirectory, realDataRecord), record, clioptions.PrivateFileMode); err != nil {
		return 0, 0, err
	}
	return count()
}

// realDataRuns are the native test stage's runs over packages, given the record, the packages the change edits and
// those whose test closure it reaches: a reached package the change does not edit runs alone with its recorded
// real-data tests skipped, put off to the commit's re-test; the rest run together, an unreached one replaying from
// Go's cache as it always did. With nothing to put off, the stage runs every package as one run of ./... as before.
// A name the record holds that is not a top-level test's is never skipped by (SQA-649).
func realDataRuns(packages []string, record map[string][]string, edited, reached map[string]bool) (runs [][]string, putOff []string) {
	alone := map[string][]string{}
	for _, pkg := range packages {
		var tests []string
		for _, test := range record[pkg] {
			if strings.HasPrefix(test, "Test") {
				tests = append(tests, test)
			}
		}
		if len(tests) > 0 && reached[pkg] && !edited[pkg] {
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
		runs = append(runs, []string{"-skip", "^(" + strings.Join(alone[pkg], "|") + ")$", pkg})
	}
	return runs, putOff
}

// recordedReached are the packages of the record whose test closure the change's paths reach, by the gate's own reach
// (discover), as its lanes are reached.
func (l *landing) recordedReached(record map[string][]string) (map[string]bool, error) {
	recorded := slices.Sorted(maps.Keys(record))
	if len(recorded) == 0 {
		return nil, nil
	}
	held := lane{name: RealDataLane, packages: recorded}
	held.find = func(string) ([]string, error) { return held.packages, nil }
	reaches, err := discover(l.stageRoot(), l.census(), held)
	if err != nil {
		return nil, err
	}
	reached := map[string]bool{}
	for _, pkg := range reaches(held, l.paths).packages {
		reached[pkg] = true
	}
	return reached, nil
}
