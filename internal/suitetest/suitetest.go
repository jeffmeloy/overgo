// Package suitetest holds a package's suite of tests to reading its own package, as go test keeps the suite's pass by
// what it read.
package suitetest

import (
	"flag"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/envsetting"
	"overgo/internal/testevidence"
)

// OwnReads ends a held suite's run, as its TestMain ends it with what m.Run returned (code): it returns code, or 1
// where the run's own test log names a file of the module outside the suite's package folder, other than the go.mod
// files above it that finding the module looks for and the suite's dependencies, or names the tree's identity read
// (envsetting.TreeIdentity), each said on standard error. go test asks a run for its log (-test.testlogfile) where it
// may keep the run's pass and keeps the pass under what the log names, so a suite that reads other packages' files, or
// starts go on the module's packages and with it reads the identity every commit changes, runs again after every edit
// there: an edit anywhere ran 18 to 20 suites again, cmd/validate's for 54 to 84 s (SQA-721). A failed end keeps no
// pass, so the next run is read again. A run with no log (-count=1, a binary run by hand) is not read, nor a whole-tree
// build's (wholeTreeBuild), whose tests read the tree by design. dependencies are the files the suite's tests read
// because their results depend on them, from the module's root with forward slashes, one ending in "/" naming
// everything under that folder.
func OwnReads(code int, dependencies ...string) int {
	logged := flag.Lookup("test.testlogfile")
	if wholeTreeBuild || logged == nil || logged.Value.String() == "" {
		return code
	}
	directory, err := os.Getwd()
	if err != nil {
		fmt.Fprintf(os.Stderr, "suitetest: the suite's folder is not known, so its reads are not read: %v\n", err)
		return 1
	}
	root := directory
	for _, err := os.Stat(filepath.Join(root, "go.mod")); err != nil; _, err = os.Stat(filepath.Join(root, "go.mod")) {
		if filepath.Dir(root) == root {
			fmt.Fprintf(os.Stderr, "suitetest: no module holds %s, so its reads are not read: %v\n", directory, err)
			return 1
		}
		root = filepath.Dir(root)
	}
	reads, err := testevidence.LoggedReads(logged.Value.String(), directory)
	if err != nil {
		fmt.Fprintf(os.Stderr, "suitetest: the suite's test log is not read: %v\n", err)
		return 1
	}
	return held(code, reads, root, directory, dependencies, os.Stderr)
}

// held is OwnReads over what a suite run in directory, of the module at root, read: it says each read outside its
// package (outside) to said and returns code, or 1 for a passing run that read one.
func held(code int, reads testevidence.Reads, root, directory string, dependencies []string, said io.Writer) int {
	outside := outside(reads, root, directory, dependencies)
	for _, read := range outside {
		fmt.Fprintf(said, "suitetest: the tests in %s read %s, outside their package: go test runs the suite again whenever it changes\n", directory, read)
	}
	if len(outside) > 0 && code == 0 {
		return 1
	}
	return code
}

// outside are the files of the module at root that reads names opened or looked at outside directory, from the root
// with forward slashes, less the go.mod files on the way up to the root and dependencies, and the tree's identity
// where reads names it read, sorted.
func outside(reads testevidence.Reads, root, directory string, dependencies []string) []string {
	var named []string
	if _, read := reads.Environment[envsetting.TreeIdentity]; read {
		named = append(named, "the tree's identity "+envsetting.TreeIdentity)
	}
	within := func(name, folder string) bool {
		relative, err := filepath.Rel(folder, filepath.Clean(name))
		return err == nil && relative != ".." && !strings.HasPrefix(relative, ".."+string(filepath.Separator))
	}
	for _, read := range []map[string]bool{reads.Opened, reads.Looked} {
		for name := range read {
			if !within(name, root) || within(name, directory) {
				continue
			}
			relative, _ := filepath.Rel(root, filepath.Clean(name))
			slashed := filepath.ToSlash(relative)
			if path.Base(slashed) == "go.mod" && within(directory, filepath.Join(root, filepath.FromSlash(path.Dir(slashed)))) {
				continue
			}
			if slices.ContainsFunc(dependencies, func(dependency string) bool {
				return slashed == strings.TrimSuffix(dependency, "/") || strings.HasSuffix(dependency, "/") && strings.HasPrefix(slashed, dependency)
			}) {
				continue
			}
			named = append(named, slashed)
		}
	}
	slices.Sort(named)
	return slices.Compact(named)
}
