package scorecard

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/gomodule"
	"overgo/internal/gosource"
	"overgo/internal/scorecard/metric"
)

// A cycle measures what the commands its cells run execute, so a commit moves what it measures
// only when it changes a Go package in the closure of one of them, a file such a package embeds,
// the module's own requirements, or a file the kernels live in. The closure is what go list reports,
// not a list kept by hand.
var (
	// surfaceCommands are the commands a cycle's cells run.
	surfaceCommands = []string{"./cmd/evaluate", "./cmd/train", "./cmd/longform", "./cmd/recipe", "./cmd/server", "./cmd/validate"}
	// surfacePrefixes are the paths outside Go packages a cell's computation reads.
	surfacePrefixes = []string{"kernels/"}
	// surfaceFiles are the module's requirements, which decide the build of every package a command links: a bumped
	// dependency changes every binary, and had counted as no move of what a cycle measures.
	surfaceFiles = []string{"go.mod", "go.sum"}
)

// surfaceCommitAbbreviation bounds the commit hash length printed in surface diagnostics.
const surfaceCommitAbbreviation = 12

// SurfaceClosure lists cycle packages and resolved embedded files through the package graph.
//   - declared patterns retain conservative coverage for deleted inputs
func SurfaceClosure(ctx context.Context, root string) (map[string]bool, error) {
	return CommandClosure(ctx, root, surfaceCommands...)
}

// CommandClosure lists what the binary go builds for build, a go list's arguments, reads of the checkout at root: each
// package of the module root declares it links, by its directory under root, the files each compiles (gosource.Package.Compiled: its Go and assembly among them, and, where
// build asks for a test binary (-test), the test files compiled into it), its sources the build's constraints leave
// out, the files those embed and the patterns that named them. It is the one closure a cycle's trigger (SurfaceClosure) and a cell's reach
// (cmd/validate reachedCells) both read, each through TouchesSurface, so a change the trigger counts inside a cell's
// command reaches that cell: reach had read a table of one package a task, which left out what cmd/evaluate and
// cmd/recipe import beside it (SQA-780).
func CommandClosure(ctx context.Context, root string, build ...string) (map[string]bool, error) {
	graph, err := gosource.ListGraph(ctx, root, true, build...)
	if err != nil {
		return nil, fmt.Errorf("go list the cycle's commands: %w", err)
	}
	closure, module := map[string]bool{}, gomodule.Declared(root)+"/"
	for _, pkg := range graph {
		// A package compiled for a test binary is listed as "path [tested.test]", and the tested package's external
		// tests as "tested_test [tested.test]", which stand in the tested package's directory.
		imported, binary, variant := strings.Cut(pkg.ImportPath, " [")
		if tested := strings.TrimSuffix(binary, testBinarySuffix); variant && imported == tested+testPackageSuffix {
			imported = tested
		}
		inside, found := strings.CutPrefix(imported, module)
		if !found {
			continue
		}
		closure[inside] = true
		// A test binary's variant of a package compiles its tests among its Go files. The sources this build's
		// constraints leave out are named too: the closure is read against changed files, and one changed into being
		// left out was compiled before (gosource.Package.Excluded).
		for _, file := range slices.Concat(pkg.Compiled(), pkg.Excluded(), pkg.EmbedFiles) {
			closure[path.Join(inside, file)] = true
		}
		for _, pattern := range pkg.EmbedPatterns {
			closure["embed:"+path.Join(inside, strings.TrimPrefix(pattern, "all:"))] = true
		}
	}
	return closure, nil
}

// testPackageSuffix ends the import path of a package's external tests, and testBinarySuffix the bracketed name go list
// gives the test binary a package is compiled for.
const (
	testPackageSuffix = "_test"
	testBinarySuffix  = ".test]"
)

// TouchesSurface reports whether a changed file moves what the commands of closure measure: a file the closure names as
// compiled (its Go, assembly and every other source gosource.Package.Compiled names, tests a test binary compiles
// among them) or embedded, the module's requirements, or a path under a surface prefix.
func TouchesSurface(root, file string, closure map[string]bool) bool {
	if closure[file] || slices.Contains(surfaceFiles, file) || slices.ContainsFunc(surfacePrefixes, func(prefix string) bool { return strings.HasPrefix(file, prefix) }) {
		return true
	}
	// Existing files use the resolved list. A missing file, deleted or renamed away, is one only the tree before held:
	// it may have been a source of a package in the closure, or matched a directory or glob before deletion, so that
	// coverage is retained conservatively.
	if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(file))); !errors.Is(err, os.ErrNotExist) {
		return err != nil
	}
	if closure[path.Dir(file)] && gosource.Unlisted(file) {
		return true
	}
	for key := range closure {
		pattern, embedded := strings.CutPrefix(key, "embed:")
		if !embedded {
			continue
		}
		for candidate := file; candidate != "."; candidate = path.Dir(candidate) {
			if matched, _ := path.Match(pattern, candidate); matched {
				return true
			}
		}
	}
	return false
}

// LandingsThatMovedTheSurface counts the commits after the commit the newest
// published scorecard's cycle measured or credited its cells at (Record.Cycle)
// or, where the record names none, after the oldest commit that
// any re-measured serving reading in the newest published scorecard covers
// (rows neither Unchosen nor MeasuredOnce, reading Cell.CodeCommit or, for
// carried readings published before serving cells recorded CodeCommit, the
// earlier record whose published window held Cell.Newest) that touch what a
// cycle measures, and reports that oldest covering commit (SQA-645).
func LandingsThatMovedTheSurface(ctx context.Context, root, records string, closure map[string]bool) (last string, moved int, err error) {
	published, err := readRecords(records)
	if err != nil || len(published) == 0 {
		return "", 0, err
	}
	newest := published[len(published)-1]
	commits := readingCommits(published)
	if len(commits) == 0 {
		return "", 0, nil
	}
	bestCommit := newest.Commit
	bestMoved := -1
	for _, commit := range commits {
		count, countErr := surfaceMovesSince(ctx, root, commit, closure)
		if countErr != nil {
			return commit, 0, countErr
		}
		if count > bestMoved {
			bestMoved = count
			bestCommit = commit
		}
	}
	return bestCommit, bestMoved, nil
}

// surfaceMovesSince counts commits in commit..HEAD that touch the measured surface, a renamed file under both its names.
func surfaceMovesSince(ctx context.Context, root, commit string, closure map[string]bool) (int, error) {
	log, err := gitauthority.Query(ctx, root, "log", "--name-only", "--no-renames", "-z", "--format=%x00%H", commit+"..HEAD")
	if err != nil {
		return 0, err
	}
	moved := 0
	for entry := range strings.SplitSeq(strings.TrimPrefix(string(log), "\x00"), "\x00\x00") {
		_, files, _ := strings.Cut(entry, "\x00")
		if slices.ContainsFunc(strings.Split(strings.TrimPrefix(files, "\n"), "\x00"), func(file string) bool { return file != "" && TouchesSurface(root, file, closure) }) {
			moved++
		}
	}
	return moved, nil
}

// readingCommits gathers the distinct git commits covering the newest
// published scorecard's re-measured serving readings (excluding stale,
// Unchosen, and MeasuredOnce rows), always including newest.Commit when set.
// A record its measurement run published after its cells phase passed is
// covered at that run's commit alone (Record.Cycle): the run credited each
// reading it did not take again, and the commits those were taken at had
// counted every landing since as a move, the changes a cell's own credit
// held through among them, so no cycle that kept a cell's credit could
// publish a scorecard its measurement row's check took (linux-rebaseline,
// 2026-12-11).
func readingCommits(published []Record) []string {
	newest := published[len(published)-1]
	if cycle := strings.TrimSpace(newest.Cycle); cycle != "" {
		return []string{cycle}
	}
	earlier := published[:len(published)-1]
	seen := map[string]struct{}{}
	if commit := strings.TrimSpace(newest.Commit); commit != "" {
		seen[commit] = struct{}{}
	}
	inspect := func(cell Cell) {
		if !cell.Measured() {
			return
		}
		commit := strings.TrimSpace(cell.CodeCommit)
		if commit == "" && cell.Carried {
			commit = strings.TrimSpace(carriedCommit(earlier, cell.Newest))
		}
		if commit != "" {
			seen[commit] = struct{}{}
		}
	}
	for _, row := range newest.Rows {
		if row.Stale != "" || row.Unchosen || row.MeasuredOnce {
			continue
		}
		for column, cell := range row.Cells {
			if column == metric.Quality || column == metric.SetupSteps {
				continue
			}
			inspect(cell)
		}
		for _, cell := range row.Warm {
			inspect(cell)
		}
		for _, cell := range row.Lengths {
			inspect(cell)
		}
	}
	return slices.Sorted(maps.Keys(seen))
}

// carriedCommit maps a legacy carried serving cell's Newest timestamp back to
// the earliest published record whose publication time is at or after it
// (or the oldest earlier record when Newest predates them all).
func carriedCommit(earlier []Record, newestUnixNS int64) string {
	if len(earlier) == 0 {
		return ""
	}
	if newestUnixNS == 0 {
		return earlier[len(earlier)-1].Commit
	}
	for _, record := range earlier {
		if publishedAt, ok := record.Published(); ok && publishedAt.UnixNano() >= newestUnixNS {
			return record.Commit
		}
	}
	return earlier[len(earlier)-1].Commit
}

// CheckPublishedCoversSurface verifies that the newest published scorecard in records covers
// what a cycle measures at root's HEAD, failing when no record is published or when commits
// since that record's commit touched the measured surface.
func CheckPublishedCoversSurface(ctx context.Context, root, records string) error {
	published, err := readRecords(records)
	if err != nil {
		return err
	}
	if len(published) == 0 {
		return fmt.Errorf("no published scorecard in %s covers %s; run a measurement cycle first", records, root)
	}
	closure, err := SurfaceClosure(ctx, root)
	if err != nil {
		return err
	}
	last, moved, err := LandingsThatMovedTheSurface(ctx, root, records, closure)
	if err != nil {
		return err
	}
	if moved > 0 {
		return fmt.Errorf("what a cycle measures moved in %d commit(s) since published scorecard %s; run a measurement cycle before landing", moved, last[:min(len(last), surfaceCommitAbbreviation)])
	}
	return nil
}
