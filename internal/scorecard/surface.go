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
	"overgo/internal/gosource"
	"overgo/internal/scorecard/metric"
)

// A cycle measures what the commands its cells run execute, so a commit moves what it measures
// only when it changes a Go package in the closure of one of them, a file such a package embeds,
// or a file the kernels live in. The closure is what go list reports, not a list kept by hand.
var (
	// surfaceCommands are the commands a cycle's cells run.
	surfaceCommands = []string{"./cmd/evaluate", "./cmd/train", "./cmd/longform", "./cmd/recipe", "./cmd/server", "./cmd/validate"}
	// surfacePrefixes are the paths outside Go packages a cell's computation reads.
	surfacePrefixes = []string{"kernels/"}
)

// surfaceCommitAbbreviation bounds the commit hash length printed in surface diagnostics.
const surfaceCommitAbbreviation = 12

// SurfaceClosure lists cycle packages and resolved embedded files through the package graph.
//   - declared patterns retain conservative coverage for deleted inputs
func SurfaceClosure(ctx context.Context, root string) (map[string]bool, error) {
	graph, err := gosource.ListGraph(ctx, root, true, surfaceCommands...)
	if err != nil {
		return nil, fmt.Errorf("go list the cycle's commands: %w", err)
	}
	closure := map[string]bool{}
	for _, pkg := range graph {
		if inside, found := strings.CutPrefix(pkg.ImportPath, "overgo/"); found {
			closure[inside] = true
			for _, file := range pkg.EmbedFiles {
				closure[path.Join(inside, file)] = true
			}
			for _, pattern := range pkg.EmbedPatterns {
				closure["embed:"+path.Join(inside, strings.TrimPrefix(pattern, "all:"))] = true
			}
		}
	}
	return closure, nil
}

// touchesSurface reports whether a changed file moves what a cycle measures: a non-test Go file of a
// package in the closure, a file the closure names as embedded, or a path under a surface prefix.
func touchesSurface(root, file string, closure map[string]bool) bool {
	switch {
	case closure[file], slices.ContainsFunc(surfacePrefixes, func(prefix string) bool { return strings.HasPrefix(file, prefix) }):
		return true
	case strings.HasSuffix(file, ".go") && !strings.HasSuffix(file, "_test.go") && !strings.Contains(file, "/testdata/") && closure[path.Dir(file)]:
		return true
	}
	// Existing files use the resolved list. Missing files may have matched a
	// directory or glob before deletion, so retain that coverage conservatively.
	if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(file))); !errors.Is(err, os.ErrNotExist) {
		return err != nil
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

// surfaceMovesSince counts commits in commit..HEAD that touch the measured surface.
func surfaceMovesSince(ctx context.Context, root, commit string, closure map[string]bool) (int, error) {
	log, err := gitauthority.Query(ctx, root, "log", "--name-only", "-z", "--format=%x00%H", commit+"..HEAD")
	if err != nil {
		return 0, err
	}
	moved := 0
	for entry := range strings.SplitSeq(strings.TrimPrefix(string(log), "\x00"), "\x00\x00") {
		_, files, _ := strings.Cut(entry, "\x00")
		if slices.ContainsFunc(strings.Split(strings.TrimPrefix(files, "\n"), "\x00"), func(file string) bool { return file != "" && touchesSurface(root, file, closure) }) {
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
