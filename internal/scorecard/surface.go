package scorecard

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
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

// LandingsThatMovedTheSurface counts the commits after the newest published scorecard's that touch
// what a cycle measures, and reports that scorecard's commit.
func LandingsThatMovedTheSurface(ctx context.Context, root, records string, closure map[string]bool) (last string, moved int, err error) {
	published, err := Records(records)
	if err != nil || len(published) == 0 {
		return "", 0, err
	}
	last = published[len(published)-1].Commit
	log, err := gitauthority.Query(ctx, root, "log", "--name-only", "-z", "--format=%x00%H", last+"..HEAD")
	if err != nil {
		return last, 0, err
	}
	for commit := range strings.SplitSeq(strings.TrimPrefix(string(log), "\x00"), "\x00\x00") {
		_, files, _ := strings.Cut(commit, "\x00")
		if slices.ContainsFunc(strings.Split(strings.TrimPrefix(files, "\n"), "\x00"), func(file string) bool { return file != "" && touchesSurface(root, file, closure) }) {
			moved++
		}
	}
	return last, moved, nil
}

// CheckPublishedCoversSurface verifies that the newest published scorecard in records covers
// what a cycle measures at root's HEAD, failing when no record is published or when commits
// since that record's commit touched the measured surface.
func CheckPublishedCoversSurface(ctx context.Context, root, records string) error {
	published, err := Records(records)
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
