package landing

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	pathpkg "path"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/processcontrol"
)

// touched is a preflight's last stage: the suites of the packages the change's files are in, run in the machine's
// test turn as a landing's tests are (clone-process/preflight-tests). A preflight had ended at the invariants, so a
// test that is no step's check and no invariant's was first run by the commit attempt: on 2026-11-25 an attempt of
// seventeen steps passed eight stages and failed in its ninth, about nine minutes in, on two older tests of
// internal/server its change had broken, in a suite that runs in nine seconds. A suite the newest landing measured
// as longer than this preflight's stages before it together is named and left to the commit: a commit attempt reaches
// its tests about as soon as a preflight would end a suite that long, so running it here finds a failure no sooner
// and runs a pass twice. A change in no package but the invariant ones runs nothing here, and says so.
func (l *landing) touched(ctx context.Context) error {
	packages, err := l.touchedPackages(ctx)
	if err != nil {
		return err
	}
	slow, err := l.slowSuites(ctx)
	if err != nil {
		return err
	}
	var before time.Duration
	for _, wall := range l.spent.Stages {
		before += wall
	}
	var left []string
	packages = slices.DeleteFunc(packages, func(pattern string) bool {
		name := strings.TrimPrefix(pattern, "./")
		for measured, took := range slow {
			if (measured == name || strings.HasSuffix(measured, "/"+name)) && took > before {
				left = append(left, fmt.Sprintf("%s, %s when last measured", name, took))
				return true
			}
		}
		return false
	})
	if len(packages) == 0 {
		l.details["touched"] = "the change is in no package but the invariants'"
	} else {
		release, err := processcontrol.TakeTurn(testTurn(), "the tests "+l.Ref+" touches", l.Log)
		if err != nil {
			return err
		}
		_, err = l.goTests(ctx, "touched", packages)
		if err = errors.Join(err, release()); err != nil {
			return err
		}
	}
	if len(left) != 0 {
		l.details["touched"] = fmt.Sprintf("left to the commit, each suite longer than the %s of the stages before: %s; %s",
			before.Round(time.Second), strings.Join(left, "; "), l.details["touched"])
	}
	return nil
}

// touchedPackages are the packages the change's files are in, the invariant packages left out, their suites being
// the stage before. A file's package is the nearest directory at or above its own that the build lists as a package
// with source or tests, so a page's script is its server's and a test's data its test's; a file under no such
// directory, the plan or a document, is in none. Only directories the candidate still holds are asked of the build.
func (l *landing) touchedPackages(ctx context.Context) ([]string, error) {
	root, err := filepath.Abs(l.stageRoot())
	if err != nil {
		return nil, err
	}
	above := map[string]bool{}
	for _, changed := range l.paths {
		for directory := pathpkg.Dir(changed); directory != "."; directory = pathpkg.Dir(directory) {
			if info, err := os.Stat(filepath.Join(root, filepath.FromSlash(directory))); err == nil && info.IsDir() {
				above["./"+directory] = true
			}
		}
	}
	if len(above) == 0 {
		return nil, nil
	}
	listed, err := l.runIn(ctx, root, nil, "go", append([]string{"list", "-e", "-f",
		"{{if and (not .Error) (or .GoFiles .TestGoFiles .XTestGoFiles)}}{{.Dir}}{{end}}"}, slices.Sorted(maps.Keys(above))...)...)
	if err != nil {
		return nil, err
	}
	held := map[string]bool{}
	for line := range strings.Lines(listed) {
		if directory := strings.TrimSpace(line); directory != "" {
			relative, err := filepath.Rel(root, directory)
			if err != nil {
				return nil, err
			}
			held["./"+filepath.ToSlash(relative)] = true
		}
	}
	var packages []string
	for _, changed := range l.paths {
		for directory := pathpkg.Dir(changed); directory != "."; directory = pathpkg.Dir(directory) {
			if pattern := "./" + directory; held[pattern] {
				if !slices.Contains(invariantPackages, pattern) {
					packages = append(packages, pattern)
				}
				break
			}
		}
	}
	slices.Sort(packages)
	return slices.Compact(packages), nil
}

// slowSuites are the packages the newest landing that ran its tests named as the slowest of them, each with the time
// its suite took, read from that landing's measured line as a landing writes it (ranPackages). A package the line
// does not name took no longer than those it names, or was not run, and is not held slow.
func (l *landing) slowSuites(ctx context.Context) (map[string]time.Duration, error) {
	said, err := gitauthority.Query(ctx, l.Repo, "log", "-1", "--first-parent", "--grep="+measuredLine+".*, test ", "--format=%B", l.builtOn())
	if err != nil {
		return nil, err
	}
	slow := map[string]time.Duration{}
	_, measured, _ := strings.Cut(string(said), measuredLine)
	_, tests, _ := strings.Cut(measured, ", test ")
	_, ran, found := strings.Cut(tests, " packages: ")
	if !found {
		return slow, nil
	}
	ran, _, _ = strings.Cut(ran, ";")
	for entry := range strings.SplitSeq(ran, ", ") {
		if name, seconds, named := strings.Cut(strings.TrimSpace(entry), " "); named {
			if took, err := time.ParseDuration(seconds); err == nil {
				slow[name] = took
			}
		}
	}
	return slow, nil
}
