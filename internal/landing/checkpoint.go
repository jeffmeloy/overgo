package landing

import (
	"cmp"
	"context"
	"errors"
	"go/ast"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/fsatomic"
	"overgo/internal/gitauthority"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/repoanalysis"
	"overgo/internal/worklease"
)

// PendingCheckpoint returns the newest covered trunk revision ahead of the local origin/main.
// Only loop -push checks the live remote and publishes.
func PendingCheckpoint(ctx context.Context, trunk processlock.Trunk) (commit string, err error) {
	root := trunk.Checkout()
	tracked, err := gitauthority.Matches(ctx, root, "rev-parse", "--quiet", "--verify", "refs/remotes/origin/main^{commit}")
	if err != nil || len(tracked) == 0 {
		return "", err
	}
	base := strings.TrimSpace(string(tracked))
	ref, err := detectedTrunkRef(ctx, root)
	if err != nil || ref == "" {
		return "", err
	}
	// A side branch missing the published base is never a fast-forward.
	revisions, err := gitauthority.Query(ctx, root, "rev-list", "--first-parent", "--ancestry-path", base+".."+ref)
	commits := strings.Fields(string(revisions))
	if err != nil || len(commits) == 0 {
		return "", err
	}
	head := commits[0]
	// Discovery can run go list. Leave a measurement and its queue alone.
	turn, cancel := context.WithCancel(ctx)
	defer cancel()
	release, _, err := quietmachine.Await(turn, quietmachine.Current(), false, cancel)
	if err != nil {
		if errors.Is(err, context.Canceled) && ctx.Err() == nil {
			return "", nil
		}
		return "", err
	}
	defer func() { err = errors.Join(err, release()) }()
	// Both files are replaced atomically. Remember their identities so a
	// concurrent re-test cannot mix old passes and new reach records.
	snapshot := map[string]os.FileInfo{}
	for _, file := range []string{processlock.TestResults.Path(trunk), processlock.TestReach.Path(trunk)} {
		info, err := os.Stat(file)
		if errors.Is(err, os.ErrNotExist) {
			return "", nil
		}
		if err != nil {
			return "", err
		}
		snapshot[file] = info
	}
	results, owed, saved, err := plan.ReadCoverage(trunk)
	if err != nil || len(results) == 0 {
		return "", err
	}
	current, clean, err := gitauthority.CleanHead(ctx, root)
	if err != nil {
		return "", err
	}
	// For a required test present over the whole unpublished range, its
	// last result rules out older commits. The runner only retains its last
	// result. An earlier pass timestamp has no inputs or reach to check.
	edited, err := gitauthority.Query(ctx, root, "log", "--first-parent", "--format=", "--diff-merges=first-parent", "--no-renames", "--name-only", "-z", base+".."+head, "--", "*_test.go")
	if err != nil {
		return "", err
	}
	files := strings.Split(string(edited), "\x00")
	changed := editedPackages(files)
	position := map[string]int{}
	for i, at := range commits {
		position[at] = i
	}
	lanes := RetestLaneNames(ctx)
	stable := checkpointTests{}
	reaches, err := plan.ReadTestReach(trunk)
	if err != nil {
		return "", err
	}
	digest := sync.OnceValues(plan.CurrentDataDigest)
	evidence := checkpointEvidence{results, reaches, plan.MachineIdentity(), digest, matchingData(digest)}
	first, last, err := evidence.checkpointBounds(newTreeAt(ctx, root, head), base, files, position, stable)
	if err != nil {
		return "", err
	}
	full, known := position[saved.Commit]
	for i, next := 0, 0; i < len(commits) && (i <= last || known && i <= full); i = next {
		at := commits[i]
		// A plan-only successor has the same coverage as its parent.
		next = i + 1
		for next < len(commits) {
			only, err := PlanOnlyCommit(ctx, root, commits[next-1])
			if err != nil {
				return "", err
			}
			if !only {
				break
			}
			next++
		}
		proven := known && i <= full && full < next
		if !proven && (i < first || i > last) {
			continue
		}
		if outstanding(lanes, position, i, next-1, owed, results) {
			continue
		}
		// A directly changed function rules out all earlier candidates that
		// hold both that version and the same test. Stop skipping at either
		// file's previous version. Report a failed history read.
		var historyErr error
		bound := func(pkg, key, file string) {
			result := results[key]
			if j, ok := position[result.Commit]; ok && !changed[pkg] {
				last = min(last, j)
			}
			if first > last || historyErr != nil || file == "" && evidence.hasCheckpointResult(key) {
				return
			}
			paths := []string{":(glob)" + strings.TrimPrefix(pkg, "./") + "/*_test.go"}
			if file != "" {
				paths = append(paths, file)
			}
			var stop int
			stop, historyErr = checkpointChange(ctx, root, base, at, position, paths...)
			first = max(first, stop)
		}
		var covered bool
		if proven {
			covered, err = evidence.completeCheckpoint(ctx, saved, position, i)
			if err != nil {
				return "", err
			}
		}
		if !covered {
			if i < first || i > last {
				continue
			}
			invalid, err := stable.invalidated(newTreeAt(ctx, root, at), reaches, bound)
			if err != nil || historyErr != nil {
				return "", errors.Join(err, historyErr)
			}
			if invalid {
				continue
			}
		}
		switch {
		case covered:
		case at == current && clean:
			covered, err = evidence.checkpointCovered(ctx, root, at, bound)
			if err == nil {
				var now string
				now, clean, err = gitauthority.CleanHead(ctx, root)
				if !clean || now != at {
					return "", err
				}
			}
		default:
			covered, err = evidence.historicalCoverage(ctx, trunk, at, bound)
		}
		if err != nil || historyErr != nil {
			return "", errors.Join(err, historyErr)
		}
		if covered {
			refs, err := gitauthority.Query(ctx, root, "rev-parse", ref, "refs/remotes/origin/main")
			if err != nil || !slices.Equal(strings.Fields(string(refs)), []string{head, base}) {
				return "", err
			}
			for file, old := range snapshot {
				now, err := os.Stat(file)
				if err != nil || !fsatomic.SameFileVersion(old, now) {
					return "", err
				}
			}
			return at, nil
		}
	}
	return "", nil
}

// checkpointChange returns the first older revision where a disqualifying
// input might differ. The first-parent list runs from newest to oldest.
func checkpointChange(ctx context.Context, root, base, at string, position map[string]int, paths ...string) (int, error) {
	args := []string{"log", "-1", "--first-parent", "--diff-merges=first-parent", "--no-renames", "--format=%H", base + ".." + at, "--"}
	log, err := gitauthority.Query(ctx, root, append(args, paths...)...)
	if err != nil {
		return 0, err
	}
	if j, ok := position[strings.TrimSpace(string(log))]; ok {
		return j + 1, nil
	}
	return len(position), nil
}

// checkpointEvidence shares the test records and live inputs across the
// historical search. Only the candidate source varies by revision.
type checkpointEvidence struct {
	results    map[string]plan.TestResult
	reaches    map[string]plan.TestReach
	machine    string
	digest     func() (string, error)
	dataChange dataCheck
}

// checkpointBounds narrows the per-test search using committed declarations
// from known lane packages. A missing result excludes every revision with
// that declaration. A result for an untouched test excludes revisions older
// than the result. Neither inference awards coverage or excludes a saved run.
func (e checkpointEvidence) checkpointBounds(tree treeAt, base string, edits []string, position map[string]int, stable checkpointTests) (int, int, error) {
	results := e.results
	touched := map[string]bool{}
	for _, file := range edits {
		touched[file] = true
	}
	lanes := map[string]CycleLane{}
	for _, l := range retestLanes(tree.ctx) {
		lanes[l.name] = l.cycle(retestRun)
	}
	packages := map[string]map[string]CycleLane{}
	for key, result := range results {
		lane, required := lanes[result.Lane]
		pkg, _, named := strings.Cut(key, " ")
		dir, local := strings.CutPrefix(pkg, "overgo/")
		if required && named && local {
			if packages[dir] == nil {
				packages[dir] = map[string]CycleLane{}
			}
			packages[dir][lane.Name] = lane
		}
	}
	var files []string
	for dir := range packages {
		tests, err := tree.testFiles(dir)
		if err != nil {
			return 0, 0, err
		}
		files = append(files, tests...)
	}
	if err := tree.prefetch(files); err != nil {
		return 0, 0, err
	}
	first, last := 0, len(position)-1
	build := tree.buildContext(nil)
	for _, file := range files {
		dir := path.Dir(file)
		for _, lane := range packages[dir] {
			reads, err := lane.readsFileIn(build, dir, path.Base(file))
			if err != nil {
				return 0, 0, err
			}
			if !reads {
				continue
			}
			parsed, err := tree.syntax(file)
			if err != nil {
				return 0, 0, err
			}
			for _, decl := range parsed.Decls {
				fn, ok := decl.(*ast.FuncDecl)
				if !ok || fn.Recv != nil || !lane.names(fn.Name.Name) {
					continue
				}
				key := plan.PassedTest("overgo/"+dir, fn.Name.Name)
				result := results[key]
				if !e.hasCheckpointResult(key) {
					if !touched[file] {
						return last + 1, last, nil
					}
					stop, err := checkpointChange(tree.ctx, tree.root, base, tree.at, position, file)
					if err != nil {
						return 0, 0, err
					}
					first = max(first, stop)
					break
				}
				if result.Lane == lane.Name && !touched[file] {
					stable[result.Commit] = append(stable[result.Commit], requiredTest{"./" + dir, key})
					if at, known := position[result.Commit]; known {
						last = min(last, at)
					}
				}
			}
			if first > last {
				return first, last, nil
			}
		}
	}
	return first, last, nil
}

func (e checkpointEvidence) hasCheckpointResult(key string) bool {
	result := e.results[key]
	reach, recorded := e.reaches[key]
	return !result.Ended.IsZero() && !result.Failed && !result.Yielded && worklease.ValidCommit(result.Commit) &&
		(result.Reads != nil || result.DataDigest != "") && runMismatch(key, reach, recorded, e.machine, result) == "" && e.dataChange.holds(result)
}

// outstanding rules out a revision only while too few individual results
// have arrived to discharge the recorded debt. A newer result can trigger
// the normal proof again. The count itself never establishes coverage.
func outstanding(names []string, position map[string]int, start, end int, owed map[string]plan.LaneOwed, results map[string]plan.TestResult) bool {
	for _, name := range names {
		lane := owed[name]
		at, ok := position[lane.Commit]
		if !ok || at < start || at > end || lane.Owed <= 0 || lane.Read.IsZero() {
			continue
		}
		left := lane.Owed
		for _, result := range results {
			if result.Lane == name && result.Ended.After(lane.Read) {
				left--
				if left == 0 {
					break
				}
			}
		}
		if left > 0 {
			return true
		}
	}
	return false
}

// completeCheckpoint validates the inputs of the last whole pass. No
// later partial result supplies evidence for an earlier revision.
func (e checkpointEvidence) completeCheckpoint(ctx context.Context, saved plan.LaneCheckpoint, position map[string]int, start int) (bool, error) {
	lanes := retestLanes(ctx)
	if len(lanes) == 0 || len(lanes) != len(saved.Data) || saved.Machine == "" || saved.Machine != e.machine {
		return false, nil
	}
	for _, result := range e.results {
		if result.Failed && !result.Yielded {
			if at, ok := position[result.Commit]; !ok || at >= start {
				return false, nil
			}
		}
	}
	var digest string
	for _, lane := range lanes {
		data, ok := saved.Data[lane.name]
		if !ok || plan.BarredFromData(lane.tags) != (data == "") {
			return false, nil
		}
		if data != "" && digest != "" && data != digest {
			return false, nil
		}
		if data != "" {
			digest = data
		}
	}
	if digest == "" {
		return true, nil
	}
	current, err := e.digest()
	return current == digest, err
}

func (e checkpointEvidence) historicalCoverage(ctx context.Context, trunk processlock.Trunk, at string, bound func(string, string, string)) (bool, error) {
	scratch, err := os.MkdirTemp("", "overgo-checkpoint-")
	if err != nil {
		return false, err
	}
	defer os.RemoveAll(scratch)
	tree := filepath.Join(scratch, "tree")
	remove, err := gitauthority.DetachedCheckout(ctx, trunk.Checkout(), tree, at)
	if err != nil {
		return false, err
	}
	ok, err := e.checkpointCovered(ctx, tree, at, bound)
	return ok, errors.Join(err, remove())
}

type requiredTest struct{ pkg, key string }
type checkpointTests map[string][]requiredTest

func (byBase checkpointTests) bases() []string {
	bases := make([]string, 0, len(byBase))
	for base := range byBase {
		bases = append(bases, base)
	}
	slices.SortFunc(bases, func(a, b string) int {
		return cmp.Or(cmp.Compare(len(byBase[b]), len(byBase[a])), strings.Compare(a, b))
	})
	return bases
}

// invalidated can disprove a candidate before discovery. Only declarations
// present throughout the range participate. Compare the committed versions
// of modified Go files with the same token comparison as changesSince.
// Other edits go to the full check. Report any unreadable history.
func (byBase checkpointTests) invalidated(tree treeAt, reaches map[string]plan.TestReach, bound func(string, string, string)) (bool, error) {
	for _, base := range byBase.bases() {
		if base == tree.at {
			continue
		}
		diff, err := gitauthority.Query(tree.ctx, tree.root, "diff", "--no-renames", "--diff-filter=M", "--name-only", "-z", base, tree.at, "--", "*.go", ":(exclude)*_test.go")
		if err != nil {
			return false, err
		}
		if len(diff) == 0 {
			continue
		}
		files := strings.Split(strings.TrimSuffix(string(diff), "\x00"), "\x00")
		before := newTreeAt(tree.ctx, tree.root, base)
		if err := errors.Join(before.prefetch(files), tree.prefetch(files)); err != nil {
			return false, err
		}
		functions := map[string]bool{}
		for _, file := range files {
			if repoanalysis.Testdata(file) {
				continue
			}
			old, beforeErr := before.read(file)
			next, afterErr := tree.read(file)
			if err := errors.Join(beforeErr, afterErr); err != nil {
				return false, err
			}
			edit, err := tree.edit(file, old, next)
			if err != nil {
				return false, err
			}
			for _, name := range edit.functions {
				functions[name] = true
			}
		}
		if byBase.missed(base, functions, reaches, bound) {
			return true, nil
		}
	}
	return false, nil
}

func (byBase checkpointTests) missed(base string, functions map[string]bool, reaches map[string]plan.TestReach, bound func(string, string, string)) bool {
	missed := false
	seen := map[[2]string]bool{}
	for _, test := range byBase[base] {
		reach := reaches[test.key]
		if reach.Spawns {
			continue
		}
		named := 0
		for function := range reach.Functions() {
			named++
			if functions[function] {
				file, _, _ := strings.Cut(function, " ")
				pair := [2]string{test.pkg, file}
				if !seen[pair] {
					bound(test.pkg, test.key, file)
					seen[pair] = true
				}
				missed = true
			}
		}
		if named != len(reach.Executed) {
			return true
		}
	}
	return missed
}

// checkpointCovered uses the same inventory and executed reach as the re-test.
// A yielded lane may leave complete individual passes. A declared inapplicability
// excludes one test only while its evidence still holds in that lane. A lane
// entirely without passes is never covered.
func (e checkpointEvidence) checkpointCovered(ctx context.Context, tree, at string, bound func(string, string, string)) (bool, error) {
	results := e.results
	all, err := lanesOf(ctx, tree)
	if err != nil {
		return false, err
	}
	// Collect the complete required set before checking any reach. This
	// bounds the historical search even when the first result is missing.
	byBase := checkpointTests{}
	covered, passed := true, false
	for _, lane := range retestCycles(all) {
		lanePassed := false
		for _, pkg := range lane.Packages {
			names, err := lane.Tests(tree, pkg)
			if err != nil {
				return false, err
			}
			for _, name := range names {
				key := plan.PassedTest("overgo/"+strings.TrimPrefix(pkg, "./"), name)
				result := results[key]
				bound(pkg, key, "")
				if result.Lane != lane.Name || !e.hasCheckpointResult(key) {
					covered = false
					continue
				}
				byBase[result.Commit] = append(byBase[result.Commit], requiredTest{pkg, key})
				lanePassed = lanePassed || result.Passed()
			}
		}
		if len(lane.Packages) > 0 && !lanePassed {
			covered = false
		}
		passed = passed || lanePassed
	}
	if !covered || !passed {
		return false, nil
	}
	for base := range byBase {
		if base != at {
			common, err := gitauthority.Matches(ctx, tree, "merge-base", base, at)
			if err != nil || strings.TrimSpace(string(common)) != base {
				return false, err
			}
		}
	}
	// A carried pass on the most common base is cheap to disprove when
	// a function it executed changed. Only the full re-test rule can prove it.
	target := newTreeAt(ctx, tree, "")
	target.reject = func(base string, direct codeChanges) bool {
		return byBase.missed(base, direct.functions, e.reaches, bound)
	}
	changes := changesAt(target)
	index := lanesIndexed(ctx, tree, target.readers, all)
	judge := recordedReach(changes, e.reaches, e.machine)
	holds := ownFunctionHolds(holdsOver(index, tree, results, e.dataChange, changedPaths(changes), judge, target.readers), changes, results)
	for _, base := range byBase.bases() {
		for _, test := range byBase[base] {
			standing := holds(results[test.key].Lane, test.pkg, test.key)
			if !standing.Holds || standing.Fallback != "" && standing.Fallback != fallbackSpawns {
				return false, nil
			}
		}
	}
	kept := plan.HeldTests(tree)
	for key, result := range results {
		if result.Failed && !result.Yielded && !strings.HasPrefix(key, plan.LaneTest("")) && kept(key) {
			if holds(result.Lane, moduleRelativePackage(key), key).Holds {
				return false, nil
			}
		}
	}
	return true, nil
}
