package landing

import (
	"cmp"
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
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
	results, err := plan.ReadTestResults(trunk)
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
	changed := editedPackages(slices.Collect(strings.SplitSeq(string(edited), "\x00")))
	position := map[string]int{}
	for i, at := range commits {
		position[at] = i
	}
	first, last := 0, len(commits)-1
	for i, at := range commits {
		if i > last {
			break
		}
		if i < first {
			continue
		}
		// A directly changed function rules out all earlier candidates that
		// hold both that version and the same test. Stop skipping at either
		// file's previous version. Report a failed history read.
		var historyErr error
		bound := func(pkg string, result plan.TestResult, file string) {
			if j, ok := position[result.Commit]; ok && !changed[pkg] {
				last = min(last, j)
			}
			if file == "" || first > last || historyErr != nil {
				return
			}
			testFiles := ":(glob)" + strings.TrimPrefix(pkg, "./") + "/*_test.go"
			log, err := gitauthority.Query(ctx, root, "log", "-1", "--first-parent", "--diff-merges=first-parent", "--no-renames", "--format=%H", base+".."+at, "--", file, testFiles)
			if err != nil {
				historyErr = err
				return
			}
			if j, ok := position[strings.TrimSpace(string(log))]; ok {
				first = max(first, j+1)
			}
		}
		if i > 0 {
			only, err := PlanOnlyCommit(ctx, root, commits[i-1])
			if err != nil {
				return "", err
			}
			if only {
				continue
			}
		}
		var covered bool
		if at == current && clean {
			covered, err = checkpointCovered(ctx, root, at, trunk, results, bound)
			if err == nil {
				var now string
				now, clean, err = gitauthority.CleanHead(ctx, root)
				if !clean || now != at {
					return "", err
				}
			}
		} else {
			covered, err = historicalCoverage(ctx, trunk, at, results, bound)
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
				if err != nil || !os.SameFile(old, now) || !old.ModTime().Equal(now.ModTime()) {
					return "", err
				}
			}
			return at, nil
		}
	}
	return "", nil
}

func historicalCoverage(ctx context.Context, trunk processlock.Trunk, at string, results map[string]plan.TestResult, bound func(string, plan.TestResult, string)) (bool, error) {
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
	ok, err := checkpointCovered(ctx, tree, at, trunk, results, bound)
	return ok, errors.Join(err, remove())
}

// checkpointCovered uses the same inventory and executed reach as the re-test.
// A yielded lane may leave complete individual passes. A declared inapplicability
// excludes one test only while its evidence still holds in that lane. A lane
// entirely without passes is never covered.
func checkpointCovered(ctx context.Context, tree, at string, trunk processlock.Trunk, results map[string]plan.TestResult, bound func(string, plan.TestResult, string)) (bool, error) {
	lanes, err := RetestLanes(ctx, tree)
	if err != nil {
		return false, err
	}
	// Collect the complete required set before checking any reach. This
	// bounds the historical search even when the first result is missing.
	type requiredTest struct{ pkg, key string }
	byBase := map[string][]requiredTest{}
	covered, passed := true, false
	for _, lane := range lanes {
		lanePassed := false
		for _, pkg := range lane.Packages {
			names, err := lane.Tests(tree, pkg)
			if err != nil {
				return false, err
			}
			for _, name := range names {
				key := plan.PassedTest("overgo/"+strings.TrimPrefix(pkg, "./"), name)
				result := results[key]
				bound(pkg, result, "")
				if result.Ended.IsZero() || result.Lane != lane.Name || result.Failed || result.Yielded || !worklease.ValidCommit(result.Commit) || result.Reads == nil && result.DataDigest == "" {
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
	var bases []string
	for base := range byBase {
		if base != at {
			common, err := gitauthority.Matches(ctx, tree, "merge-base", base, at)
			if err != nil || strings.TrimSpace(string(common)) != base {
				return false, err
			}
		}
		bases = append(bases, base)
	}
	// A carried pass on the most common base is cheap to disprove when
	// a function it executed changed. Only the full re-test rule can prove it.
	slices.SortFunc(bases, func(a, b string) int {
		return cmp.Or(cmp.Compare(len(byBase[b]), len(byBase[a])), strings.Compare(a, b))
	})
	reaches, err := plan.ReadTestReach(trunk)
	if err != nil {
		return false, err
	}
	target := newTreeAt(ctx, tree, "")
	target.reject = func(base string, direct codeChanges) bool {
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
				if direct.functions[function] {
					file, _, _ := strings.Cut(function, " ")
					pair := [2]string{test.pkg, file}
					if !seen[pair] {
						bound(test.pkg, results[test.key], file)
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
	holds, err := resultsIn(target, trunk, results)
	if err != nil {
		return false, err
	}
	for _, base := range bases {
		for _, test := range byBase[base] {
			ok, fallback := holds(results[test.key].Lane, test.pkg, test.key)
			if !ok || fallback != "" && fallback != fallbackSpawns {
				return false, nil
			}
		}
	}
	kept := plan.HeldTests(tree)
	for key, result := range results {
		if result.Failed && !result.Yielded && !strings.HasPrefix(key, plan.LaneTest("")) && kept(key) {
			if ok, _ := holds(result.Lane, moduleRelativePackage(key), key); ok {
				return false, nil
			}
		}
	}
	return true, nil
}
