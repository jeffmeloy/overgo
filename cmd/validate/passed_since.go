package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
)

// gitSince is whether, in the repository at root, the commit later is earlier or one descending from it (git merge-base
// --is-ancestor), each pair asked once; a pair git cannot read reads as no.
func gitSince(ctx context.Context, root string) func(earlier, later string) bool {
	answers := map[[2]string]bool{}
	return func(earlier, later string) bool {
		pair := [2]string{earlier, later}
		if answer, read := answers[pair]; read {
			return answer
		}
		_, err := gitauthority.Query(ctx, root, "merge-base", "--is-ancestor", earlier, later)
		answers[pair] = earlier == later || err == nil
		return answers[pair]
	}
}

// answerPassedSince answers -passed-since: the commit named, resolved in the repository at root, against the results the
// trunk keeps (testsPassedSince), each pass asked whether it still stands there (landing.CurrentPasses).
func answerPassedSince(ctx context.Context, output io.Writer, root, named string, tests []string) error {
	commit, err := gitauthority.Query(ctx, root, "rev-parse", "--verify", named+"^{commit}")
	if err != nil {
		return fmt.Errorf("-passed-since %s names no commit: %w", named, err)
	}
	trunk, err := processlock.TrunkOf(ctx, root)
	if err != nil {
		return err
	}
	results, err := plan.ReadTestResults(trunk)
	if err != nil {
		return err
	}
	current, err := landing.CurrentPasses(ctx, root, trunk, results)
	if err != nil {
		return err
	}
	return testsPassedSince(output, results, strings.TrimSpace(string(commit)), tests, gitSince(ctx, root), current)
}

// answerLanesPassedAt answers -lanes-passed-at: the commit named, resolved in the repository at root, against the results
// the trunk keeps (lanesPassedAt), each judged by the one rule (landing.CurrentTestsAt) from its commit to the one named.
func answerLanesPassedAt(ctx context.Context, output io.Writer, root, named string) error {
	commit, err := gitauthority.Query(ctx, root, "rev-parse", "--verify", named+"^{commit}")
	if err != nil {
		return fmt.Errorf("-lanes-passed-at %s names no commit: %w", named, err)
	}
	at, since := strings.TrimSpace(string(commit)), gitSince(ctx, root)
	trunk, err := processlock.TrunkOf(ctx, root)
	if err != nil {
		return err
	}
	results, err := plan.ReadTestResults(trunk)
	if err != nil {
		return err
	}
	// A result is evidence for the commit named only when it was kept there or at a commit before it, and it is judged
	// by the one rule a run reads, at that commit (SQA-672: without the executed-reach judge, 89 of 141 models tests the
	// re-test had left out as current at 860234b5a read as not current here).
	before := map[string]plan.TestResult{}
	for key, result := range results {
		if since(result.Commit, at) {
			before[key] = result
		}
	}
	// The lanes, their tests and the rule's reads are those the commit holds, read from a checkout of it: each run had
	// kept every lane's tests beside the results for this question alone (lane_inventory.json), and the rule had read
	// each file it judges by a git show of the commit, tens of thousands of them, for minutes (SQA-686).
	scratch, err := os.MkdirTemp("", "overgo-lanes-at-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(scratch)
	tree := filepath.Join(scratch, "tree")
	remove, err := gitauthority.DetachedCheckout(ctx, root, tree, at)
	if err != nil {
		return err
	}
	current, err := landing.CurrentTestsAt(ctx, tree, "", trunk, before)
	if err != nil {
		return errors.Join(err, remove())
	}
	lanes, err := landing.RetestLanes(ctx, tree)
	if err != nil {
		return errors.Join(err, remove())
	}
	return errors.Join(lanesPassedAt(output, tree, lanes, at, current), remove())
}

// lanesPassedAt answers, from the results the lanes keep (plan.RecordEachTestResult), whether the slow tests passed at commit
// (slow-whole): each lane's tests, as the lane lists each of its packages' in the checkout of the commit at tree, passed
// and current there. It says each lane's answer on output, and is an error naming every lane that does not pass.
func lanesPassedAt(output io.Writer, tree string, lanes []landing.CycleLane, commit string, current func(lane, pkg, key string) bool) error {
	var other []string
	for _, lane := range lanes {
		if len(lane.Packages) == 0 {
			fmt.Fprintf(output, "%s: nothing to run at %.12s\n", lane.Name, commit)
			continue
		}
		passed, not := 0, 0
		for _, pkg := range lane.Packages {
			names, err := lane.Tests(tree, pkg)
			if err != nil {
				fmt.Fprintf(output, "%s %s: its tests cannot be listed: %v\n", lane.Name, pkg, err)
				not++
			}
			for _, name := range names {
				if current(lane.Name, pkg, testKey(pkg, name)) {
					passed++
				} else {
					not++
				}
			}
		}
		fmt.Fprintf(output, "%s: %d listed tests passed and current at %.12s, %d not\n", lane.Name, passed, commit, not)
		if not > 0 || passed == 0 {
			other = append(other, lane.Name)
		}
	}
	if len(other) > 0 {
		return fmt.Errorf("-lanes-passed-at %.12s: %d lanes hold results that are not passes current there: %s", commit, len(other), strings.Join(other, ", "))
	}
	return nil
}

// testsPassedSince answers, from the results the lanes and the landings keep (plan.RecordEachTestResult), whether each test
// named <package>.<Test> last passed at commit or at one descending from it (since) and its pass still stands, nothing
// it ran, read or ran on having changed (current): it says each test's last result on output, and is an error naming the tests with no pass since, so a step whose evidence is the slow tests' asks the
// tool that keeps their records (passes-query). flash-bound-read/read's check had been an awk over the lanes' log, which
// the gate's candidate checkout does not hold and whose lines it read wrongly three times (SQA-453).
func testsPassedSince(output io.Writer, results map[string]plan.TestResult, commit string, tests []string, since func(earlier, later string) bool, current func(pkg, test string) bool) error {
	if commit == "" || len(tests) == 0 {
		return errors.New("usage: validate -passed-since <commit> <package>.<Test>...")
	}
	var missing []string
	for _, named := range tests {
		at := strings.LastIndex(named, ".")
		if at <= 0 || !strings.HasPrefix(named[at+1:], "Test") {
			return fmt.Errorf("-passed-since: %q names no test as <package>.<Test>", named)
		}
		result, held := results[plan.PassedTest(named[:at], named[at+1:])]
		switch {
		case !held:
			fmt.Fprintf(output, "%s: no result kept\n", named)
			missing = append(missing, named)
		case result.Yielded:
			fmt.Fprintf(output, "%s: yielded at %.12s on %s\n", named, result.Commit, result.Ended.Format("2006-01-02 15:04"))
			missing = append(missing, named)
		case result.Failed:
			fmt.Fprintf(output, "%s: failed at %.12s on %s\n", named, result.Commit, result.Ended.Format("2006-01-02 15:04"))
			missing = append(missing, named)
		case result.Inapplicable:
			fmt.Fprintf(output, "%s: declared inapplicable at %.12s on %s\n", named, result.Commit, result.Ended.Format("2006-01-02 15:04"))
			missing = append(missing, named)
		case !since(commit, result.Commit):
			fmt.Fprintf(output, "%s: last passed at %.12s on %s, before %.12s\n", named, result.Commit, result.Ended.Format("2006-01-02 15:04"), commit)
			missing = append(missing, named)
		case !current(named[:at], named[at+1:]):
			fmt.Fprintf(output, "%s: passed at %.12s on %s, and what it ran, read or ran on has changed since\n", named, result.Commit, result.Ended.Format("2006-01-02 15:04"))
			missing = append(missing, named)
		default:
			fmt.Fprintf(output, "%s: passed at %.12s on %s\n", named, result.Commit, result.Ended.Format("2006-01-02 15:04"))
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("-passed-since %.12s: no current pass kept at it or after it for %s", commit, strings.Join(missing, ", "))
	}
	return nil
}
