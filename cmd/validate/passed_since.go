package main

import (
	"context"
	"errors"
	"fmt"
	"io"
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
// the trunk keeps (landing.LanesPassedAt), each judged by the one rule (landing.CurrentTestsAt) from its commit to the one named.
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
	return landing.CheckCommittedLanes(ctx, output, trunk, at, before)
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
