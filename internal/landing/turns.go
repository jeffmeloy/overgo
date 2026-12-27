package landing

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/fsatomic"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
)

// repositoryKey names the repository the checkout at dir belongs to by its git directory, the same from every worktree
// of it (the trunk's checkout, a landing's worktree, the lanes checkout); empty, said, where git names none, which
// makes the turns those of every such checkout.
func repositoryKey(dir string) string {
	common, err := gitauthority.Query(context.Background(), dir, "rev-parse", "--path-format=absolute", "--git-common-dir")
	if err != nil {
		log.Printf("landing: %s is in no repository git names, so its commit-attempt turns are every such checkout's: %v", dir, err)
		return ""
	}
	sum := sha256.Sum256([]byte(filepath.Clean(strings.TrimSpace(string(common)))))
	return hex.EncodeToString(sum[:6])
}

// AttemptTurnsOf begins the names of the commit-attempt turns of the repository the checkout at dir belongs to, which
// work no one waits on of that repository waits for (processcontrol.BackgroundEnvironment): the turns are the
// repository's, so a landing of a fixture repository, in a test or a preflight, never pauses the trunk's re-test, as
// go test ./internal/landing run by hand did on 2026-12-06 (SQA-656).
func AttemptTurnsOf(dir string) string {
	return processcontrol.AttemptTurnPrefix + repositoryKey(dir) + ":"
}

// HoldAttemptTurn takes this process's commit-attempt turn (AttemptTurnsOf) of the repository the checkout at dir
// belongs to for the commit attempt of reference, held until the function it returns is called: work no one waits on
// starts nothing new while any is held.
func HoldAttemptTurn(dir, reference string, log io.Writer) (func() error, error) {
	return processcontrol.TakeTurn(AttemptTurnsOf(dir)+strconv.Itoa(os.Getpid()), "the commit attempt of "+reference, log)
}

// LanesDue identifies the newest code commit for the background runner.
type LanesDue struct {
	Commit string `json:"commit"`
}

// NameLanesDue publishes the next commit while the gate still holds priority.
func NameLanesDue(trunk processlock.Trunk, commit string) error {
	path, err := processlock.LanesDue.Place(trunk)
	if err != nil {
		return err
	}
	return jsonfile.Write(path, LanesDue{Commit: commit}, clioptions.PrivateFileMode)
}

// LanesRun is one run of the lanes: the commit it ran at, the runner's process by its id and start
// (processcontrol.Running), when it began, and, once it ended, when and how.
type LanesRun struct {
	Commit  string    `json:"commit"`
	Runner  string    `json:"runner"`
	Process int       `json:"process"`
	Start   int64     `json:"process_start,omitempty"`
	Began   time.Time `json:"began"`
	Ended   time.Time `json:"ended,omitzero"`
	How     string    `json:"how,omitempty"`
}

// Completed says the run reached a verdict at its commit: it passed or did not pass, neither yielding nor ending without
// one.
func (run LanesRun) Completed() bool {
	return !run.Ended.IsZero() && (run.How == RetestPassed || strings.HasPrefix(run.How, RetestFailed))
}

// RequirePassingSweep checks all tests discovered for the command's
// checkout. Evaluation and training share the full lane set. An earlier
// run yielding to a newer commit can leave a complete set of individual
// passes, but a yield never supplies a pass or changes a release receipt.
func RequirePassingSweep(ctx context.Context, root string) (string, error) {
	trunk, err := processlock.TrunkOf(ctx, root)
	if err != nil {
		return "", err
	}
	const ask = "ask for the re-test first (go run ./cmd/loop -lanes-revive)"
	var due LanesDue
	if err := jsonfile.Decode(processlock.LanesDue.Path(trunk), &due); err != nil {
		return "", fmt.Errorf("landing: no re-test is on record for %s, %s: %w", trunk.Checkout(), ask, err)
	}
	var last LanesRun
	if err := jsonfile.Decode(processlock.LanesRun.Path(trunk), &last); err != nil {
		return "", fmt.Errorf("landing: the re-test due at %.12s has no run on record, %s: %w", due.Commit, ask, err)
	}
	yielded := strings.HasPrefix(last.How, RetestYielded) && last.Commit != due.Commit
	switch {
	case last.Ended.IsZero():
		return "", fmt.Errorf("landing: the re-test at %.12s has no end on record, %s", last.Commit, ask)
	case last.How != RetestPassed && !yielded:
		return "", fmt.Errorf("landing: the re-test at %.12s is no pass, %s: %s", last.Commit, ask, last.How)
	}
	head, err := due.check(ctx, trunk, root, last)
	if errors.Is(err, errStaleLanes) {
		return "", fmt.Errorf("landing: %w, %s", err, ask)
	}
	if err != nil {
		return "", err
	}
	// Discovery and data verification can span another landing. Never
	// authorize the new checkout with the previous checkout's decision.
	now, clean, err := gitauthority.CleanHead(ctx, root)
	if err != nil {
		return "", err
	}
	var current LanesDue
	var run LanesRun
	if err := errors.Join(jsonfile.Decode(processlock.LanesDue.Path(trunk), &current), jsonfile.Decode(processlock.LanesRun.Path(trunk), &run)); err != nil {
		return "", err
	}
	if !clean || now != head || current != due || run != last {
		return "", fmt.Errorf("landing: checkout or re-test changed during verification, %s", ask)
	}
	return head, context.Cause(ctx)
}

// check admits only the swept code and every test its checkout still requires.
func (due LanesDue) check(ctx context.Context, trunk processlock.Trunk, root string, last LanesRun) (string, error) {
	head, clean, err := gitauthority.CleanHead(ctx, root)
	if err != nil {
		return "", err
	}
	if !clean {
		return "", errors.New("landing: verifying worktree is dirty, commit or remove every change before using the re-test")
	}
	if head != due.Commit {
		if _, err := gitauthority.Query(ctx, root, "merge-base", "--is-ancestor", due.Commit, head); err != nil {
			return "", fmt.Errorf("landing: %.12s does not descend from the re-test at %.12s: %w", head, due.Commit, err)
		}
		later, err := gitauthority.Query(ctx, root, "rev-list", due.Commit+".."+head)
		if err != nil {
			return "", err
		}
		for commit := range strings.FieldsSeq(string(later)) {
			only, err := PlanOnlyCommit(ctx, root, commit)
			if err != nil {
				return "", err
			}
			if !only {
				return "", fmt.Errorf("landing: unlanded code at %.12s is outside the re-test at %.12s, use the swept checkout", commit, due.Commit)
			}
		}
	}
	if last.How == RetestPassed {
		results, err := due.results(ctx, trunk, last.Commit)
		if err != nil {
			return "", err
		}
		return head, checkLaneResults(ctx, io.Discard, root, head, trunk, results)
	}
	return head, due.checkAfterYield(ctx, trunk, root, head, last.Commit)
}

// CommitSince is whether, in the repository at root, the commit later is earlier or one descending from it (git merge-base
// --is-ancestor), each pair asked once; a pair git cannot read reads as no.
func CommitSince(ctx context.Context, root string) func(earlier, later string) bool {
	answers := map[[2]string]bool{}
	return func(earlier, later string) bool {
		pair := [2]string{earlier, later}
		if answer, read := answers[pair]; read {
			return answer
		}
		if !gitauthority.ValidObjectID(earlier) || !gitauthority.ValidObjectID(later) {
			return false
		}
		if earlier == later {
			return true
		}
		_, err := gitauthority.Query(ctx, root, "merge-base", "--is-ancestor", earlier, later)
		answers[pair] = err == nil
		return answers[pair]
	}
}

// After a yield require positive identity evidence for every discovered
// test, including unaffected siblings. A missing profile cannot establish
// which machine ran a test. Concurrent publication invalidates the read.
func (due LanesDue) checkAfterYield(ctx context.Context, trunk processlock.Trunk, root, head, swept string) error {
	records := []string{processlock.TestResults.Path(trunk), processlock.TestReach.Path(trunk)}
	var before []os.FileInfo
	for _, path := range records {
		info, err := os.Stat(path)
		if err != nil {
			return errors.Join(errStaleLanes, err)
		}
		before = append(before, info)
	}
	results, err := due.results(ctx, trunk, swept)
	if err != nil {
		return err
	}
	reaches, err := plan.ReadTestReach(trunk)
	if err != nil {
		return err
	}
	current, err := CurrentTestsAt(ctx, root, "", trunk, results)
	if err != nil {
		return err
	}
	since := CommitSince(ctx, root)
	var checked []plan.TestResult
	covered := func(lane, pkg, key string) bool {
		result, reach := results[key], reaches[key]
		if result.Lane != lane || result.Ended.IsZero() || result.Yielded || reach.Machine == "" ||
			reach.Commit != result.Commit || !since(result.Commit, due.Commit) || !current(lane, pkg, key) {
			return false
		}
		checked = append(checked, result)
		return true
	}
	if err := checkDiscovered(ctx, io.Discard, root, head, covered); err != nil {
		return err
	}
	if len(checked) == 0 {
		return errStaleLanes
	}
	// Discovery can take longer than a checkpoint replacement. Discard
	// the earlier data cache before accepting a complete set of results.
	recheck := matchingData(sync.OnceValues(plan.CurrentDataDigest))
	for _, result := range checked {
		if reason := recheck(result); reason != "" {
			return fmt.Errorf("%w: %s", errStaleLanes, reason)
		}
	}
	for i, path := range records {
		info, err := os.Stat(path)
		if err != nil || !fsatomic.SameFileVersion(before[i], info) {
			return errors.Join(errStaleLanes, err)
		}
	}
	return nil
}

// CheckCommittedLanes checks a sweep against the tree a runner checks out.
// Work in progress belongs to the caller of RequirePassingSweep alone.
func CheckCommittedLanes(ctx context.Context, output io.Writer, trunk processlock.Trunk, commit string, results map[string]plan.TestResult) error {
	root := trunk.Checkout()
	head, clean, err := gitauthority.CleanHead(ctx, root)
	if err != nil {
		return err
	}
	if clean && head == commit {
		return checkLaneResults(ctx, output, root, commit, trunk, results)
	}
	scratch, err := os.MkdirTemp("", "overgo-lanes-at-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(scratch)
	tree := filepath.Join(scratch, "tree")
	remove, err := gitauthority.DetachedCheckout(ctx, root, tree, commit)
	if err != nil {
		return err
	}
	return errors.Join(checkLaneResults(ctx, output, tree, commit, trunk, results), remove())
}

func checkLaneResults(ctx context.Context, output io.Writer, root, commit string, trunk processlock.Trunk, results map[string]plan.TestResult) error {
	current, err := CurrentTestsAt(ctx, root, "", trunk, results)
	if err != nil {
		return err
	}
	return checkDiscovered(ctx, output, root, commit, current)
}

func checkDiscovered(ctx context.Context, output io.Writer, root, commit string, current func(lane, pkg, key string) bool) error {
	lanes, err := RetestLanes(ctx, root)
	if err != nil {
		return err
	}
	return LanesPassedAt(output, root, lanes, commit, current)
}

// results requires a recorded sweep on this line of development. A later
// landing keeps only results that still hold when checked against its tree.
func (due LanesDue) results(ctx context.Context, trunk processlock.Trunk, swept string) (map[string]plan.TestResult, error) {
	results, err := plan.ReadTestResults(trunk)
	if err != nil || swept != "" && swept == due.Commit {
		return results, err
	}
	if len(results) > 0 && gitauthority.ValidObjectID(swept) && gitauthority.ValidObjectID(due.Commit) {
		base, err := gitauthority.Matches(ctx, trunk.Checkout(), "merge-base", swept, due.Commit)
		if err != nil {
			return nil, err
		}
		if strings.TrimSpace(string(base)) == swept {
			return results, nil
		}
	}
	return nil, fmt.Errorf("the re-test last ran at %.12s and is due at %.12s: %w", swept, due.Commit, errStaleLanes)
}

// NeedsRun reopens expired results on request and keeps a failed verdict until a new landing.
func (due LanesDue) NeedsRun(ctx context.Context, trunk processlock.Trunk, last LanesRun) (bool, error) {
	if !last.Completed() {
		return true, nil
	}
	if last.How != RetestPassed {
		return last.Commit != due.Commit, nil
	}
	results, err := due.results(ctx, trunk, last.Commit)
	if err == nil {
		err = CheckCommittedLanes(ctx, io.Discard, trunk, due.Commit, results)
	}
	if errors.Is(err, errStaleLanes) {
		return true, nil
	}
	return false, err
}

// LanesRunnerLock is the lock in each runner's directory (processlock.LanesRunner): the start that makes the directory
// holds it from the directory's making and passes it to the runner it starts, which keeps it while it runs.
const LanesRunnerLock = "runner.lock"

// LanesStalled names the commit the re-test owes and nothing is left to run: a commit is due with no current verdict
// (processlock.LanesDue, processlock.LanesRun), no runner runs or is being started (each holds the lock of its own
// directory, LanesRunnerLock), and no process holds the lanes. It is empty where
// the re-test is caught up, runs, or waits on a holder. A runner the machine's stop or a kill ended left its commit due
// with no runner until the next landing: 48 and 40 minutes on 2026-12-18 and 19, 199 tests owed (SQA-926). The locks
// are asked for without waiting and let go at once, so the question changes nothing and starts no work.
func LanesStalled(ctx context.Context, trunk processlock.Trunk) (commit string, err error) {
	var due LanesDue
	if err := jsonfile.Decode(processlock.LanesDue.Path(trunk), &due); errors.Is(err, fs.ErrNotExist) {
		return "", nil
	} else if err != nil {
		return "", err
	}
	var last LanesRun
	if err := jsonfile.Decode(processlock.LanesRun.Path(trunk), &last); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return "", err
	}
	if due.Commit == "" {
		return "", nil
	}
	held, err := filepath.Glob(filepath.Join(processlock.LanesRunner.Path(trunk, "*"), LanesRunnerLock))
	if err != nil {
		return "", err
	}
	for _, path := range append(held, processlock.LanesLock.Path(trunk)) {
		lock, err := processlock.Acquire(path, clioptions.PrivateFileMode)
		if errors.Is(err, processlock.ErrBusy) {
			return "", nil
		}
		if err != nil {
			return "", err
		}
		if err := lock.Close(); err != nil {
			return "", err
		}
	}
	if dueNow, err := due.NeedsRun(ctx, trunk, last); err != nil || !dueNow {
		return "", err
	}
	return due.Commit, nil
}
