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
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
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
	Pinned  bool      `json:"pinned,omitempty"`
	Ended   time.Time `json:"ended,omitzero"`
	How     string    `json:"how,omitempty"`
}

// Completed says the run reached a verdict at its commit: it passed or did not pass, neither yielding nor ending without
// one. A run that completed its commit is one no runner runs again.
func (run LanesRun) Completed() bool {
	return !run.Ended.IsZero() && (run.How == RetestPassed || strings.HasPrefix(run.How, RetestFailed))
}

// RequirePassingSweep answers nil where the re-test passed at the newest commit that landed code, and else why no such
// pass stands: none is on record, the last was at another commit, or the one at this commit failed, yielded, was cut
// short or still runs. The evaluations and the one approved training run ask it before they load a model or record a
// start, so one passing sweep serves both in either order, and a landing that changes only the plan leaves it standing.
// The sweep and the measurement run load their models by commands that do not ask.
func RequirePassingSweep(trunk processlock.Trunk) error {
	const ask = "ask for the re-test first (go run ./cmd/loop -lanes-revive)"
	var due LanesDue
	if err := jsonfile.Decode(processlock.LanesDue.Path(trunk), &due); err != nil {
		return fmt.Errorf("landing: no re-test is on record for %s, %s: %w", trunk.Checkout(), ask, err)
	}
	var last LanesRun
	if err := jsonfile.Decode(processlock.LanesRun.Path(trunk), &last); err != nil {
		return fmt.Errorf("landing: the re-test due at %.12s has no run on record, %s: %w", due.Commit, ask, err)
	}
	switch {
	case due.Commit == "" || last.Commit != due.Commit:
		return fmt.Errorf("landing: the re-test last ran at %.12s and is due at %.12s, %s", last.Commit, due.Commit, ask)
	case last.Ended.IsZero():
		return fmt.Errorf("landing: the re-test at %.12s has no end on record, %s", due.Commit, ask)
	case last.How != RetestPassed:
		return fmt.Errorf("landing: the re-test at %.12s is no pass, %s: %s", due.Commit, ask, last.How)
	}
	return nil
}

// LanesRunnerLock is the lock in each runner's directory (processlock.LanesRunner): the start that makes the directory
// holds it from the directory's making and passes it to the runner it starts, which keeps it while it runs.
const LanesRunnerLock = "runner.lock"

// LanesStalled names the commit the re-test owes and nothing is left to run: a commit is due that no run completed
// (processlock.LanesDue, processlock.LanesRun), no runner runs or is being started (each holds the lock of its own
// directory, LanesRunnerLock), and no process holds the lanes, whose end would start the next runner. It is empty where
// the re-test is caught up, runs, or waits on a holder. A runner the machine's stop or a kill ended left its commit due
// with no runner until the next landing: 48 and 40 minutes on 2026-12-18 and 19, 199 tests owed (SQA-926). The locks
// are asked for without waiting and let go at once, so the question changes nothing and a caught-up re-test costs two
// reads.
func LanesStalled(trunk processlock.Trunk) (commit string, err error) {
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
	if due.Commit == "" || last.Commit == due.Commit && last.Completed() {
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
	return due.Commit, nil
}
