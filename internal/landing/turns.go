package landing

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/processcontrol"
)

// repositoryKey names the repository the checkout at dir belongs to by its git directory, the same from every worktree
// of it (the trunk's checkout, a landing's worktree, the lanes checkout); empty where git names none.
func repositoryKey(dir string) string {
	common, err := gitauthority.Query(context.Background(), dir, "rev-parse", "--path-format=absolute", "--git-common-dir")
	if err != nil {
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

// TestTurnOf is the test turn (testTurn) of the repository the checkout at dir belongs to, the machine's own where git
// names no repository there.
func TestTurnOf(dir string) string {
	if key := repositoryKey(dir); key != "" {
		return testTurn() + "-" + key
	}
	return testTurn()
}

// HoldTestTurnEachIn runs each step in the test turn of the repository the checkout at dir belongs to (holdTurnEach),
// as a run of that repository's lanes takes it (TestTurnOf).
func HoldTestTurnEachIn(dir string) func(purpose string, outer func(work func() error) error, steps []func() error) error {
	turn := TestTurnOf(dir)
	return func(purpose string, outer func(work func() error) error, steps []func() error) error {
		return holdTurnEach(turn, purpose, outer, steps)
	}
}
