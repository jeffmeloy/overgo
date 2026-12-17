package landing

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"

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
