package runrecord

import (
	"context"
	"errors"
	"fmt"
	"log"
	"runtime/debug"
	"strings"
	"sync"

	"overgo/internal/gitauthority"
)

// ExecutableCodeCommit resolves the source revision embedded by the Go tool.
// Development binaries without VCS build settings fall back to a clean
// worktree, while a binary built from modified source is refused.
func ExecutableCodeCommit(worktree string) (string, error) {
	if commit, err := EmbeddedCommit(); err != nil || commit != "" {
		return commit, err
	}
	return VerifyingCommit(worktree)
}

// EmbeddedCommit returns the executable's clean build stamp, empty for an unstamped build.
func EmbeddedCommit() (string, error) {
	if info, ok := debug.ReadBuildInfo(); ok {
		var revision string
		modified := false
		for _, setting := range info.Settings {
			switch setting.Key {
			case "vcs.revision":
				revision = setting.Value
			case "vcs.modified":
				modified = setting.Value == "true"
			}
		}
		if revision != "" {
			if modified {
				return "", errors.New("executable was built from modified source; exact code revision unavailable")
			}
			if !gitauthority.ValidObjectID(revision) {
				return "", errors.New("executable source revision is not a full Git commit identity")
			}
			return revision, nil
		}
	}
	return "", nil
}

// RunningCommit names the commit this process runs: the one its build embeds,
// or the checkout's HEAD under go run, whether or not the source has changed
// since. An attempt records it (ServingObservation.CodeCommit), so a failure a
// later success did not reach is told from one it fixed. It is empty when
// neither says, as outside a checkout, and the process says once why.
var RunningCommit = sync.OnceValue(func() string {
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, setting := range info.Settings {
			if setting.Key == "vcs.revision" {
				return setting.Value
			}
		}
	}
	head, err := HeadCommit(".")
	if err != nil {
		log.Printf("run record: this process names no commit it runs, so its records say nothing of their code: %v", err)
		return ""
	}
	return head
})

// HeadCommit returns the repository HEAD revision with no cleanliness
// requirement; callers that must bind to committed source use
// VerifyingCommit instead.
func HeadCommit(root string) (string, error) {
	head, err := gitauthority.Query(context.Background(), root, "rev-parse", "HEAD")
	if err != nil {
		return "", fmt.Errorf("resolve HEAD commit: %w", err)
	}
	return strings.TrimSpace(string(head)), nil
}

// VerifyingCommit names HEAD when the command's source and inputs are committed.
func VerifyingCommit(root string) (string, error) {
	return VerifyingCommitContext(context.Background(), root)
}

// VerifyingCommitContext checks the same inputs under the caller's cancellation.
func VerifyingCommitContext(ctx context.Context, root string) (string, error) {
	head, clean, err := gitauthority.CleanHead(ctx, root)
	if err != nil {
		return "", fmt.Errorf("inspect verifying worktree: %w", err)
	}
	if !clean {
		return "", errors.New("verifying worktree is dirty: commit or restore changed source and runtime inputs before recording a claim")
	}
	if !gitauthority.ValidObjectID(head) {
		return "", errors.New("verifying HEAD is not a full Git commit identity")
	}
	return head, nil
}
