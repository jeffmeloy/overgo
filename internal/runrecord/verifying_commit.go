package runrecord

import (
	"context"
	"errors"
	"fmt"
	"log"
	"runtime/debug"
	"strings"
	"sync"

	"overgo/internal/processcontrol"
)

// ExecutableCodeCommit resolves the source revision embedded by the Go tool.
// Development binaries without VCS build settings fall back to a clean
// worktree, while a binary built from modified source is refused.
func ExecutableCodeCommit(worktree string) (string, error) {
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
			if !validGitCommit(revision) {
				return "", errors.New("executable source revision is not a full Git commit identity")
			}
			return revision, nil
		}
	}
	return VerifyingCommit(worktree)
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
	head, err := processcontrol.Output(context.Background(), processcontrol.Command{Path: "git", Args: []string{"-C", root, "rev-parse", "HEAD"}})
	if err != nil {
		return "", fmt.Errorf("resolve HEAD commit: %w", err)
	}
	return strings.TrimSpace(string(head)), nil
}

// VerifyingCommit returns HEAD only when tracked and untracked worktree
// state is empty, so a claim cannot identify a commit that differs from
// executed source or fixture bytes. Every capability claim carries this
// commit; the discipline lives beside the claims it protects.
func VerifyingCommit(root string) (string, error) {
	status, err := processcontrol.Output(context.Background(), processcontrol.Command{Path: "git", Args: []string{"-C", root, "status", "--porcelain=v1", "--untracked-files=all"}})
	if err != nil {
		return "", fmt.Errorf("inspect verifying worktree: %w", err)
	}
	if len(status) != 0 {
		return "", errors.New("verifying worktree is dirty; commit or remove every change before recording a claim")
	}
	head, err := processcontrol.Output(context.Background(), processcontrol.Command{Path: "git", Args: []string{"-C", root, "rev-parse", "HEAD"}})
	if err != nil {
		return "", fmt.Errorf("resolve verifying commit: %w", err)
	}
	commit := strings.TrimSpace(string(head))
	if !validGitCommit(commit) {
		return "", errors.New("verifying HEAD is not a full Git commit identity")
	}
	return commit, nil
}

func validGitCommit(value string) bool {
	if len(value) != 40 && len(value) != 64 {
		return false
	}
	for _, char := range value {
		if char < '0' || char > '9' && char < 'a' || char > 'f' {
			return false
		}
	}
	return true
}
