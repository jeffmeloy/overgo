package gitauthority

import (
	"bytes"
	"context"
	"fmt"
	"path/filepath"
	"strings"

	"overgo/internal/processcontrol"
)

// WriterArguments returns Git command arguments that harden every repository
// component written by an authority transaction. Command-line configuration
// intentionally overrides weaker repository and user configuration for this
// one child process.
func WriterArguments(arguments ...string) []string {
	configured := make([]string, 0, 5+len(arguments))
	configured = append(
		configured,
		"--no-replace-objects",
		"-c", "core.fsync=all",
		"-c", "core.fsyncMethod=fsync",
	)
	return append(configured, arguments...)
}

// DetachedCheckout checks commit out, detached, in a worktree of the repository at repository at directory, which git
// registers until the function it returns removes it, as an undo run and a question about a commit's lanes read a
// commit apart from the checkout.
func DetachedCheckout(ctx context.Context, repository, directory, commit string) (remove func() error, err error) {
	git := func(ctx context.Context, arguments ...string) error {
		var said bytes.Buffer
		receipt, err := processcontrol.Run(ctx, processcontrol.Command{
			Path: "git", Args: WriterArguments(arguments...), Dir: filepath.Clean(repository), Env: RepositoryEnvironment(),
			Stdout: &said, Stderr: &said,
		})
		if err == nil && receipt.ExitCode != 0 {
			err = fmt.Errorf("exit=%d", receipt.ExitCode)
		}
		if err != nil {
			return fmt.Errorf("git %s: %w: %s", strings.Join(arguments, " "), err, strings.TrimSpace(said.String()))
		}
		return nil
	}
	if err := git(ctx, "worktree", "add", "--detach", directory, commit); err != nil {
		return nil, err
	}
	return func() error { return git(context.WithoutCancel(ctx), "worktree", "remove", "--force", directory) }, nil
}
