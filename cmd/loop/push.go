package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/pathidentity"
	"overgo/internal/processcontrol"
	"overgo/internal/quietmachine"
)

// pushedBranch is the branch of the remote that a push publishes to. The local branch of that
// name is the staging copy of it, so a listing of leftovers holds it however far the trunk is past it.
const pushedBranch = "refs/heads/main"

// pushPromptlessEnv disables interactive credential prompts when pushing unattended: Git Credential
// Manager honors GCM_INTERACTIVE=Never and Git itself honors GIT_TERMINAL_PROMPT=0.
var pushPromptlessEnv = []string{"GCM_INTERACTIVE=Never", "GIT_TERMINAL_PROMPT=0"}

// pushCredentialHelper is used only when the host configures no credential.helper and
// git-credential-manager is actually installed on the host.
const pushCredentialHelper = "credential.helper=manager"

// pushArguments returns git's arguments to publish commit to remote's main. It honors any
// credential.helper configured on the host or repository, and falls back to credential.helper=manager
// only when no helper is configured and git-credential-manager is installed; git that names no place of its own
// commands is an error.
func pushArguments(ctx context.Context, root, remote, commit string) ([]string, error) {
	manager, err := hasGitCredentialManager(ctx, root)
	if err != nil {
		return nil, err
	}
	return pushArgumentsWith(remote, commit, hasConfiguredCredentialHelper(ctx, root), manager), nil
}

func pushArgumentsWith(remote, commit string, configuredHelper, hasManager bool) []string {
	if !configuredHelper && hasManager {
		return []string{"-c", pushCredentialHelper, "push", remote, commit + ":" + pushedBranch}
	}
	return []string{"push", remote, commit + ":" + pushedBranch}
}

func hasConfiguredCredentialHelper(ctx context.Context, root string) bool {
	output, err := gitauthority.Query(ctx, root, "config", "--get-all", "credential.helper")
	return err == nil && strings.TrimSpace(string(output)) != ""
}

func hasGitCredentialManager(ctx context.Context, root string) (bool, error) {
	switch _, err := processcontrol.LookPath("git-credential-manager"); {
	case err == nil:
		return true, nil
	case !errors.Is(err, processcontrol.ErrCommandNotFound):
		return false, err
	}
	execPath, err := gitauthority.Query(ctx, root, "--exec-path")
	if err != nil {
		return false, fmt.Errorf("git's own commands: %w", err)
	}
	dir := strings.TrimSpace(string(execPath))
	for _, name := range []string{"git-credential-manager"} {
		if _, present, err := pathidentity.Present(filepath.Join(dir, name)); present || err != nil {
			return present, err
		}
	}
	return false, nil
}

// pushNamed publishes the commit the owner names to the remote's main, which only the owner
// does, only when asked: it refuses from a worker's environment and without the explicit
// confirmation, and only fast-forwards the remote, never forcing it. The loop itself never calls
// it; it is the command the owner runs to hand GitHub a commit.
func pushNamed(ctx context.Context, root, name, remote string, confirmed, worker bool) (string, error) {
	switch {
	case worker:
		return "", errors.New("the loop and its workers never push: the owner runs -push")
	case !confirmed:
		return "", errors.New("pushing publishes " + name + " to " + remote + "/main: pass -confirm-push to say it is wanted")
	}
	resolved, err := gitauthority.Query(ctx, root, "rev-parse", "--verify", "--end-of-options", name+"^{commit}")
	if err != nil {
		return "", fmt.Errorf("%s names no commit in this repository: %w", name, err)
	}
	commit := strings.TrimSpace(string(resolved))
	listed, err := gitauthority.Query(ctx, root, "ls-remote", remote, pushedBranch)
	if err != nil {
		return "", err
	}
	tip, _, _ := strings.Cut(strings.TrimSpace(string(listed)), "\t")
	if tip == commit {
		return commit, nil
	}
	if tip != "" {
		if _, err := gitauthority.Query(ctx, root, "merge-base", "--is-ancestor", tip, commit); err != nil {
			return "", fmt.Errorf("%s/main holds %.12s, which %.12s does not contain: a push only fast-forwards: %w", remote, tip, commit, err)
		}
	}
	push := func() error {
		var output bytes.Buffer
		pushing, err := pushArguments(ctx, root, remote, commit)
		if err != nil {
			return err
		}
		arguments := append([]string{"git", "-C", root}, gitauthority.WriterArguments(pushing...)...)
		if err := runToolEnv(ctx, append(gitauthority.RepositoryEnvironment(), pushPromptlessEnv...), nil, &output, &output, arguments...); err != nil {
			return fmt.Errorf("git push: %w: %s", err, strings.TrimSpace(output.String()))
		}
		return nil
	}
	// The push shares the machine under ctx, so a signal ends its wait behind a timed measurement at once (SQA-832).
	if err := quietmachine.Run(ctx, "push", os.Stderr, push); err != nil {
		return "", err
	}
	return commit, nil
}
