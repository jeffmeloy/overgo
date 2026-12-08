// Package gitauthority owns Git history conditions required by durable
// authority readers and recovery writers.
package gitauthority

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/processcontrol"
)

// RepositoryRoot returns the absolute non-bare worktree root only when the
// requested directory is that exact root. Discovery ignores ambient Git
// overrides and rejects ambiguous output.
func RepositoryRoot(ctx context.Context, repository string) (string, error) {
	if ctx == nil || strings.TrimSpace(repository) == "" {
		return "", errors.New("git authority: repository and context are required")
	}
	repository, err := filepath.Abs(filepath.Clean(repository))
	if err != nil {
		return "", fmt.Errorf("git authority: resolve requested repository: %w", err)
	}
	rootOutput, err := output(ctx, repository, "rev-parse", "--show-toplevel")
	if err != nil {
		return "", fmt.Errorf("git authority: discover repository root: %w", err)
	}
	rawRoot := strings.TrimSpace(string(rootOutput))
	if rawRoot == "" || strings.ContainsAny(rawRoot, "\r\n") || !filepath.IsAbs(rawRoot) {
		return "", errors.New("git authority: discovered repository root is empty, multiline, or non-absolute")
	}
	root, err := filepath.Abs(filepath.Clean(rawRoot))
	if err != nil {
		return "", fmt.Errorf("git authority: resolve discovered repository root: %w", err)
	}
	repositoryInfo, err := os.Stat(repository)
	if err != nil {
		return "", fmt.Errorf("git authority: inspect requested repository: %w", err)
	}
	rootInfo, err := os.Stat(root)
	if err != nil {
		return "", fmt.Errorf("git authority: inspect discovered repository root: %w", err)
	}
	if !repositoryInfo.IsDir() || !rootInfo.IsDir() || !os.SameFile(repositoryInfo, rootInfo) {
		return "", fmt.Errorf("git authority: operation must run at exact repository root %s", root)
	}
	return root, nil
}

// RepositoryEnvironment returns the current process environment without Git
// variables. Authority operations must derive repository identity from their
// explicit working directory rather than ambient repository, object, index,
// namespace, or configuration overrides. Git variable names are compared
// case-insensitively because Windows environment names are case-insensitive.
func RepositoryEnvironment() []string {
	inherited := os.Environ()
	environment := make([]string, 0, len(inherited))
	for _, entry := range inherited {
		name, _, _ := strings.Cut(entry, "=")
		if strings.HasPrefix(strings.ToUpper(name), "GIT_") {
			continue
		}
		environment = append(environment, entry)
	}
	return environment
}

// ReaderEnvironment makes repository-scoped Git inspection non-mutating.
// Several nominally read-only Git commands opportunistically refresh and lock
// the index unless optional locks are disabled. Authority readers must never
// change the state whose identity they are establishing.
func ReaderEnvironment() []string {
	return append(RepositoryEnvironment(), "GIT_OPTIONAL_LOCKS=0")
}

// Query runs one read-only git command at repository and returns its stdout,
// routing through the process owner with the non-mutating reader environment so
// callers inspect a repository without reimplementing git execution.
func Query(ctx context.Context, repository string, arguments ...string) ([]byte, error) {
	return output(ctx, repository, arguments...)
}

// Matches runs a read-only git command that, as grep does, answers that nothing matched by exiting 1 with nothing on
// its standard error: that answer is none, and no error.
func Matches(ctx context.Context, repository string, arguments ...string) ([]byte, error) {
	return answered(ctx, repository, true, arguments...)
}

func output(ctx context.Context, repository string, arguments ...string) ([]byte, error) {
	return answered(ctx, repository, false, arguments...)
}

// answered runs git in repository and gives its standard output; a nonzero exit is an error, but for the exit 1 with a
// silent standard error by which a command that matches says nothing did, where matching is asked.
func answered(ctx context.Context, repository string, matching bool, arguments ...string) ([]byte, error) {
	gitArguments := append([]string{"--no-replace-objects"}, arguments...)
	var stdout, stderr bytes.Buffer
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path: "git", Args: gitArguments, Dir: filepath.Clean(repository), Env: ReaderEnvironment(),
		Stdout: &stdout, Stderr: &stderr,
	})
	if err != nil {
		return nil, fmt.Errorf("git %s: %w: %s", strings.Join(arguments, " "), err, strings.TrimSpace(stderr.String()))
	}
	if matching && receipt.ExitCode == 1 && stderr.Len() == 0 {
		return nil, nil
	}
	if receipt.ExitCode != 0 {
		return nil, fmt.Errorf("git %s: exit=%d: %s", strings.Join(arguments, " "), receipt.ExitCode, strings.TrimSpace(stderr.String()))
	}
	return stdout.Bytes(), nil
}
