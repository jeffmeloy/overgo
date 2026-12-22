// Package gitauthority owns Git history conditions required by durable
// authority readers and recovery writers.
package gitauthority

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/gosource"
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

// TrunkCheckout is the trunk's checkout of the repository root is a checkout of: the main worktree, whose git directory
// every worktree shares, and whose state keeps what runs record. Outside a repository, where neither root nor a folder
// above it holds a .git, it is none; inside one, git failing to name it is an error, where it had read as none and a run
// had kept what it ran in its own checkout, apart from the trunk's.
func TrunkCheckout(ctx context.Context, root string) (string, error) {
	inside := false
	for directory := filepath.Clean(root); !inside; directory = filepath.Dir(directory) {
		if _, err := os.Lstat(filepath.Join(directory, ".git")); err == nil {
			inside = true
		} else if !errors.Is(err, fs.ErrNotExist) {
			return "", err
		}
		if filepath.Dir(directory) == directory {
			break
		}
	}
	if !inside {
		return "", nil
	}
	common, err := Query(ctx, root, "rev-parse", "--path-format=absolute", "--git-common-dir")
	if err != nil {
		return "", err
	}
	return filepath.Dir(filepath.FromSlash(strings.TrimSpace(string(common)))), nil
}

// CleanHead reports whether the checkout agrees with HEAD on the running
// command's inputs. A lane or a gate can run arbitrary packages, so it owns
// the whole source tree and the plan.
func CleanHead(ctx context.Context, root string) (commit string, clean bool, err error) {
	var build []string
	if info, ok := debug.ReadBuildInfo(); ok {
		if command, inside := strings.CutPrefix(info.Path, info.Main.Path+"/cmd/"); inside && !strings.HasSuffix(command, ".test") {
			switch command {
			case "loop", "validate", "gate", "plan":
			default:
				// Use the package path from the executable directly. This
				// selects a Go package and reads no files below cmd/.
				build = []string{"." + strings.TrimPrefix(info.Path, info.Main.Path)}
			}
		}
	}
	head, dirty, err := ChangedInputs(ctx, root, build...)
	return head, err == nil && len(dirty) == 0, err
}

// ChangedFiles returns HEAD and both sides of moves without Git quoting or rename heuristics.
func ChangedFiles(ctx context.Context, root string) (string, []string, error) {
	head, err := Query(ctx, root, "rev-parse", "HEAD")
	if err != nil {
		return "", nil, err
	}
	status, err := Query(ctx, root, "status", "--porcelain=v1", "--untracked-files=all", "--no-renames", "-z")
	if err != nil {
		return "", nil, err
	}
	var files []string
	for entry := range strings.SplitSeq(string(status), "\x00") {
		if entry == "" {
			continue
		}
		if len(entry) < 4 || entry[2] != ' ' {
			return "", nil, fmt.Errorf("malformed git status %q", entry)
		}
		files = append(files, entry[3:])
	}
	return strings.TrimSpace(string(head)), files, nil
}

// Advisory reports changes retained for review but irrelevant to execution.
func Advisory(file string) bool {
	top, name, nested := strings.Cut(file, "/")
	switch top {
	case "docs":
		// Keep the verification and asset trees, the plan and the
		// contracts consumed by validation. Review notes supply no data.
		if strings.Contains(name, "/") || strings.HasPrefix(name, "image_video_") {
			return false
		}
		switch name {
		case "plan.json", "api_manifest.json", "workbench_design.json":
			return false
		}
		return path.Ext(name) == ".md" || path.Ext(name) == ".json"
	case "licenses", ".github":
		return true
	}
	return !nested && (path.Ext(file) == ".md" || strings.HasPrefix(file, "LICENSE") || strings.HasSuffix(file, ".cdx.json"))
}

// ChangedInputs returns changes that could alter a build or its data.
// A missing build scope means the caller can run arbitrary code and tests.
func ChangedInputs(ctx context.Context, root string, build ...string) (string, []string, error) {
	head, files, err := ChangedFiles(ctx, root)
	if err != nil {
		return "", nil, err
	}
	var inputs []string
	var closure map[string]bool
	tests := slices.Contains(build, "-test") || slices.Contains(build, "-test=true")
	longform := slices.Contains(build, "./cmd/longform")
	benchmark := slices.Contains(build, "./cmd/benchmark")
	for _, file := range files {
		top, _, nested := strings.Cut(file, "/")
		switch {
		// The prompt corpus is runtime data, even when it is prose or
		// source outside the command's imports (longform.Corpus, strataFiles).
		case file == "README.md" && (longform || benchmark):
		case longform && path.Dir(file) == "docs" && path.Ext(file) == ".md":
		case longform && top == "internal" && path.Ext(file) == ".go" && !strings.HasSuffix(file, "_test.go"):
		case Advisory(file), len(build) > 0 && file == "docs/plan.json":
			continue
		case file == "go.mod" || file == "go.sum" || file == "go.work" || file == "go.work.sum",
			!nested && path.Ext(file) == ".json", top == "docs", top == "kernels", top == "fixtures", top == "testdata":
		case len(build) > 0:
			if closure == nil {
				graph, err := gosource.ListGraph(ctx, root, true, build...)
				if err != nil {
					return "", nil, fmt.Errorf("dirty checkout, cannot establish the build inputs: %w", err)
				}
				closure = gosource.BuildFiles(root, graph)
			}
			if owner, _, fixture := strings.Cut(file, "/testdata/"); fixture && closure[owner] {
				break
			}
			// go list omits deleted tests. Retain them for test
			// builds of packages that still belong to this graph.
			if closure[path.Dir(file)] && (tests || !strings.HasSuffix(file, "_test.go")) {
				break
			}
			if !gosource.TouchesBuild(root, file, closure) {
				continue
			}
		}
		inputs = append(inputs, file)
	}
	return head, inputs, nil
}

// Blob reads the blob name (a revision and a path, commit:path) names in the repository at repository, as Objects reads
// it: false where the repository holds none, and the error where git cannot be asked.
func Blob(ctx context.Context, repository, name string) ([]byte, bool, error) {
	objects, err := Objects(ctx, repository, []string{name})
	if err != nil {
		return nil, false, err
	}
	data, held := objects[name]
	return data, held, nil
}

// Objects reads the objects named (each a revision and a path, commit:path) of the repository at repository in one git
// cat-file process, as many reads as it is asked for where a git show had run for each: a name the repository holds no
// object for is left out (SQA-686: a judgment of what changed since a base showed each of 2,000 to 3,000 files by a
// process of its own, 14 s a base).
func Objects(ctx context.Context, repository string, names []string) (map[string][]byte, error) {
	if len(names) == 0 {
		return map[string][]byte{}, nil
	}
	var stdout, stderr bytes.Buffer
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path: "git", Args: []string{"--no-replace-objects", "cat-file", "--batch"}, Dir: filepath.Clean(repository), Env: ReaderEnvironment(),
		Stdin: strings.NewReader(strings.Join(names, "\n") + "\n"), Stdout: &stdout, Stderr: &stderr,
	})
	if err == nil && receipt.ExitCode != 0 {
		err = fmt.Errorf("exit=%d: %s", receipt.ExitCode, strings.TrimSpace(stderr.String()))
	}
	if err != nil {
		return nil, fmt.Errorf("git cat-file --batch: %w", err)
	}
	objects, rest := map[string][]byte{}, stdout.Bytes()
	for _, name := range names {
		header, after, found := bytes.Cut(rest, []byte("\n"))
		if !found {
			return nil, fmt.Errorf("git cat-file --batch: no answer for %s", name)
		}
		if string(header) == name+" missing" || string(header) == name+" ambiguous" {
			rest = after
			continue
		}
		fields := strings.Fields(string(header))
		if len(fields) != 3 {
			return nil, fmt.Errorf("git cat-file --batch: %q answers %s", header, name)
		}
		size, err := strconv.Atoi(fields[2])
		if err != nil || size > len(after) {
			return nil, errors.Join(err, fmt.Errorf("git cat-file --batch: %q answers %s", header, name))
		}
		if fields[1] == "blob" {
			objects[name] = after[:size]
		}
		rest = bytes.TrimPrefix(after[size:], []byte("\n"))
	}
	return objects, nil
}
