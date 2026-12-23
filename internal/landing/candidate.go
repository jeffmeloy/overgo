package landing

import (
	"bytes"
	"context"
	"errors"
	"io/fs"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/pathidentity"
	"overgo/internal/processlock"
)

// folderStages are the stages that read the checkout itself: the free space it has, and the format and fix stages,
// which rewrite its files. Every later stage reads the candidate in a worktree of its own (checkOut).
var folderStages = []string{spaceClass, "format", "fix"}

// checkOut checks the candidate out in a worktree of its own, where every stage after format and fix reads it: on
// 2026-11-08 another session's document in the lead's checkout refused every landing, since the stages read the
// folder, which holds more than the commit. The worktree is kept in the trunk's process state from one landing to
// the next, as the cycle's checkout is (cmd/loop), since go build and go test key what they cache by a package's
// directory: a worktree under a new name would build and test everything again. A landing takes the first one no other
// landing or preflight holds, and gives it back as it ends (Run). A candidate taken again, once the generators derived
// from it (derive), moves the worktree to it.
func (l *landing) checkOut(ctx context.Context) error {
	if l.tree == "" {
		if err := l.takeTree(); err != nil {
			return err
		}
	}
	if l.treeHolds == l.candidate {
		return nil
	}
	if err := l.moveTree(ctx, l.tree); err != nil {
		return err
	}
	l.treeHolds = l.candidate
	return nil
}

// takeTree takes the first kept worktree no other landing or preflight holds.
func (l *landing) takeTree() error {
	// The worktrees the stages read candidates in are numbered, each with its lock, in the trunk's process state.
	for slot := 0; ; slot++ {
		tree, err := processlock.LandingCandidate.Place(l.home, strconv.Itoa(slot))
		if err != nil {
			return err
		}
		lock, err := processlock.Acquire(tree+".lock", clioptions.PrivateFileMode)
		if errors.Is(err, processlock.ErrBusy) {
			continue
		}
		if err != nil {
			return err
		}
		l.tree, l.treeHeld = tree, lock.Close
		return nil
	}
}

// moveTree makes tree the candidate: its HEAD the commit the landing builds on, its files the candidate's bytes, which
// no line-ending setting of the machine rewrites, and a file an earlier run left among them that git does not ignore
// removed. What git ignores stays, as it does in the cycle's checkout and the main one. A worktree whose folder is gone
// is pruned from git's list and added again.
func (l *landing) moveTree(ctx context.Context, tree string) error {
	if _, err := os.Lstat(filepath.Join(tree, ".git")); errors.Is(err, fs.ErrNotExist) {
		if _, err := l.git(ctx, "worktree", "prune"); err != nil {
			return err
		}
		if _, err := l.git(ctx, "worktree", "add", "--detach", "--no-checkout", tree, l.head); err != nil {
			return err
		}
	}
	for _, arguments := range [][]string{{"update-ref", "--no-deref", "HEAD", l.head}, {"-c", "core.autocrlf=false", "read-tree", "-u", "--reset", l.candidate}} {
		if _, err := l.runIn(ctx, tree, gitauthority.RepositoryEnvironment(), "git", gitauthority.WriterArguments(arguments...)...); err != nil {
			return err
		}
	}
	left, err := gitauthority.Query(ctx, tree, "ls-files", "--others", "--exclude-standard", "-z")
	if err != nil {
		return err
	}
	for name := range bytes.SplitSeq(left, []byte{0}) {
		if len(name) == 0 {
			continue
		}
		if err := os.Remove(filepath.Join(tree, filepath.FromSlash(string(name)))); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
	}
	return l.bindRoots()
}

// bindRoots freezes the main checkout's resolved absolute data roots once so
// child processes in candidate and undo worktrees inherit them without copying
// local-models.json (SQA-570, SQA-582).
func (l *landing) bindRoots() error {
	if l.roots != nil {
		return nil
	}
	_, bound, err := dataroot.ResolveEnvironment()
	if err == nil {
		l.roots = bound
	}
	return err
}

// derive runs the generators over the candidate, strictly in the candidate worktree l.tree, and retains any outputs
// that differ from the base commit in l.derived so capture stages them directly into the candidate without touching
// the live checkout before commit (SQA-563). A record a person writes beside its counted lines is written last
// (deriveKinds).
func (l *landing) derive(ctx context.Context) error {
	outputs, err := l.generated()
	if err != nil {
		return err
	}
	if slices.Contains(outputs, "docs/api_manifest.json") {
		if _, err := l.runIn(ctx, l.tree, nil, "go", "run", "./cmd/api-manifest", "-update", "-claims"); err != nil {
			return err
		}
	}
	if slices.Contains(l.paths, workbenchStylesheet) && slices.Contains(outputs, workbenchDesign) {
		if _, err := l.runIn(ctx, l.tree, nil, "go", "test", "-count=1", "./internal/webuilane", "-run", "^TestDesignDocumentMatchesStylesheet$", "-args", "-update"); err != nil {
			return err
		}
	}
	for _, name := range outputs {
		if name == workbenchDesign && !slices.Contains(l.paths, workbenchStylesheet) {
			continue
		}
		derived, err := os.ReadFile(filepath.Join(l.tree, filepath.FromSlash(name)))
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		// A file the change derives as the commit it builds on holds it is no part of the change.
		base, held, err := gitauthority.Blob(ctx, l.Repo, l.builtOn()+":"+name)
		if err != nil {
			return err
		}
		if held && bytes.Equal(base, derived) {
			delete(l.derived, name)
			continue
		}
		if l.derived == nil {
			l.derived = map[string][]byte{}
		}
		l.derived[name] = derived
	}
	if err := l.deriveKinds(ctx); err != nil {
		return err
	}
	if len(l.derived) != 0 {
		return l.shipSet(ctx)
	}
	return nil
}

// The record of the reading of the switches over the tensor operations, the package whose test reads it, and that test,
// which under -update writes the record's counted lines as the tree gives them.
const (
	kindsRecord = "docs/verification/operation-kinds.txt"
	kindsReader = "internal/repoanalysis"
	kindsTest   = "^TestShapeReadingFindsPlantedFamilies$"
)

// kindsMoved says whether the change can move the counted lines of kindsRecord: it writes the record, a file of the
// package that reads it, or a production Go file of a directory the record cites a switch in. A tree that holds no
// record or no reader has none to move. A switch in a directory the record does not yet cite is met by the reader's
// test, once, and cited from then on.
func (l *landing) kindsMoved() (bool, error) {
	record, err := os.ReadFile(filepath.Join(l.tree, filepath.FromSlash(kindsRecord)))
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	_, reads, err := pathidentity.Present(filepath.Join(l.tree, filepath.FromSlash(kindsReader)))
	if err != nil || !reads {
		return false, err
	}
	cited := map[string]bool{}
	for line := range strings.Lines(string(record)) {
		if place, switches := strings.CutPrefix(line, "switch: "); switches {
			file, _, _ := strings.Cut(place, "#")
			cited[path.Dir(file)] = true
		}
	}
	return slices.ContainsFunc(l.paths, func(name string) bool {
		production := strings.HasSuffix(name, ".go") && !strings.HasSuffix(name, "_test.go")
		return name == kindsRecord || path.Dir(name) == kindsReader || production && cited[path.Dir(name)]
	}), nil
}

// deriveKinds writes the counted lines of kindsRecord as the candidate's tree gives them, where the change can move
// them (kindsMoved), and takes the record into the change where that differs from what the candidate holds. The
// counts moved with every edit inside a switch, and the reader's test refused the stale record in the test stage, 35
// seconds in, six times from 2026-12-16 (SQA-976). What a person reads is not written: a switch with no reading, and a
// net outside its stated range, are refused here by the same test, with the entry to read.
func (l *landing) deriveKinds(ctx context.Context) error {
	moved, err := l.kindsMoved()
	if err != nil || !moved {
		return err
	}
	if _, err := l.runIn(ctx, l.tree, nil, "go", "test", "-count=1", "./"+kindsReader, "-run", kindsTest, "-args", "-update"); err != nil {
		return err
	}
	written, err := os.ReadFile(filepath.Join(l.tree, filepath.FromSlash(kindsRecord)))
	if err != nil {
		return err
	}
	held, _, err := gitauthority.Blob(ctx, l.Repo, l.candidate+":"+kindsRecord)
	if err != nil {
		return err
	}
	if !bytes.Equal(held, written) {
		if l.derived == nil {
			l.derived = map[string][]byte{}
		}
		l.derived[kindsRecord] = written
	}
	return nil
}

// syncDerived writes each generator output committed in l.derived into the live checkout after HEAD advances, skipping
// any path whose live copy diverged from l.head and from the change's own first capture, so another step's uncommitted
// edit is preserved (SQA-563).
func (l *landing) syncDerived(ctx context.Context) error {
	var err error
	for _, name := range slices.Sorted(maps.Keys(l.derived)) {
		derived := l.derived[name]
		target := filepath.Join(l.Repo, filepath.FromSlash(name))
		held, heldErr := os.ReadFile(target)
		if heldErr == nil && bytes.Equal(held, derived) {
			continue
		}
		base, baseErr := gitauthority.Query(ctx, l.Repo, "cat-file", "blob", l.head+":"+name)
		unchanged := (baseErr != nil && errors.Is(heldErr, fs.ErrNotExist)) || (baseErr == nil && heldErr == nil && bytes.Equal(held, base))
		// A file a person writes and derive writes after (kindsRecord) stands in the checkout as the change held it.
		if !unchanged && heldErr == nil && l.first != "" {
			first, captured, firstErr := gitauthority.Blob(ctx, l.Repo, l.first+":"+name)
			if firstErr != nil {
				err = errors.Join(err, firstErr)
				continue
			}
			unchanged = captured && bytes.Equal(held, first)
		}
		if !unchanged {
			continue
		}
		if mkErr := os.MkdirAll(filepath.Dir(target), 0o755); mkErr != nil {
			err = errors.Join(err, mkErr)
			continue
		}
		if writeErr := os.WriteFile(target, derived, clioptions.OutputFileMode); writeErr != nil {
			err = errors.Join(err, writeErr)
		}
	}
	return err
}

// readsCandidate says whether the stage named reads the candidate rather than the checkout.
func readsCandidate(stage string) bool { return !slices.Contains(folderStages, stage) }
