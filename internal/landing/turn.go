package landing

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/gitauthority"
	"overgo/internal/plan"
	"overgo/internal/processlock"
)

// Worktree is one registered worktree as git lists it: its directory, the
// commit it has checked out, its branch, none when it is on no branch, and
// whether git holds it locked against removal, with the reason given.
type Worktree struct {
	Root, Head, Branch string
	Locked             bool
	Lock               string
}

// Worktrees reads a repository's registered worktrees from git's list, the
// main worktree first. The list is the same from whichever worktree of the
// repository it is read.
func Worktrees(ctx context.Context, repo string) ([]Worktree, error) {
	listed, err := gitauthority.Query(ctx, repo, "worktree", "list", "--porcelain")
	if err != nil {
		return nil, err
	}
	var trees []Worktree
	for line := range strings.Lines(string(listed)) {
		key, value, _ := strings.Cut(strings.TrimSpace(line), " ")
		if key == "worktree" {
			trees = append(trees, Worktree{Root: filepath.FromSlash(value)})
			continue
		}
		if len(trees) == 0 {
			continue
		}
		last := &trees[len(trees)-1]
		switch key {
		case "HEAD":
			last.Head = value
		case "branch":
			last.Branch = value
		case "locked":
			last.Locked, last.Lock = true, value
		}
	}
	if len(trees) == 0 {
		return nil, errors.New("land: git lists no worktree for this repository")
	}
	return trees, nil
}

// TrunkBranch returns the short branch name of repo's active trunk from trunkOf, or "HEAD" when unset.
func TrunkBranch(ctx context.Context, repo string) string {
	_, ref, _ := trunkOf(ctx, repo)
	return cmp.Or(strings.TrimPrefix(ref, "refs/heads/"), "HEAD")
}

// trunkOf reads a repository's trunk from git's list of its worktrees: the
// directory of the main worktree, which git lists first, and the configured
// trunk branch ref (overgo.trunk) or, where unset, the branch the main
// worktree has checked out. It is the same from whichever worktree of the
// repository it is read, which is what makes it the one place their commits
// take turns and the one branch they publish onto.
func trunkOf(ctx context.Context, repo string) (root, branch string, err error) {
	trees, err := Worktrees(ctx, repo)
	if err != nil {
		return "", "", err
	}
	if configured, cfgErr := gitauthority.Query(ctx, repo, "config", "--get", trunkBranchConfig); cfgErr == nil {
		if ref := strings.TrimSpace(string(configured)); strings.HasPrefix(ref, "refs/heads/") {
			return trees[0].Root, ref, nil
		}
	}
	return trees[0].Root, trees[0].Branch, nil
}

// holdTurn takes the repository's one turn for a commit's whole run. Of the
// commits begun in its worktrees one runs and the others wait here, each with
// its candidate in its own worktree, so no two check trees that only one of
// them can publish onto the trunk as it stands. The turn is held until the
// run ends, and the wait for it is the run's to record. A repository with one
// worktree has no one to wait for.
func (l *landing) holdTurn(ctx context.Context) (release func() error, err error) {
	root, branch, err := trunkOf(ctx, l.Repo)
	if err != nil {
		return nil, err
	}
	l.trunk, l.branch = root, branch
	// The lock of a repository's one commit turn is in the process state of its trunk's checkout.
	path, err := processlock.LandingTurnLock.Place(root)
	if err != nil {
		return nil, err
	}
	lock, err := processlock.Acquire(path, clioptions.PrivateFileMode)
	if errors.Is(err, processlock.ErrBusy) {
		fmt.Fprintln(l.Log, "land: waiting for the commit running in another worktree of this repository to finish")
		started := time.Now()
		if lock, err = processlock.AcquireContext(ctx, path, clioptions.PrivateFileMode); err == nil {
			l.spent.Queue = time.Since(started)
			fmt.Fprintf(l.Log, "land: waited %s for another worktree's commit\n", l.spent.Queue.Round(time.Millisecond))
			l.measured = append(l.measured, "queue wait "+l.spent.Queue.Round(time.Millisecond).String())
		}
	}
	if err != nil {
		return nil, fmt.Errorf("land: the repository's commit turn: %w", err)
	}
	return lock.Close, nil
}

// integrate brings the trunk's tip into a worktree that is not the trunk's
// own checkout, before anything of the commit is read. Such a worktree's
// change was written on an earlier commit of the trunk; committed onto the
// tip as it stands in the working tree, it would undo what landed between.
// The change is what the worktree holds beyond its base (candidateBase): its
// own commits, a delegate's, and what it leaves uncommitted. So the working
// tree becomes the three-way merge of the tip, that base and the change, and
// the worktree's HEAD the tip: the commit then runs on the tree it will
// publish, reads its changed paths, both sides of a rename among them, its
// count and its check against the tip, and publishes onto the trunk (commit),
// with no list of its files committed first. A file the trunk and the change
// both changed otherwise refuses the commit by name, with the working tree as
// it was. The trunk's own checkout, and a repository whose main worktree is on
// no branch, commit as they did.
func (l *landing) integrate(ctx context.Context) error {
	read := func(arguments ...string) (string, error) {
		output, err := gitauthority.Query(ctx, l.Repo, arguments...)
		return strings.TrimSpace(string(output)), err
	}
	checked, err := read("rev-parse", "--symbolic-full-name", "HEAD")
	if err != nil || l.branch == "" || checked == l.branch {
		return err
	}
	l.onto = l.branch
	head, err := read("rev-parse", "HEAD")
	if err != nil {
		return err
	}
	tip, err := read("rev-parse", l.onto)
	if err != nil || tip == head {
		return err
	}
	base, err := l.candidateBase(ctx, head, tip)
	if err != nil {
		return err
	}
	l.moved = l.termsMoved(ctx, base, tip)
	if _, err := l.staged(ctx, "read-tree", head); err != nil {
		return err
	}
	candidate, err := l.capture(ctx)
	if err != nil {
		return err
	}
	held, err := l.git(ctx, "commit-tree", candidate, "-p", head, "-m", "candidate of "+l.Ref)
	if err != nil {
		return err
	}
	// merge-tree writes the merged tree and names it first; when it cannot merge it names the files after it.
	merged, err := l.run(ctx, gitauthority.RepositoryEnvironment(), "git", "merge-tree", "--write-tree", "--name-only", tip, strings.TrimSpace(held))
	tree, contested, _ := strings.Cut(strings.TrimSpace(merged), "\n")
	if err != nil {
		if contested == "" {
			return err
		}
		contested, _, _ = strings.Cut(contested, "\n\n")
		return fmt.Errorf("land: the trunk %s changed since %.12s, which this change was written on, files this change also changes: %s; bring the trunk's %.12s into this worktree and settle them, then commit again",
			l.onto, head, strings.ReplaceAll(contested, "\n", ", "), tip)
	}
	if _, err := l.staged(ctx, "read-tree", "-m", "-u", candidate, tree); err != nil {
		return err
	}
	if _, err := l.moveRef(ctx, "-m", "integrate "+l.Ref, "HEAD", tip, head); err != nil {
		return err
	}
	written := ""
	if base != head {
		written = fmt.Sprintf(", its commits written on %.12s", base)
	}
	fmt.Fprintf(l.Log, "land: brought the trunk %s, at %.12s, into this worktree, which was on %.12s%s\n", l.onto, tip, head, written)
	_, err = l.git(ctx, "reset", "-q")
	return err
}

// candidateBase is the commit a worktree's change was written on: the one commit both its HEAD and the trunk's tip
// descend from. A worktree begun on a commit of the trunk with its change uncommitted is on it; one whose own commits,
// a delegate's, sit on it carries them as part of its change. A worktree whose history shares no commit with the
// trunk's, or more than one nearest, says nothing of what its change is against, and is refused.
func (l *landing) candidateBase(ctx context.Context, head, tip string) (string, error) {
	shared, err := gitauthority.Query(ctx, l.Repo, "merge-base", "--all", head, tip)
	bases := strings.Fields(string(shared))
	if err != nil || len(bases) != 1 {
		return "", fmt.Errorf("land: this worktree is on %.12s, which shares %d nearest commits with the trunk %s at %.12s (%v); a worktree commits a change written on one commit of the trunk", head, len(bases), l.onto, tip, err)
	}
	return bases[0], nil
}

// termsMoved says what the plan at the trunk's tip gives the commit's rows
// that the plan at base, the commit the change was written on, did not:
// another check, or the row no longer. A change is judged by the tip's terms,
// and one refused under terms that moved since it was written is told which
// moved and what they were.
func (l *landing) termsMoved(ctx context.Context, base, tip string) string {
	type term struct {
		check string
		held  bool
	}
	read := func(commit string) map[ref]term {
		terms := map[ref]term{}
		data, err := gitauthority.Query(ctx, l.Repo, "cat-file", "blob", commit+":"+plan.Path)
		document, parseErr := plan.Parse(data)
		if err != nil || parseErr != nil {
			return terms
		}
		for _, item := range document.Items {
			for _, step := range item.Steps {
				terms[ref{item.ID, step.ID}] = term{step.Verify, true}
			}
		}
		return terms
	}
	before, after := read(base), read(tip)
	named, _ := rows(l.Ref)
	var moved []string
	for _, row := range named {
		switch was, is := before[row], after[row]; {
		case was.held && !is.held:
			moved = append(moved, fmt.Sprintf("%s is no longer a step of it", row))
		case was.held && was != is:
			moved = append(moved, fmt.Sprintf("%s was checked by %q, and is checked by %q", row, was.check, is.check))
		}
	}
	return strings.Join(moved, "; ")
}

// landedAs is the commit the trunk already holds as the landing of the rows
// named, when the worktree has nothing left to commit. A commit stopped after
// the trunk moved and before the worktree's own HEAD did has its change on
// the trunk and still in its working tree; begun again it is brought up to
// the trunk, finds nothing of its own left and its rows gone from the plan,
// and is that commit's: no second one is made and no row is removed twice.
func (l *landing) landedAs(ctx context.Context) string {
	named, err := rows(l.Ref)
	if err != nil || len(named) == 0 || len(l.paths) != 0 {
		return ""
	}
	arguments := []string{"log", "-1", "--format=%H%n%B", "--fixed-strings", "--all-match"}
	for _, row := range named {
		arguments = append(arguments, "--grep="+plan.LandedRowTrailer+": "+row.String())
	}
	found, err := gitauthority.Query(ctx, l.Repo, append(arguments, l.builtOn())...)
	commit, body, _ := strings.Cut(string(found), "\n")
	for _, row := range named {
		if err != nil || !strings.Contains(body, "\n"+plan.LandedRowTrailer+": "+row.String()+"\n") {
			return ""
		}
	}
	return commit
}
