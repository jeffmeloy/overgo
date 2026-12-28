package landing

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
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
	// An unset key is git config's silent exit 1, no error (Matches).
	configured, err := gitauthority.Matches(ctx, repo, "config", "--get", trunkBranchConfig)
	if err != nil {
		return "", "", err
	}
	if ref := strings.TrimSpace(string(configured)); strings.HasPrefix(ref, "refs/heads/") {
		return trees[0].Root, ref, nil
	}
	return trees[0].Root, trees[0].Branch, nil
}

// releaseTurn leaves the candidate worktree locked until the run ends.
func (l *landing) releaseTurn() error {
	release := l.turn
	l.turn = nil
	if release != nil {
		return release()
	}
	return nil
}

// holdTurn takes the repository's one turn for a commit. Of the
// commits begun in its worktrees one runs and the others wait here, each with
// its candidate in its own worktree, so no two check trees that only one of
// them can publish onto the trunk as it stands. The run records its own wait.
func (l *landing) holdTurn(ctx context.Context) (release func() error, err error) {
	if _, l.branch, err = trunkOf(ctx, l.Repo); err != nil {
		return nil, err
	}
	// The lock of a repository's one commit turn is in the process state of its trunk's checkout.
	path, err := processlock.LandingTurnLock.Place(l.home)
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

// writtenOn says, in the refusal of a change whose files the trunk changed since, which commit it was written on: the
// history puts such a refusal down to the trunk that moved.
const writtenOn = "which this change was written on"

// integrate brings the trunk's tip into a worktree that is not the trunk's
// own checkout, before anything of the commit is read: a linked worktree's,
// or the one a change from a ref is landed in (enterFrom). Such a worktree's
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
		outputs, findErr := l.generated()
		if findErr != nil {
			return errors.Join(err, findErr)
		}
		paths := strings.Split(contested, "\n")
		if slices.ContainsFunc(paths, func(path string) bool { return !slices.Contains(outputs, path) }) {
			settle := fmt.Sprintf("bring the trunk's %.12s into this worktree and settle them, then commit again", tip)
			if l.From != "" {
				settle = fmt.Sprintf("rebase %s onto the trunk's %.12s where it was written and settle them (git rebase %.12s in that clone, after git fetch of the trunk), then land it again", l.From, tip, tip)
			}
			return fmt.Errorf("land: the trunk %s changed since %.12s, %s, files this change also changes: %s; %s",
				l.onto, head, writtenOn, strings.ReplaceAll(contested, "\n", ", "), settle)
		}
		// Leave the candidate index and its stat data intact for read-tree -u.
		// Resolve only the generated outputs in a separate index.
		const index = "merge-index"
		if _, err := l.indexCommand(ctx, index, "read-tree", tree); err != nil {
			return err
		}
		if _, err := l.indexCommand(ctx, index, append([]string{"restore", "--staged", "--source=" + tip, "--"}, paths...)...); err != nil {
			return err
		}
		resolved, err := l.indexCommand(ctx, index, "write-tree")
		if err != nil {
			return err
		}
		tree = strings.TrimSpace(resolved)
		l.refreshDesign = slices.Contains(paths, workbenchDesign)
		fmt.Fprintf(l.Log, "land: using the trunk copies of %s for derivation\n", strings.Join(paths, ", "))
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

// fromDirectory is the worktree, in the landing's scratch, that a change from a ref is landed in (enterFrom).
const fromDirectory = "from"

// enterFrom makes the change a ref holds (Options.From) the landing's: the ref is resolved, fetched from a clone's
// directory where it names one, checked, and checked out on no branch in a worktree of the trunk's repository in the
// landing's scratch, which the landing then runs in as it does in any linked worktree: brought up to the trunk's tip
// (integrate), its whole change taken with its step's list widened by what it wrote beyond it (widen), and published
// onto the trunk, whose checkout follows (trunkFollows). The trunk's checkout is neither read nor written for the
// change before that follow, so another session's edits there stay as they are. The ref is a revision the trunk's
// repository resolves (a branch, a commit, a ref fetched into refs/landing/), or the directory of a clean clone or
// worktree, with :<revision> where it is not HEAD there, fetched into refs/landing/<item>/<step> and removed with the
// worktree; either is pinned to the one commit it names as the landing starts. Refused, each with what to do next: a
// ref for a landing of the plan alone, a directory that holds uncommitted changes, a ref that names no commit, one that
// shares no single nearest commit with the trunk, and one whose change edits the plan or the review's files, which the
// lead lands from the trunk's checkout: a changed check lands before its step (plan -setverify, then loop -land plan),
// and a step's files widen by themselves.
func (l *landing) enterFrom(ctx context.Context) (release func() error, err error) {
	if IsPlanOnlyRef(l.Ref) {
		return nil, fmt.Errorf("land: -from %s lands a step's change, and %q names no step; land the plan alone from the trunk's checkout: go run ./cmd/loop -land %s", l.From, l.Ref, PlanOnlyRef)
	}
	if _, l.branch, err = trunkOf(ctx, l.Repo); err != nil {
		return nil, err
	}
	if l.branch == "" {
		return nil, fmt.Errorf("land: the trunk's checkout %s is on no branch, so a change from %s has nothing to land onto; check the trunk's branch out there: git switch <branch>", l.home.Checkout(), l.From)
	}
	trunk := l.Repo
	var fetched string
	release = func() error {
		var errs []error
		if l.Repo != trunk {
			_, removed := l.runIn(context.WithoutCancel(ctx), trunk, gitauthority.RepositoryEnvironment(), "git", gitauthority.WriterArguments("worktree", "remove", "--force", l.Repo)...)
			errs = append(errs, removed)
		}
		if fetched != "" {
			_, deleted := l.runIn(context.WithoutCancel(ctx), trunk, gitauthority.RepositoryEnvironment(), "git", gitauthority.WriterArguments("update-ref", "-d", fetched)...)
			errs = append(errs, deleted)
		}
		return errors.Join(errs...)
	}
	revision := l.From
	if directory, there := cloneOf(l.From); directory != "" {
		dirty, err := dirtyTree(ctx, directory)
		if err != nil {
			return release, fmt.Errorf("land: -from %s: %s is no checkout git reads: %w; name <clone directory>:<branch> of a clone that holds the change", l.From, directory, err)
		}
		if len(dirty) > 0 {
			var paths []string
			for _, entry := range dirty {
				paths = append(paths, entry.Path)
			}
			return release, fmt.Errorf("land: -from %s: %s holds uncommitted changes, %s, which a landing of its commit would leave behind; commit them there or put them aside (git -C %s status), then land again", l.From, directory, strings.Join(paths, ", "), directory)
		}
		named, err := rows(l.Ref)
		if err != nil {
			return release, err
		}
		fetched = "refs/landing/" + named[0].String()
		if _, err := l.git(ctx, "fetch", "--quiet", "--no-tags", "--no-write-fetch-head", directory, "+"+there+":"+fetched); err != nil {
			fetched = ""
			return release, fmt.Errorf("land: -from %s: %s holds no %s to fetch: %w; name <clone directory>:<branch> of a clone that holds the change", l.From, directory, there, err)
		}
		revision = fetched
	}
	read := func(arguments ...string) (string, error) {
		output, err := gitauthority.Query(ctx, trunk, arguments...)
		return strings.TrimSpace(string(output)), err
	}
	commit, err := read("rev-parse", "--verify", "--end-of-options", revision+"^{commit}")
	if err != nil {
		return release, fmt.Errorf("land: -from %s names no commit the trunk's repository holds: %w; name a branch or commit of it, a ref fetched into refs/landing/, or <clone directory>:<branch>", l.From, err)
	}
	shared, err := read("merge-base", "--all", commit, l.branch)
	if bases := strings.Fields(shared); err != nil || len(bases) != 1 {
		return release, fmt.Errorf("land: -from %s is on %.12s, which shares %d nearest commits with the trunk %s (%v): a change lands from a ref written on one commit of the trunk; rebase it onto the trunk in its clone (git rebase %s) and land it again", l.From, commit, len(bases), l.branch, err, l.branch)
	}
	edited, err := read(append([]string{"diff", "--name-only", shared, commit, "--"}, reviewerFiles...)...)
	if err != nil {
		return release, err
	}
	if edited != "" {
		return release, fmt.Errorf("land: -from %s changes %s since %.12s, which it was written on: the plan and the review's files are the trunk checkout's, and a step's files widen by themselves; take them out of the change in its clone (git checkout %.12s -- %s, then commit) and land it again, and land a changed check first from the trunk's checkout: go run ./cmd/plan -setverify <item> <step> -vcmd <check>, then go run ./cmd/loop -land %s",
			l.From, strings.ReplaceAll(edited, "\n", ", "), shared, shared, strings.ReplaceAll(edited, "\n", " "), PlanOnlyRef)
	}
	tree := filepath.Join(l.scratch, fromDirectory)
	if _, err := l.git(ctx, "worktree", "add", "--quiet", "--detach", tree, commit); err != nil {
		return release, err
	}
	l.Repo = tree
	fmt.Fprintf(l.Log, "land: %s is %.12s, written on the trunk's %.12s; it lands from %s\n", l.From, commit, shared, tree)
	return release, nil
}

// cloneOf reads a -from that names a checkout's directory, a clone's or a worktree's, alone or followed by
// :<revision>, and gives the directory and the revision it names there, HEAD where none is named; a -from that names no
// checkout gives none. A checkout's directory holds its .git, so a folder of the repository is no checkout.
func cloneOf(from string) (directory, revision string) {
	checkout := func(directory string) bool {
		_, err := os.Stat(filepath.Join(directory, ".git"))
		return err == nil
	}
	directory, revision = from, "HEAD"
	if at := strings.LastIndex(from, ":"); at > 0 && !checkout(from) {
		directory, revision = from[:at], from[at+1:]
	}
	if revision == "" || !checkout(directory) {
		return "", ""
	}
	return directory, revision
}
