package landing

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/planverify"
)

// undoSection opens the message's account of the undo run.
const undoSection = "Checked by undoing:"

// What the message's account of the undo run says of each check, which the history reads back (undoProof): a check
// that failed, after what it failed on; one that failed before a test asserted anything; and a rule by which none ran.
const (
	undoFails           = " fails: "
	undoBeforeAssertion = " fails before a test asserts anything, so it is no evidence: "
	undoExempt          = "none run: "
)

// undoOverrun is how many times the wall a check took with the change its tests without the change run before they are
// said: they are the same tests, and the change's wall holds its build besides.
const undoOverrun = 2

// undoLog serializes a verifier's progress and its asynchronous warning.
type undoLog struct {
	mu  sync.Mutex
	out io.Writer
}

// Write keeps a complete progress or warning message together on the landing log.
func (log *undoLog) Write(p []byte) (int, error) {
	log.mu.Lock()
	defer log.mu.Unlock()
	return log.out.Write(p)
}

// overrunClock says, by say, a run without the change whose tests outlast bound: timed from began, the moment its first
// test binary starts, not the command's, since the run first builds the production the change's run found built. On
// 2026-11-16 three undo runs that rebuilt and failed within seconds were each said to wait (undo-overrun/do). stop ends
// the clock and waits for any warning already writing to the log.
func overrunClock(bound time.Duration, say func()) (began, stop func()) {
	var mu sync.Mutex
	var timer *time.Timer
	var warning sync.WaitGroup
	stopped := false
	began = func() {
		mu.Lock()
		defer mu.Unlock()
		if timer == nil && !stopped {
			warning.Add(1)
			timer = time.AfterFunc(bound, func() {
				defer warning.Done()
				say()
			})
		}
	}
	stop = func() {
		mu.Lock()
		if !stopped && timer != nil && timer.Stop() {
			warning.Done()
		}
		stopped = true
		mu.Unlock()
		warning.Wait()
	}
	return began, stop
}

// undo runs the landed steps' checks on the change with the production Go it wrote restored to the commit it builds
// on, and its tests and the stages' own rewrites kept, whatever each check runs (undo-every-check/every-kind). A check
// that passes there proves nothing of the change and is refused; one that fails on a test's assertion caught it; any
// check that fails before a test asserts anything, such as a package or browser discovery build failure, is no evidence
// and is said so. Only changes without production edits beyond comments and layout skip this run.
func (l *landing) undo(ctx context.Context) error {
	restored, checks, none, err := l.undoable(ctx)
	if err != nil {
		return err
	}
	if none != "" {
		l.undone = []string{none}
		return nil
	}
	l.undone, l.unevidenced = nil, nil
	// Each check is judged with the production its own steps list restored, a tree for each such set: in a batch, a
	// step's check ran with every step's production restored, and a step of tests alone was refused beside steps with
	// production (undo-every-check/per-step).
	type undoneTree struct{ tree, said string }
	trees := map[string]undoneTree{}
	for _, check := range checks {
		own := l.restoredFor(check, restored)
		if len(own) == 0 {
			l.undone = append(l.undone, check+": "+undoExempt+"its steps list no production Go the change wrote")
			continue
		}
		set := strings.Join(own, "\n")
		undone, built := trees[set]
		if !built {
			tree, said, release, err := l.undoTree(ctx, fmt.Sprintf("undone-%d", len(trees)), own)
			if err != nil {
				return err
			}
			defer release()
			undone = undoneTree{tree, said}
			trees[set] = undone
		}
		tree, said := undone.tree, undone.said
		// A run without the change that outlasts twice the check's run with it is said, with the tree it runs in: a check
		// that waits on what only the change sends waits for ever without it, and on 2026-11-15 turn-holder/do's undo run
		// of TestAWaiterSaysEachNewHolder held the gate 32 minutes before its probes were found and ended by hand
		// (waiter-bound/do). The clock says and ends nothing (TestNoClockEndsWorkInsideTheMachine): a run ended by hand
		// fails before a test asserts, and is no evidence.
		began, stop := func() {}, func() {}
		shown := l.Log
		if wall, timed := l.passedWalls[check]; timed && l.Log != nil {
			shown = &undoLog{out: l.Log}
			began, stop = overrunClock(undoOverrun*wall, func() {
				fmt.Fprintf(shown, "land: with %s, the tests of %s have run %s since they started, twice the %s it took with the change: it may wait on what only the change sends; ending its processes in %s ends it as no evidence\n",
					said, check, (undoOverrun * wall).Round(time.Second), wall.Round(time.Second), tree)
			})
		}
		_, err := ExecuteCheck(ctx, tree, check, l.commandEnvironment(tree, []string{}), shown, began)
		stop()
		// A child ending on its own can give no evidence. Cancelling
		// the landing itself must stop verification here (SQA-1061).
		if cause := context.Cause(ctx); cause != nil {
			return cause
		}
		failure, _, _ := strings.Cut(fmt.Sprint(err), "\n")
		switch {
		case err == nil:
			return fmt.Errorf("land: a check passes with the change's production files restored, so it proves nothing of the change; make it fail without the change: %q, with %s", check, said)
		case errors.Is(err, planverify.ErrAssertion):
			l.undone = append(l.undone, "with "+said+", "+check+undoFails+failure)
		default:
			l.undone = append(l.undone, "with "+said+", "+check+undoBeforeAssertion+failure)
			l.unevidenced = append(l.unevidenced, check)
		}
	}
	// A check that does not build without the change is no evidence, and the landing says so where it is read: in its
	// log, its message's Change section and its trailer (Undo-Evidence: none), which git log counts. It is not refused:
	// a refusal asking each such step for a line of reason refused 10 of 61 recorded landings, and the reasons were one
	// sentence repeated (the owner's review, 2026-11-14).
	if len(l.unevidenced) > 0 && l.Log != nil {
		fmt.Fprintf(l.Log, "land: %s has no undo evidence: %s do not build without the change, so no assertion is shown to catch its absence\n",
			l.Ref, strings.Join(l.unevidenced, "; "))
	}
	return nil
}

// undoable is what the undo run restores, the production the change wrote, and the checks it runs, each the landed
// steps' checks; or, where it runs none, what the message says instead.
func (l *landing) undoable(ctx context.Context) (restored, checks []string, none string, err error) {
	// Resolve production embeds in both trees. Listing only the candidate loses
	// the old file on a rename, so the restored directive fails to compile before a test can run.
	tree := newTreeAt(ctx, l.Repo, l.candidate)
	changes, err := compareFiles(tree, l.head, false)
	if err != nil {
		return nil, nil, "", err
	}

	for _, name := range l.written {
		if compiledByName(name) {
			restored = append(restored, name)
			continue
		}
		if moduleFile(name) || !slices.Contains(changes.data, name) {
			continue
		}
		filled, err := embedders(changes.base, tree, name)
		if err != nil {
			return nil, nil, "", err
		}
		for _, owner := range filled {
			if len(owner.names) > 0 {
				restored = append(restored, name)
				break
			}
		}
	}
	checks = slices.DeleteFunc(slices.Clone(l.verifiers), func(check string) bool { return strings.TrimSpace(check) == "" })
	if len(restored) == 0 {
		none = undoExempt + "the change touches no production Go"
		return restored, checks, none, nil
	}
	// A production file whose edit is only comments and layout changes nothing a check can catch, as the declaration
	// diff the lanes read says (codeChanges.silent), so it is not restored: a comment's fix could not land alone, no
	// check able to fail without it (plan-tool-friction).
	restored = slices.DeleteFunc(restored, changes.code.silent)
	if len(restored) == 0 {
		none = undoExempt + "the change's production Go changes only its comments and layout"
	}
	return restored, checks, none, nil
}

// restoredFor is the production the change wrote that a check's steps list: what the undo run restores for it.
func (l *landing) restoredFor(check string, restored []string) []string {
	files, listed := l.checkFiles[check]
	if !listed || files == nil {
		return restored
	}
	return slices.DeleteFunc(slices.Clone(restored), func(path string) bool {
		return !slices.ContainsFunc(files, func(file string) bool {
			return path == file || strings.HasPrefix(path, strings.TrimSuffix(file, "/")+"/")
		})
	})
}

// restoredTo says which production Go the undo run restored, and to which commit.
func restoredTo(restored []string, head string) string {
	return fmt.Sprintf("%s restored to %.12s", strings.Join(restored, ", "), head)
}

// undoTree checks out the commit the change builds on with the change's files kept but restored, the production Go
// it wrote, and returns it, what says so, and what removes it.
func (l *landing) undoTree(ctx context.Context, name string, restored []string) (tree, said string, release func(), err error) {
	tree, release, err = l.treeAt(ctx, name)
	if err != nil {
		return "", "", nil, err
	}
	// The change's other files, its tests among them, are kept, and so is its deletion of a file other than production
	// Go, which stays as it was: a test the change moves to another file would otherwise be declared twice, and its
	// package would build in neither tree (test-reuse, 2026-11-11).
	carry := func() error {
		kept, err := l.git(ctx, append([]string{"ls-tree", "-r", "--name-only", l.candidate, "--"}, l.paths...)...)
		if err != nil {
			return err
		}
		var carried, present []string
		for path := range strings.Lines(kept) {
			path = strings.TrimSpace(path)
			present = append(present, path)
			if !slices.Contains(restored, path) {
				carried = append(carried, path)
			}
		}
		if len(carried) > 0 {
			if _, err := l.git(ctx, append([]string{"-C", tree, "checkout", l.candidate, "--"}, carried...)...); err != nil {
				return err
			}
		}
		for _, path := range l.paths {
			if slices.Contains(restored, path) || slices.Contains(present, path) {
				continue
			}
			if err := os.Remove(filepath.Join(tree, filepath.FromSlash(path))); err != nil && !errors.Is(err, fs.ErrNotExist) {
				return err
			}
		}
		return nil
	}
	if err := carry(); err != nil {
		release()
		return "", "", nil, err
	}
	return tree, restoredTo(restored, l.head), release, nil
}

// undoEvidenceTrailer is the trailer of a landing whose undo run is no evidence, so git log counts such landings
// (git log --grep="Undo-Evidence: none").
const undoEvidenceTrailer = "Undo-Evidence"

// unevidencedNote is the line that opens a message's Change section when its undo run is no evidence: what the
// undo section says at its end, said where a reader starts.
func (l *landing) unevidencedNote() string {
	return "- No undo evidence: " + strings.Join(l.unevidenced, "; ") +
		" do not build with the change's production Go restored, so no assertion here is shown to catch its absence."
}

// treeAt checks the commit the change builds on out in a worktree of its own, named name in the scratch, and returns
// it and what removes it.
func (l *landing) treeAt(ctx context.Context, name string) (string, func(), error) {
	if err := l.bindRoots(); err != nil {
		return "", nil, err
	}
	tree := filepath.Join(l.scratch, name)
	remove, err := gitauthority.DetachedCheckout(ctx, l.Repo, tree, l.head)
	if err != nil {
		return "", nil, err
	}
	return tree, func() {
		if removed := remove(); removed != nil {
			fmt.Fprintf(l.Log, "land: the worktree %s a check ran in is left: %v\n", tree, removed)
		}
	}, nil
}
