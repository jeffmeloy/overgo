package main

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/authoritylock"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/fsatomic"
	"overgo/internal/gitauthority"
	"overgo/internal/guard"
	"overgo/internal/landing"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/protection"
	"overgo/internal/repoanalysis"
	"overgo/internal/scorecard"
	"overgo/internal/trainingprogram"
)

// A listing gives every entry a state: finished; held, when something it
// established still uses the entry; unknown, when it could not establish the
// state, so the entry is kept; kept, when the entry's place is never finished;
// undeclared, when no line of the table names it. A line's action is what may
// be done with a finished entry of it.
const (
	stateFinished, stateHeld, stateUnknown, stateKept, stateUndeclared = "finished", "held", "unknown", "kept", "undeclared"
	actionDelete, actionReport, actionNever                            = "delete", "report", "never"

	// agentWorktrees is where the harness's agents make their helper copies.
	agentWorktrees = protection.HarnessConfigDirectory + "worktrees/"
	// noTrunk is why nothing reads as on the trunk when the main worktree is detached.
	noTrunk = "the main worktree is on no branch, so nothing says what the trunk is"
	// receiptPrefix opens the name of a listing's receipt, which ends with the trunk's commit:
	// the listings of two commits are two files, and no literal is a whole file name.
	receiptPrefix = "leftovers-"
	// closeoutPrefix opens the name of a close-out's receipt, so a close-out leaves the measured
	// listing of the same commit as it was written.
	closeoutPrefix = "closeout-"
	// registrationPage bounds one read of the store's catalog, which refuses a read with no
	// bound; it is the page cmd/overgodb's own walk of the catalog defaults to.
	registrationPage = 1000
	// pathRunes are the characters a path written in a line of text continues through, in lower case.
	// runEnd closes a run for cited: only the end of a run names a path given with runEnd after it.
	pathRunes, runEnd = "abcdefghijklmnopqrstuvwxyz0123456789_-./", "/\x00/"
	// noAnswer is the exit status with which git says no: a commit is not an ancestor, no line matches.
	noAnswer = toolExit(1)
	// removalReceipt is the file, in the process state of the trunk's checkout, that every removal
	// appends its lines to. removalLock is the file there that one removing command locks at a
	// time: nothing else keeps two from running at once, each on a listing the other changes.
	removalReceipt, removalLock = receiptPrefix + "removed.txt", receiptPrefix + "removal.lock"
	// tokenDigits is how many hex digits of the digest of a listing's finished entries its token shows.
	tokenDigits = 16
	// withdrawalKey opens the key of a withdrawal's one commit, which ends with the head of the
	// store it was made at: no two withdrawals share a key, so none is taken for another's repeat.
	withdrawalKey = "loop/leftovers/withdrawn/"
	// gateLock is the lock a commit holds in the process state of the checkout it runs in (internal/authoritylock).
	gateLock = "gate.lock"
	// commitRecord is the record of its waits that every run of a commit's checks adds to as it
	// ends (internal/landing): the one file there that says a commit ran. The ignore rule and
	// the gate's lock do not: a command that only takes that lock leaves both.
	commitRecord = "landing_waits.json"
)

// commitFiles are what a commit writes in the process state of the checkout it runs in: the
// ignore rule (internal/processlock), the gate's lock, and the records of its waits and of its
// refusals (internal/landing). Any other entry there is a session's or a loop's, and holds the copy.
var commitFiles = []string{".gitignore", gateLock, commitRecord, "landing_refusals.json"}

// place is one line of the table: somewhere files accumulate, what it holds,
// the state that makes an entry finished, the action, the function that lists
// its entries, and, on a line that deletes and on no other, the function that
// removes one finished entry. Its at is one literal, a root word and a colon
// before a slash path, and never a bare path: a directory written bare would
// make this package a reader of every document beneath it (internal/repoanalysis
// TrackedDocumentCensus). The roots checkout, data, sessions, temporary and
// cache are directories of the fact source; git, store and elsewhere are not.
type place struct {
	name, at, holds, finished, action string
	list                              func(f *facts, line place) []leftover
	remove                            func(h hygiene, path string) error
}

// leftover is one entry of a place, with the state the listing established,
// the rule that decided it, and its bytes when they were measured.
type leftover struct {
	place, action, path, state, rule string
	bytes                            int64
	measured                         bool
}

// hygiene is where a listing reads the machine, so a test supplies each fact:
// the trunk's checkout, the checkout this command runs in, the directory that
// holds the store, the store itself, which only a withdrawal opens, the
// harness's folder of this checkout's sessions, the temporary directory, the
// go build cache, this command's own executable, and the directories the
// data-root contract and the scorecards name. stores is
// what overgodb precheck -leftovers lists; registered, the file and directory
// locations the store registers; processes, the go commands and test binaries
// that run, but for this command's parent. removeTree is how a removal takes
// a directory away, which a test replaces with one that fails.
type hygiene struct {
	checkout, running, data, store, sessions, temporary, cache, executable string
	kept                                                                   []string
	stores                                                                 func() ([]leftover, error)
	registered, processes                                                  func() ([]string, error)
	// checkoutCache is how many bytes of the go build cache each registered checkout may hold.
	checkoutCache int64
	removeTree    func(path string) error
}

// facts is the fact source with what one listing reads once: git's registered
// worktrees, the trunk's checkout first; the checkout's untracked paths, a
// directory's ending in a slash; the store's registrations, or why they could
// not be read, once a line has asked for them; and the directories a line or
// the data-root contract names.
type facts struct {
	hygiene
	trees                     []landing.Worktree
	untracked, located, named []string
	unlocated                 error
	asked                     bool
	// offTrunk holds the worktrees' commits the trunk lacks, read once for all of them (offTheTrunk), and offTrunkErr
	// why that read failed; offTrunk is nil until read.
	offTrunk    map[string]bool
	offTrunkErr error
}

// leftoverPlaces is the table. A line that only data tells from another
// shares its list function with it. The last line reads what the lines before
// it named.
var leftoverPlaces = []place{
	{"helper-copy", "checkout:" + agentWorktrees, "checkouts a session or an agent made to build or test in, here and under the temporary directory", "a commit ran in it and is on the trunk, no session holds it, git does not hold it locked and no commit runs in it, and it holds nothing uncommitted, nothing ignored and nothing in its process state but what a commit writes", actionDelete, worktrees, removeCopy},
	{"worktree", "git:worktrees", "every other registered worktree but the trunk's checkout and those inside process state", "its commit is on the trunk and it holds nothing uncommitted and nothing ignored", actionReport, worktrees, nil},
	{"branch", "git:refs/heads", "local branches but the trunk", "wholly in the trunk, checked out in no worktree, and tracking no remote branch", actionDelete, branches, removeBranch},
	{"stash", "git:stash", "stashed changes", "none: a stash may hold the only copy of work", actionReport, stashes, nil},
	{"store-backup", "store:", "superseded stores and sealed backups, as overgodb precheck -leftovers lists them", "none: a backup is never deleted", actionNever, storeBackups, nil},
	{"experiment", "data:experiments/", "what the runs of each experiment wrote, an entry a child of the experiment's directory", "a directory whose experiment a committed record names, which no committed record names in a store field and no store registration names, and which holds no store, no store backup and no run that is still going, in it or in its experiment's directory", actionDelete, outputs, removeEntry},
	{"checkpoint", "data:checkpoints/", "trained models", "none: a registered model is kept", actionReport, outputs, nil},
	{"scratch", "data:scratch/", "outputs of runs that left no record", "none until a maker is recorded", actionReport, outputs, nil},
	{"data-build", "data:build/", "build outputs kept outside the module", "none: the data root is where build outputs belong", actionReport, wholeDirectory, nil},
	{"session-scratch", "sessions:", "the harness's scratch folder of each session of this checkout", "its session's end is recorded, and it holds no worktree, no location the store registers, no folder named for an open row and no name a committed line carries", actionDelete, sessionFolders, removeEntry},
	{"temporary-build", "temporary:go-build", "the folders a go command builds in", "no go command and no test binary runs, and it does not hold this command's own executable", actionDelete, temporaryBuilds, removeEntry},
	{"build-cache", "cache:", "the go build cache, which every go command rebuilds what it lacks of", "it holds more than every registered checkout's own build comes to, and no go command and no test binary runs", actionDelete, buildCache, removeEntry},
	{"bin", "checkout:bin/", "built executables", "no tracked file names it", actionReport, executables, nil},
	{scratchPlace, "checkout:tmp/", "short-lived probes, each in the folder named for the plan row that made it", "no row of its name is in the working plan or in the plan of the trunk's commit, and no committed line and no store registration names it; the scratch module's own two files are kept", actionDelete, scratchEntries, removeEntry},
	{"build", "checkout:build/", "generated build inputs", "none here: go run ./cmd/buildscrub decides", actionReport, wholeDirectory, nil},
	{"release", "checkout:dist/", "release bundles", "none: the release command's output", actionReport, wholeDirectory, nil},
	{"python-place", "checkout:scripts/python_golden_references/", "the scripts that produce golden references", "none: the one place for Python", actionNever, wholeDirectory, nil},
	{"checkout-store", "checkout:" + gitauthority.CanonicalOvergoDBDirectory + "/", "a store inside the checkout", "none: a store is never deleted", actionNever, wholeDirectory, nil},
	{"docs-untracked", "checkout:docs/", "files under docs that git does not track", "none: listed, never deleted", actionNever, untrackedUnder, nil},
	{"media-samples", "checkout:assets/", "media samples, each named by the digest of its bytes", "nothing reads it: no test and no read document carries its digest", actionReport, samples, nil},
	{"verification", "checkout:docs/verification/", "committed records of runs", "none: a record is kept, and one that names what the tree no longer has is history", actionNever, records, nil},
	{"process-state", "checkout:" + processlock.StateDirectory + "/", "locks, markers and the cycle checkout", "none: the processes that write it own it", actionNever, wholeDirectory, nil},
	{"undeclared", "elsewhere:", "directories under the checkout or the data root that no line above names", "none: give it a line, or remove it by hand", actionReport, undeclared, nil},
}

// listLeftovers reads every line's entries, each with its state, the rule
// that decided it and its bytes. It removes nothing. A line's directory is
// named, and so is what a line that never deletes lists: a superseded store
// beside the store is a backup, not an undeclared directory. With places
// named it lists those lines alone, for a removal: it reads only the facts
// they read, so a removal of helper copies never opens the store, and it
// walks only the entries a removal would take. Without measure, a close-out's
// listing of every line, no entry reads as measured, and only an entry a
// delete could take is walked.
func listLeftovers(h hygiene, measure bool, only ...string) ([]leftover, error) {
	trees, err := landing.Worktrees(context.Background(), h.checkout)
	if err != nil {
		return nil, err
	}
	f := &facts{hygiene: h, trees: trees, named: slices.Clone(h.kept)}
	if len(only) == 0 {
		untracked, err := gitRead(h.checkout, "ls-files", "--others", "--directory", "-z")
		if err != nil {
			return nil, err
		}
		f.untracked = strings.Split(untracked, "\x00")
	}
	var found []leftover
	for _, line := range leftoverPlaces {
		if len(only) != 0 && !slices.Contains(only, line.name) {
			continue
		}
		f.named = append(f.named, f.directory(line))
		for _, entry := range line.list(f, line) {
			entry.place, entry.action = line.name, line.action
			if line.action == actionNever {
				f.named = append(f.named, entry.path)
			}
			if len(only) == 0 || entry.state == stateFinished {
				entry = weighed(entry, measure)
			}
			found = append(found, entry)
		}
	}
	return found, nil
}

// weighed walks an entry of a line that deletes or reports, summing its
// regular files; a branch, a stash and an entry that is never deleted are not
// measured. The walk descends no symbolic link and no junction, which Go
// reports as irregular: a recursive delete could follow one out of the entry,
// so on a line that deletes, a finished entry that holds one, or that cannot
// be walked, is not finished. Neither is one that holds, at any depth, a
// store, a store backup or the lock of a run that is still going: those are
// never deleted, whatever line the entry is on. On a line that reports
// nothing is deleted, so its entries are only measured. Without measure only
// an entry a delete could take is walked, since the walk is what decides its
// state, and no entry reads as measured.
func weighed(entry leftover, measure bool) leftover {
	deletable, state := entry.action == actionDelete && entry.state == stateFinished, stateUnknown
	if !filepath.IsAbs(entry.path) || entry.action == actionNever || !measure && !deletable {
		return entry
	}
	err := filepath.WalkDir(entry.path, func(path string, item fs.DirEntry, err error) error {
		switch {
		case err != nil:
		case deletable && item.Type()&(fs.ModeSymlink|fs.ModeIrregular) != 0:
			err = errors.New("it holds a link a recursive delete could follow: " + path)
		case deletable && item.IsDir() && holdsStore(path):
			state, err = stateHeld, errors.New("it holds a store or a store backup, which is never deleted: "+path)
		case item.Type().IsRegular():
			var size int64
			size, err = entrySize(item)
			entry.bytes += size
		}
		return err
	})
	if deletable && err != nil {
		entry.state, entry.rule = state, err.Error()
	}
	entry.measured = measure && err == nil
	return entry
}

func entrySize(item fs.DirEntry) (int64, error) {
	info, err := item.Info()
	if err != nil {
		return 0, err
	}
	return info.Size(), nil
}

// holdsStore reports whether a directory is a store or a backup of one: by
// the name a store has, or by the seal a backup carries. A seal that is there
// and cannot be read is still a backup's.
func holdsStore(directory string) bool {
	_, err := overgodb.ReadBackupSeal(directory)
	return filepath.Base(directory) == gitauthority.CanonicalOvergoDBDirectory || !errors.Is(err, fs.ErrNotExist)
}

// directory is the directory a line names: its root word's, joined with the
// slash path after it. A root that is no directory gives none.
func (f *facts) directory(line place) string {
	word, rest, _ := strings.Cut(line.at, ":")
	base := map[string]string{"checkout": f.checkout, "data": f.data, "sessions": f.sessions, "temporary": f.temporary, "cache": f.cache}[word]
	if base == "" {
		return ""
	}
	return filepath.Join(base, rest)
}

// under reports whether path is root or lies beneath it, by file identity: a
// short name, a link or another letter case is the same place, and a path
// that does not exist lies where it would. A root that cannot be read holds
// nothing, and no path lies anywhere: an empty path is not resolved to the current folder, whose ancestors the walk
// would read.
func under(root, path string) bool {
	if path == "" {
		return false
	}
	inside, err := pathidentity.Contains(root, path)
	return err == nil && inside
}

// failed is the one entry of a place whose source failed: a failed source is
// never silence, so it reads unknown with the failure as its rule.
func failed(path string, err error) []leftover {
	return []leftover{{path: path, state: stateUnknown, rule: err.Error()}}
}

// each lists the children of directory with the state and rule decide gives
// each; a child it gives no state is not the line's. An absent directory
// holds nothing.
func each(directory string, decide func(child os.DirEntry, path string) (state, rule string)) []leftover {
	children, err := os.ReadDir(directory)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return failed(directory, err)
	}
	var found []leftover
	for _, child := range children {
		path := filepath.Join(directory, child.Name())
		if state, rule := decide(child, path); state != "" {
			found = append(found, leftover{path: path, state: state, rule: rule})
		}
	}
	return found
}

// worktrees lists the registered worktrees of one of two lines. The helper
// copies lie under the temporary directory or in the agents' folder, which is
// the directory their line names; the other line takes the rest but the
// trunk's checkout and those inside its process state. The helper line also
// lists what the agents' folder holds that git does not register.
func worktrees(f *facts, line place) []leftover {
	agents, helpers := filepath.Join(f.checkout, agentWorktrees), f.directory(line) != ""
	var found []leftover
	for _, tree := range f.trees[1:] {
		helper := under(f.temporary, tree.Root) || under(agents, tree.Root)
		if helper == helpers && !under(filepath.Join(f.checkout, processlock.StateDirectory), tree.Root) {
			state, rule := f.copyState(tree, helpers)
			found = append(found, leftover{path: tree.Root, state: state, rule: rule})
		}
	}
	if !helpers {
		return found
	}
	return append(found, each(agents, func(_ os.DirEntry, path string) (string, string) {
		if slices.ContainsFunc(f.trees, func(tree landing.Worktree) bool { return under(tree.Root, path) && under(path, tree.Root) }) {
			return "", ""
		}
		return stateUnknown, "no git link: its commit cannot be read"
	})...)
}

// offTheTrunk says whether a worktree's commit is one the trunk lacks. One rev-list answers it for every worktree:
// it lists what their commits reach and the trunk's does not, so a commit is off the trunk exactly when it is listed.
// When that list cannot be read, as when a commit is one git no longer holds, each commit is asked alone.
func (f *facts) offTheTrunk(head, trunk string) (bool, error) {
	if f.offTrunk == nil {
		var heads []string
		for _, tree := range f.trees[1:] {
			if tree.Head != "" && !slices.Contains(heads, tree.Head) {
				heads = append(heads, tree.Head)
			}
		}
		listed, err := gitRead(f.checkout, append(append([]string{"rev-list"}, heads...), "^"+trunk)...)
		f.offTrunk, f.offTrunkErr = map[string]bool{}, err
		for commit := range strings.FieldsSeq(listed) {
			f.offTrunk[commit] = true
		}
	}
	if f.offTrunkErr == nil {
		return f.offTrunk[head], nil
	}
	if _, err := gitRead(f.checkout, "merge-base", "--is-ancestor", head, trunk); !errors.Is(err, noAnswer) {
		return false, err
	}
	return true, nil
}

// copyState decides one registered worktree. It is held by a commit the trunk
// lacks, by the session its process state names, and by any path git's status
// reports, ignored ones among them; an unstaged deletion is a change unless
// every tracked file is missing, which is a copy emptied of its content. A
// worktree whose directory is gone cannot be read, so it is unknown.
//
// A helper copy is removed when it is finished, so more must hold of it. It
// is not the checkout this command runs in. Its process state holds only
// what a commit writes, which git's status then leaves out; any other entry
// there is a session's or a loop's and holds it. A commit ran in it, which
// only the record of a commit's run says: a copy that holds nothing and has
// no such record is one a session may have just made, to build in with
// nothing yet to show, and is unknown. Git does not hold it locked: a session
// locks a copy to keep it. And no commit runs in it now: the gate's lock,
// when the file is there, is taken and let go, last of all, so a copy kept
// for another reason is never probed.
func (f *facts) copyState(tree landing.Worktree, helper bool) (state, rule string) {
	trunk, written := f.trees[0], filepath.Join(tree.Root, processlock.StateDirectory)
	if trunk.Branch == "" {
		return stateUnknown, noTrunk
	}
	if off, err := f.offTheTrunk(tree.Head, trunk.Head); err != nil {
		return stateUnknown, err.Error()
	} else if off {
		return stateHeld, fmt.Sprintf("its commit %.*s is not on the trunk", commitAbbreviation, tree.Head)
	}
	if holder, err := os.ReadFile(filepath.Join(written, guard.WorktreeHolder)); err == nil {
		held, _, _ := guard.ReadHold(holder)
		return stateHeld, "the session " + held + " holds it"
	} else if !errors.Is(err, fs.ErrNotExist) {
		// A hold that cannot be read may name a session that holds the copy, so the copy is unknown, never finished
		// (SQA-384's class).
		return stateUnknown, "its hold cannot be read: " + err.Error()
	}
	locked, ran := false, !helper
	if helper {
		if same, _ := pathidentity.Same(f.running, tree.Root); same {
			return stateHeld, "it is the checkout this command runs in"
		}
		entries, _ := os.ReadDir(written)
		for _, entry := range entries {
			if !slices.Contains(commitFiles, entry.Name()) {
				return stateHeld, "its process state holds " + entry.Name() + ", which no commit writes"
			}
			locked, ran = locked || entry.Name() == gateLock, ran || entry.Name() == commitRecord
		}
	}
	status, err := gitRead(tree.Root, "status", "--porcelain=v1", "-z", "--ignored")
	paths, parseErr := repoanalysis.ParseDirtyStatus([]byte(status))
	if err = errors.Join(err, parseErr); err != nil {
		return stateUnknown, err.Error()
	}
	paths = slices.DeleteFunc(paths, func(path repoanalysis.DirtyPath) bool {
		return helper && strings.TrimSuffix(path.Path, "/") == processlock.StateDirectory
	})
	deleted := 0
	for _, path := range paths {
		if path.IndexStatus+path.WorktreeStatus == " D" {
			deleted++
		}
	}
	if len(paths) != 0 && deleted == 0 {
		return stateHeld, fmt.Sprintf("it holds %d uncommitted or ignored paths, the first %s", len(paths), paths[0].Path)
	}
	// Only a copy whose changes are deletions is asked how many files it tracks: one with every one deleted is emptied.
	if len(paths) != 0 {
		tracked, err := gitRead(tree.Root, "ls-files", "-z")
		if err != nil {
			return stateUnknown, err.Error()
		}
		if files := strings.Count(tracked, "\x00"); deleted != len(paths) || deleted != files {
			return stateHeld, fmt.Sprintf("it holds %d uncommitted or ignored paths, the first %s, %d of them deletions among its %d tracked files", len(paths), paths[0].Path, deleted, files)
		}
	}
	if !ran {
		return stateUnknown, "it has no process state that holds the record of a commit's run, " + commitRecord + ", so nothing says a commit ran in it"
	}
	if helper && tree.Locked {
		return stateHeld, "git holds it locked against removal: " + tree.Lock
	}
	if locked {
		lock, err := authoritylock.Acquire(tree.Root)
		if err != nil {
			return stateHeld, "a commit is running in it: " + err.Error()
		}
		defer lock.Close()
	}
	if len(paths) == 0 {
		return stateFinished, fmt.Sprintf("its commit %.*s is on the trunk and it holds nothing uncommitted and nothing ignored", commitAbbreviation, tree.Head)
	}
	return stateFinished, fmt.Sprintf("its commit is on the trunk and it is emptied: every one of its %d tracked files is missing from disk", deleted)
}

// branches lists the local branches but the trunk. A finished branch's rule
// names the commit it stands on, so the receipt of its removal says where
// the name pointed. The local copy of the branch a push publishes to is held.
func branches(f *facts, line place) []leftover {
	trunk := f.trees[0]
	merged, mergedErr := gitRead(f.checkout, "for-each-ref", "--merged="+trunk.Head, "--format=%(refname)", "refs/heads")
	listed, err := gitRead(f.checkout, "for-each-ref", "--format=%(refname)%00%(objectname)%00%(worktreepath)%00%(upstream)", "refs/heads")
	if err = errors.Join(err, mergedErr); err != nil {
		return failed(line.at, err)
	}
	var found []leftover
	for row := range strings.Lines(listed) {
		fields := strings.SplitN(strings.TrimRight(row, "\r\n"), "\x00", 4)
		name := fields[0]
		var commit, tree, upstream string
		if len(fields) > 1 {
			commit = fields[1]
		}
		if len(fields) > 2 {
			tree = fields[2]
		}
		if len(fields) > 3 {
			upstream = fields[3]
		}
		entry := leftover{path: name, state: stateFinished, rule: fmt.Sprintf("%s, at the commit %.*s", line.finished, commitAbbreviation, commit)}
		switch {
		case name == trunk.Branch:
			continue
		case trunk.Branch == "":
			entry.state, entry.rule = stateUnknown, noTrunk
		case name == pushedBranch:
			entry.state, entry.rule = stateHeld, "a push publishes to the remote's branch of this name, and this is its local copy"
		case upstream != "":
			entry.state, entry.rule = stateHeld, "it tracks the remote branch "+upstream
		case tree != "":
			entry.state, entry.rule = stateHeld, "the worktree "+tree+" has it checked out"
		case !slices.Contains(strings.Fields(merged), name):
			entry.state, entry.rule = stateHeld, "it holds commits the trunk lacks"
		}
		found = append(found, entry)
	}
	return found
}

// stashes lists the stashes, each with what it says it holds.
func stashes(f *facts, line place) []leftover {
	listed, err := gitRead(f.checkout, "stash", "list")
	if err != nil {
		return failed(line.at, err)
	}
	var found []leftover
	for row := range strings.Lines(listed) {
		name, described, _ := strings.Cut(strings.TrimSpace(row), ": ")
		found = append(found, leftover{path: name, state: stateUnknown, rule: line.finished + ": " + described})
	}
	return found
}

// storeBackups lists what the store's own command lists, by its kinds and
// with no rule of this command's.
func storeBackups(f *facts, line place) []leftover {
	found, err := f.stores()
	if err != nil {
		return failed(line.at, err)
	}
	return found
}

// citations reads the lines of the commit the trunk's checkout holds that
// carry the name of a line's directory with either slash, under scope and
// outside the work records, which name documents without reading them.
func (f *facts) citations(line place, scope string) ([]string, error) {
	name := filepath.Base(f.directory(line))
	arguments := []string{"grep", "-n", "-z", "-I", "-i", "-F", "-e", name + "/", "-e", name + `\`, "HEAD", "--", scope}
	for _, record := range repoanalysis.WorkRecords {
		arguments = append(arguments, ":(exclude)"+record)
	}
	found, err := gitRead(f.checkout, arguments...)
	if errors.Is(err, noAnswer) {
		// No line matches.
		err = nil
	}
	return slices.Collect(strings.Lines(found)), err
}

// cited says which of git grep's lines names path, as its document and line
// number, or nothing. A line names a path when a run of path characters in it
// carries the path from base as whole elements, in any letter case and with
// either slash: the tail of a longer name is not it, and neither is a name it
// only opens. A full stop that ends the run ends a sentence. A path that
// holds any other character, a space or a sign, lies in no run, so no line
// is found to name it however a document writes it: unnamed keeps it.
func cited(lines []string, base, path string) string {
	inside, _ := filepath.Rel(base, path)
	inside = "/" + strings.ToLower(filepath.ToSlash(inside)) + "/"
	for _, line := range lines {
		document, rest, _ := strings.Cut(line, "\x00")
		number, text, _ := strings.Cut(rest, "\x00")
		text = strings.ToLower(strings.ReplaceAll(text, `\`, "/"))
		for run := range strings.FieldsFuncSeq(text, func(r rune) bool { return !strings.ContainsRune(pathRunes, r) }) {
			// The run is closed with runEnd: a slash, a character no path holds, and a slash. A path
			// holds no such character, so it matches only in the run and the first of those slashes:
			// the run names it wherever the run carries it. A path given with runEnd after it matches
			// only where the run ends: a run that ends with it names it, and a run that goes on
			// beneath it does not.
			if strings.Contains("/"+strings.TrimRight(run, ".")+runEnd, inside) {
				return document + ":" + number + " names it"
			}
		}
	}
	return ""
}

// unnamed decides an entry that no line names and nothing else holds: it is
// finished by its line's rule, unless no line could have named it. The test
// is the search itself, on a line of no document that is the entry's own path
// and no more: when even that is not found, the search's silence says nothing
// of the entry, and it is unknown.
func unnamed(line place, base, path string) (state, rule string) {
	if cited([]string{"\x00\x00" + path}, base, path) == "" {
		return stateUnknown, "its name holds a character the search of the committed lines ends a path at, so no line that names it could be found"
	}
	return stateFinished, line.finished
}

// storeFields keeps, of git grep's lines, those of a field whose key is
// store. A record's field opens a line with its key and a colon, and a line
// that opens with white space continues the field above it: a path on a
// continuation line is the store's as surely as one on the first. Each record
// is read whole, at the commit the lines came from; a line whose record or
// whose number cannot be read fails the listing, so it never reads as no field.
func (f *facts) storeFields(lines []string) ([]string, error) {
	var kept []string
	for _, line := range lines {
		document, rest, _ := strings.Cut(line, "\x00")
		number, _, _ := strings.Cut(rest, "\x00")
		text, err := gitRead(f.checkout, "cat-file", "blob", document)
		rows := strings.Split(text, "\n")
		at, numberErr := strconv.Atoi(number)
		if err = errors.Join(err, numberErr); err != nil || at < 1 || at > len(rows) {
			return nil, fmt.Errorf("git grep's line %q is no numbered line of its record: %v", line, err)
		}
		for at > 1 && strings.TrimLeft(rows[at-1], " \t") != rows[at-1] {
			at--
		}
		if strings.HasPrefix(strings.ToLower(rows[at-1]), "store:") {
			kept = append(kept, line)
		}
	}
	return kept, nil
}

// outputs lists a data directory's entries: the children of each experiment's
// directory on the line that deletes, the directory's own children on a line
// that reports. An entry is held by a committed record's line that names it,
// and by a store registration that is it, lies beneath it or holds it. Only
// the line that deletes finishes one, and then only a directory whose
// experiment a committed record names: a file there is a log, a marker or a
// lock whose owner nothing says, and an experiment with no record has nothing
// that keeps its result. On that line a record holds an entry only through a
// store field: a record names a run's output directory to say where the run
// wrote, which keeps nothing once the record is committed, and the rule of an
// entry so named says where. A run that is still going holds every entry of
// the experiment whose own directory it writes in: its lock lies there, above
// the entries, where the walk of an entry never sees it. The lock is probed
// only when its file is there, since taking it makes the file.
func outputs(f *facts, line place) []leftover {
	directory := f.directory(line)
	lines, err := f.citations(line, "docs")
	holding := lines
	if err == nil && line.action == actionDelete {
		holding, err = f.storeFields(lines)
	}
	if err != nil {
		return failed(directory, err)
	}
	located := f.locatedUnder(directory)
	decide := func(child os.DirEntry, path string) (string, string) {
		if at := cited(holding, f.data, path); at != "" {
			return stateHeld, at
		}
		for _, location := range located {
			if under(path, location) || under(location, path) {
				return stateHeld, "the store registers " + location
			}
		}
		switch {
		case f.unlocated != nil:
			return stateUnknown, f.unlocated.Error()
		case line.action != actionDelete:
			return stateUnknown, line.finished
		case !child.IsDir():
			return stateUnknown, "a file beside an experiment's outputs, and nothing says whose"
		case cited(lines, f.data, filepath.Dir(path)) == "":
			return stateUnknown, "no committed record names its experiment"
		}
		state, rule := unnamed(line, f.data, path)
		if at := cited(lines, f.data, path); at != "" {
			rule += "; " + at + " outside a store field, which keeps nothing"
		}
		return state, rule
	}
	if line.action != actionDelete {
		return each(directory, decide)
	}
	var found []leftover
	beside := each(directory, func(experiment os.DirEntry, path string) (string, string) {
		if !experiment.IsDir() {
			return decide(experiment, path)
		}
		found = append(found, each(path, decide)...)
		return "", ""
	})
	return append(beside, found...)
}

// executables lists a directory of the checkout whose entries a tracked file
// may name, anywhere in the tree.
func executables(f *facts, line place) []leftover {
	lines, err := f.citations(line, ".")
	if err != nil {
		return failed(f.directory(line), err)
	}
	return each(f.directory(line), func(_ os.DirEntry, path string) (string, string) {
		if at := cited(lines, f.checkout, path); at != "" {
			return stateHeld, at
		}
		return unnamed(line, f.checkout, path)
	})
}

// locatedUnder is the store's registrations that lie in directory, so that
// each entry there is compared with those alone: a comparison is by file
// identity and reads the disk. The store is read when the first line asks,
// so a listing of lines that never ask does not open it.
func (f *facts) locatedUnder(directory string) (inside []string) {
	if !f.asked {
		f.located, f.unlocated = f.registered()
		f.asked = true
	}
	for _, location := range f.located {
		if under(directory, location) {
			inside = append(inside, location)
		}
	}
	return inside
}

// trunkPlan reads the plan of the commit the trunk's checkout holds. A main
// worktree on no branch has no trunk, so no plan of it either.
func (f *facts) trunkPlan() (committed plan.Plan, err error) {
	trunk := f.trees[0]
	if trunk.Branch == "" {
		return committed, errors.New(noTrunk)
	}
	document, err := gitRead(f.checkout, "cat-file", "blob", trunk.Head+":"+plan.Path)
	if err == nil {
		committed, err = plan.Parse([]byte(document))
	}
	return committed, err
}

// scratchEntries lists the children of the checkout's scratch folder, where
// nothing accumulates: an entry is finished unless something holds it. The
// scratch module's own two files are kept. An entry is held while the working
// plan holds a row of its name, while a committed line names it, while the
// store registers a location in it, and while the plan of the trunk's commit
// holds a row of its name; a plan holds a row in any letter case, since two
// names that differ only in case are one folder on Windows. Every other entry
// is finished, a loose file and a folder no row was named for among them,
// which the deleting command removes when it is asked; a commit clears only
// the folders of the rows it landed (clearFinished). A plan, a trunk or registrations that cannot be read,
// and a name no committed line could be found to carry, leave unknown what
// they might have held; so does the walk that measures an entry, when it
// cannot read it or finds a link in it.
func scratchEntries(f *facts, line place) []leftover {
	directory := f.directory(line)
	lines, err := f.citations(line, ".")
	if err != nil {
		return failed(directory, err)
	}
	working, workingErr := plan.Load(filepath.Join(f.checkout, plan.Path))
	committed, trunkErr := f.trunkPlan()
	located := f.locatedUnder(directory)
	return each(directory, func(child os.DirEntry, path string) (state, rule string) {
		name, holder := child.Name(), cited(lines, f.checkout, path)
		for _, location := range located {
			if same, _ := pathidentity.Same(path, location); holder == "" && (same || under(path, location)) {
				holder = "the store registers " + location
			}
		}
		holds := func(document plan.Plan) bool {
			return slices.ContainsFunc(document.Items, func(row plan.Item) bool { return strings.EqualFold(row.ID, name) })
		}
		switch {
		case name == "go.mod" || name == "go.sum":
			return stateKept, "the scratch module's own file"
		case workingErr != nil:
			return stateUnknown, workingErr.Error()
		case holds(working):
			return stateHeld, "the working plan holds its row"
		case holder != "":
			return stateHeld, holder
		case trunkErr != nil:
			return stateUnknown, trunkErr.Error()
		case holds(committed):
			return stateHeld, "the plan of the trunk's commit holds its row"
		case f.unlocated != nil:
			return stateUnknown, f.unlocated.Error()
		}
		return unnamed(line, f.checkout, path)
	})
}

// sessionFolders lists the harness's folder of each session of this checkout: every folder in the one named for the
// checkout's path, computed by a rule read off their names, so an absent one is reported as the path tried, not as no
// session; and, in each other folder of the temporary directory's claude folder, the folders named by a session this
// checkout recorded, its process state holding a loop_state-<session> file for each. Since 2026-11-07 the harness has
// also kept this checkout's sessions under folders named by a hash (claude/bebbf49200dd4b2b held 47 of them, 3.0 GiB,
// on 2026-11-09), and a session folder is named by its id whatever its parent, so the parent is never guessed. Each is
// decided by sessionState.
func sessionFolders(f *facts, line place) []leftover {
	rows := sync.OnceValues(f.openRows)
	finished := func(_ os.DirEntry, path string) (string, string) { return f.sessionState(line, path, rows) }
	var found []leftover
	if _, err := os.Stat(f.sessions); err != nil {
		found = failed(f.sessions, err)
	} else {
		found = each(f.sessions, finished)
	}
	stateDirectory := filepath.Join(f.checkout, processlock.StateDirectory)
	states, err := os.ReadDir(stateDirectory)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return append(found, failed(stateDirectory, err)...)
	}
	recorded := map[string]bool{}
	for _, state := range states {
		if session, named := strings.CutPrefix(state.Name(), guard.SessionState("")+"-"); named {
			recorded[session] = true
		}
	}
	harness := filepath.Join(f.temporary, "claude")
	parents, err := os.ReadDir(harness)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return append(found, failed(harness, err)...)
	}
	for _, parent := range parents {
		directory := filepath.Join(harness, parent.Name())
		if !parent.IsDir() || strings.EqualFold(filepath.Clean(directory), filepath.Clean(f.sessions)) {
			continue
		}
		found = append(found, each(directory, func(child os.DirEntry, path string) (string, string) {
			if child.IsDir() && recorded[child.Name()] {
				return finished(child, path)
			}
			return "", ""
		})...)
	}
	return found
}

// sessionState decides one session folder by the tmp line's rule with one more keeper, the running session: it is held
// while its session's end is unrecorded, by the session-end hook, the lead's -end-session or a hold whose process has
// exited (guard.SessionEnded), since only a positive sign ends a session; and, once ended, while it holds a worktree,
// which the helper-copy line judges first so nothing uncommitted goes with the folder, a location the store registers, a
// folder named for an open row, as tmp/<row>/ is kept and as a session keeps a probe past its end, or a name a committed
// line carries. Otherwise it is finished, and the walk still holds it for a link or a store in it (weighed).
func (f *facts) sessionState(line place, path string, rows func() (map[string]bool, error)) (state, rule string) {
	session := filepath.Base(path)
	if !guard.SessionEnded(f.checkout, session) {
		return stateHeld, "its session's end is not recorded: the session-end hook records it, and go run ./cmd/loop -leftovers -end-session " + session + " records one that ended before the hook"
	}
	for _, tree := range f.trees[1:] {
		if under(path, tree.Root) {
			return stateHeld, "it holds the worktree " + tree.Root + ", which the helper-copy line judges first"
		}
	}
	if located := f.locatedUnder(path); len(located) != 0 {
		return stateHeld, "the store registers " + located[0]
	} else if f.unlocated != nil {
		return stateUnknown, f.unlocated.Error()
	}
	open, err := rows()
	if err != nil {
		return stateUnknown, err.Error()
	}
	// A row's folder lies in the session folder or in a folder of it, its scratchpad.
	children, _ := os.ReadDir(path)
	for _, child := range children {
		inner, _ := os.ReadDir(filepath.Join(path, child.Name()))
		for _, folder := range append(slices.Clone(inner), child) {
			if folder.IsDir() && open[strings.ToLower(folder.Name())] {
				return stateHeld, "it holds a folder named for the open row " + folder.Name()
			}
		}
	}
	arguments := []string{"grep", "-n", "-I", "-i", "-F", "-e", session, "HEAD", "--", "."}
	for _, record := range repoanalysis.WorkRecords {
		arguments = append(arguments, ":(exclude)"+record)
	}
	found, err := gitRead(f.checkout, arguments...)
	switch {
	case errors.Is(err, noAnswer):
	case err != nil:
		return stateUnknown, err.Error()
	default:
		named, _, _ := strings.Cut(found, "\n")
		return stateHeld, "a committed line names it: " + named
	}
	return stateFinished, line.finished
}

// openRows are the ids, in small letters, of the rows the working plan and the plan of the trunk's commit hold.
func (f *facts) openRows() (map[string]bool, error) {
	working, err := plan.Load(filepath.Join(f.checkout, plan.Path))
	if err != nil {
		return nil, err
	}
	committed, err := f.trunkPlan()
	if err != nil {
		return nil, err
	}
	open := map[string]bool{}
	for _, document := range []plan.Plan{working, committed} {
		for _, row := range document.Items {
			open[strings.ToLower(row.ID)] = true
		}
	}
	return open, nil
}

// temporaryBuilds lists the folders whose name opens with the line's. The
// processes are read here, after every line before it has ended its own
// subprocesses: the store's listing is a go command.
func temporaryBuilds(f *facts, line place) []leftover {
	directory, prefix := filepath.Split(f.directory(line))
	running, err := f.processes()
	return each(directory, func(child os.DirEntry, path string) (string, string) {
		switch {
		case !strings.HasPrefix(child.Name(), prefix):
			return "", ""
		case under(path, f.executable):
			return stateHeld, "it holds this command's own executable"
		case err != nil:
			return stateUnknown, err.Error()
		case len(running) != 0:
			return stateHeld, "a go command or a test binary runs: " + running[0]
		}
		return stateFinished, line.finished
	})
}

// The go build cache keeps its entries in cacheParts directories, each named
// by the first byte of an entry's hash, so cachePart, one of them, holds one
// part in cacheParts of the cache whatever the cache holds. The cache is keyed
// by a checkout's path, so each registered checkout may hold of its own the
// greatest fall of free space a landing that landed recorded in the week
// (landing.WeekLandingFall, space-week/do), none where none recorded one.
const (
	cacheParts = 256
	cachePart  = "00"
)

// buildCache lists the go build cache as one entry. Its size is read from one
// of its parts and not from a walk of it all, which every commit would pay
// for. A cache that holds no more than every registered checkout's own build
// comes to is held, and so is a larger one while a go command or a test
// binary runs, since that command reads and writes it. Removed, it is rebuilt
// by the next go command, entry by entry.
func buildCache(f *facts, line place) []leftover {
	directory := f.directory(line)
	if _, err := os.Lstat(directory); errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	var part int64
	sample := filepath.Join(directory, cachePart)
	walkErr := filepath.WalkDir(sample, func(path string, item fs.DirEntry, err error) error {
		if path == sample && errors.Is(err, fs.ErrNotExist) {
			return nil
		}
		if err != nil || !item.Type().IsRegular() {
			return err
		}
		size, err := entrySize(item)
		part += size
		return err
	})
	entry := leftover{path: directory, state: stateFinished, rule: line.finished}
	holds, allowed := part*cacheParts, int64(len(f.trees))*f.checkoutCache
	switch running, err := f.processes(); {
	case walkErr != nil:
		entry.state, entry.rule = stateUnknown, walkErr.Error()
	case holds <= allowed:
		entry.state, entry.rule = stateHeld, fmt.Sprintf("it holds about %d bytes, no more than the %d that the builds of %d registered checkouts come to", holds, allowed, len(f.trees))
	case err != nil:
		entry.state, entry.rule = stateUnknown, err.Error()
	case len(running) != 0:
		entry.state, entry.rule = stateHeld, "a go command or a test binary runs: "+running[0]
	}
	return []leftover{entry}
}

// untrackedUnder lists the checkout's untracked paths under a line's
// directory, which the checkout holds itself.
func untrackedUnder(f *facts, line place) []leftover {
	var found []leftover
	for _, path := range f.untracked {
		if strings.HasPrefix(path, filepath.Base(f.directory(line))+"/") {
			found = append(found, leftover{path: filepath.Join(f.checkout, path), state: stateKept, rule: line.finished})
		}
	}
	return found
}

// samples lists the documents the checkout holds under a line's directory,
// tracked or not yet ignored, by the census a commit's checks hold every
// document to. One that something names is held. One that nothing reads is
// finished, whether a later sample replaced it or an export wrote it and no
// record names it yet: the listing cannot tell the two apart, and a commit's
// checks refuse either.
func samples(f *facts, line place) []leftover {
	census, err := repoanalysis.CheckoutDocuments(context.Background(), f.checkout)
	if err != nil {
		return failed(f.directory(line), err)
	}
	live := repoanalysis.LiveDocuments(census)
	_, beneath, _ := strings.Cut(line.at, ":")
	var found []leftover
	for _, document := range census {
		if !strings.HasPrefix(document.Path, beneath) {
			continue
		}
		entry := leftover{path: filepath.Join(f.checkout, document.Path), state: stateHeld, rule: "named by " + strings.Join(slices.Concat(document.Writers, document.Readers, document.ReferencedBy), ", ")}
		if !live[document.Path] {
			entry.state, entry.rule = stateFinished, line.finished
		}
		found = append(found, entry)
	}
	return found
}

// records lists the records of runs the checkout holds under a line's
// directory, at any depth, each kept. One whose text names a path or a test
// the tree no longer has is history: its rule says what it names, and the
// record stays as it was written. A record that is no text, a picture, names
// nothing.
func records(f *facts, line place) []leftover {
	documents, err := repoanalysis.TrackedDocuments(context.Background(), f.checkout)
	if err != nil {
		return failed(f.directory(line), err)
	}
	_, beneath, _ := strings.Cut(line.at, ":")
	texts := map[string]string{}
	var found []leftover
	for _, document := range documents {
		if !strings.HasPrefix(document, beneath) {
			continue
		}
		path := filepath.Join(f.checkout, document)
		if data, err := os.ReadFile(path); err == nil && utf8.Valid(data) {
			texts[path] = string(data)
		}
		found = append(found, leftover{path: path, state: stateKept, rule: line.finished})
	}
	absent := map[string][]string{}
	for _, dead := range repoanalysis.DeadReferences(f.checkout, texts) {
		// A reference holds no colon, so the last one ends the record's path.
		at := strings.LastIndex(dead, ": ")
		absent[dead[:at]] = append(absent[dead[:at]], dead[at+len(": "):])
	}
	for index, entry := range found {
		if names := absent[entry.path]; len(names) != 0 {
			found[index].rule = "history: it names what the tree no longer has: " + strings.Join(names, ", ")
		}
	}
	return found
}

// wholeDirectory lists a line's directory as one entry when it is there:
// kept on a line that never deletes, and unknown on one that reports.
func wholeDirectory(f *facts, line place) []leftover {
	directory, state := f.directory(line), stateUnknown
	if _, err := os.Lstat(directory); errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if line.action == actionNever {
		state = stateKept
	}
	return []leftover{{path: directory, state: state, rule: line.finished}}
}

// undeclared lists the directories nothing names: among the checkout's
// untracked ones, which git lists without a walk, and among the data root's
// own when the checkout does not hold it. A directory above a named one is
// read one level and its directories are tested the same way, since git
// lists a wholly untracked directory once.
func undeclared(f *facts, line place) (found []leftover) {
	var test func(path string, above bool)
	test = func(path string, above bool) {
		for _, directory := range f.named {
			if under(directory, path) {
				return
			}
			above = above || under(path, directory)
		}
		if !above {
			found = append(found, leftover{path: path, state: stateUndeclared, rule: line.finished})
			return
		}
		// Two statements: the read appends to found through test, and Go does not say
		// whether an append reads its slice before or after a call among its operands.
		unread := each(path, func(child os.DirEntry, inner string) (string, string) {
			if child.IsDir() {
				test(inner, false)
			}
			return "", ""
		})
		found = append(found, unread...)
	}
	for _, path := range f.untracked {
		if strings.HasSuffix(path, "/") {
			test(filepath.Join(f.checkout, path), false)
		}
	}
	if !under(f.checkout, f.data) {
		test(f.data, true)
	}
	return found
}

// readTool runs one tool that only reads and returns what it printed; a
// failure carries what it wrote to standard error.
func readTool(environment []string, arguments ...string) (string, error) {
	var printed, diagnostics strings.Builder
	err := runToolEnv(environment, nil, &printed, &diagnostics, arguments...)
	if err != nil {
		err = fmt.Errorf("%s: %w: %s", strings.Join(arguments, " "), err, strings.TrimSpace(diagnostics.String()))
	}
	return printed.String(), err
}

// gitRead runs one git command that only reads, in directory. A command
// whose answer is no, or nothing, fails with noAnswer.
func gitRead(directory string, arguments ...string) (string, error) {
	return readTool(gitauthority.ReaderEnvironment(), append([]string{"git", "-C", directory, "--no-replace-objects"}, arguments...)...)
}

// decodeStoreLeftovers reads the list overgodb precheck -leftovers printed:
// each store an earlier operation left, with its kind and whether it is the
// newest of that kind.
func decodeStoreLeftovers(printed []byte) (found []leftover, err error) {
	var listed []struct {
		Path, Kind string
		Keep       bool
	}
	if err := json.Unmarshal(printed, &listed); err != nil {
		return nil, fmt.Errorf("overgodb precheck -leftovers: %w", err)
	}
	for _, store := range listed {
		if store.Path == "" || store.Kind == "" {
			return nil, fmt.Errorf("overgodb precheck -leftovers listed an entry with no path or no kind: %s", printed)
		}
		found = append(found, leftover{path: filepath.Clean(store.Path), state: stateKept, rule: fmt.Sprintf("a %s is never deleted (the newest of its kind: %v)", store.Kind, store.Keep)})
	}
	return found, nil
}

// storeLocations reads the paths of the locations on this machine that the
// store at root registers, through a read-only open.
func storeLocations(root string, page int) ([]string, error) {
	store, err := overgodb.OpenReadOnly(root)
	if err != nil {
		return nil, err
	}
	defer store.Close()
	located, err := localLocations(store, page)
	var values []string
	for _, location := range located {
		values = append(values, location.Value)
	}
	return values, err
}

// localLocations reads the locations on this machine, a file's and a
// directory's, that an open store registers, each with its artifact, a page
// of the store's catalog at a time.
func localLocations(store *overgodb.Store, page int) (located []artifact.Location, err error) {
	query, ctx := overgodb.Query{Projection: overgodb.ProjectArtifacts, MaxResults: page}, context.Background()
	for {
		result, err := store.Query(ctx, query)
		if err != nil {
			return nil, err
		}
		for _, descriptor := range result.Artifacts {
			locations, err := store.Locations(ctx, descriptor.ID)
			if err != nil {
				return nil, err
			}
			for _, location := range locations {
				if location.Kind != artifact.LocationRemote {
					located = append(located, location)
				}
			}
		}
		if query.Cursor = result.Next; query.Cursor == nil {
			return located, nil
		}
	}
}

// goProcesses returns, of the processes that run, the go commands and test
// binaries but for the process parent: go run is this command's own parent.
// A list that names no process is refused, since this command itself runs.
func goProcesses(listed []landing.Process, parent int) (running []string, err error) {
	if len(listed) == 0 {
		return nil, errors.New("the process list names no process")
	}
	for _, process := range listed {
		name := strings.TrimSuffix(strings.ToLower(process.Name), ".exe")
		if (name == "go" || strings.HasSuffix(name, ".test")) && process.ID != parent {
			running = append(running, process.Name)
		}
	}
	return running, nil
}

// leftoversCommand prints the listing, an entry a line of six fields (action,
// state, bytes, place, path, rule) and then the table, a line a place with
// what the listing found there, and writes the same text as a receipt in the
// process state of the trunk's checkout: the guard refuses to redirect this
// command's output into a file. It removes nothing. As a campaign's close-out
// it measures no bytes, prints after the table each finished entry of a line
// that deletes once more, so those are the last entry lines, and then the
// counts; it names its receipt apart from a listing's, and it fails while
// such an entry remains.
func leftoversCommand(h hygiene, closeout bool, output io.Writer) error {
	found, err := listLeftovers(h, !closeout)
	head, headErr := gitRead(h.checkout, "rev-parse", "HEAD")
	if err = errors.Join(err, headErr, processlock.EnsureStateDirectory(h.checkout)); err != nil {
		return err
	}
	var text strings.Builder
	entries, states, bytes, prefix := map[string]int{}, map[string]int{}, map[string]int64{}, receiptPrefix
	var refusing []leftover
	write := func(entry leftover) {
		size := "-"
		if entry.measured {
			size = fmt.Sprint(entry.bytes)
			bytes[entry.place] += entry.bytes
		}
		fmt.Fprintf(&text, "%s\t%s\t%s\t%s\t%s\t%s\n", entry.action, entry.state, size, entry.place, entry.path, strings.Join(strings.Fields(entry.rule), " "))
	}
	for _, entry := range found {
		write(entry)
		entries[entry.place]++
		entries[entry.place+entry.state]++
		states[entry.state]++
		if entry.action == actionDelete && entry.state == stateFinished {
			refusing = append(refusing, entry)
		}
	}
	for _, line := range leftoverPlaces {
		fmt.Fprintf(&text, "# %s at %s: %s; finished: %s; a finished entry: %s; %d entries, %d bytes measured, %d finished\n",
			line.name, line.at, line.holds, line.finished, line.action, entries[line.name], bytes[line.name], entries[line.name+stateFinished])
	}
	if closeout {
		prefix = closeoutPrefix
		for _, entry := range refusing {
			write(entry)
		}
		fmt.Fprintf(&text, "loop: close-out listed %d entries: %d unknown, %d undeclared, %d finished on a line whose action is delete\n",
			len(found), states[stateUnknown], states[stateUndeclared], len(refusing))
	}
	receipt := filepath.Join(h.checkout, processlock.StateDirectory, prefix+head[:min(len(head), commitAbbreviation)]+".txt")
	if err := os.WriteFile(receipt, []byte(text.String()), clioptions.PrivateFileMode); err != nil {
		return err
	}
	if _, err = fmt.Fprintf(output, "%sloop: wrote this listing to %s\n", text.String(), receipt); err != nil || !closeout {
		return err
	}
	return closeoutRefusal(refusing, receipt)
}

// closeoutRefusal is why a close-out fails while the entries given remain,
// and nothing when none does. A commit's checks keep only the end of what a
// failed check printed, so it names no entry: it counts them by line and ends
// with the total, the receipt that lists each, and the command that removes
// a place's finished entries (deleteLeftovers).
func closeoutRefusal(refusing []leftover, receipt string) error {
	if len(refusing) == 0 {
		return nil
	}
	counts := map[string]int{}
	for _, entry := range refusing {
		counts[entry.place]++
	}
	var lines []string
	for _, line := range leftoverPlaces {
		if count := counts[line.name]; count != 0 {
			lines = append(lines, fmt.Sprintf("%s %d", line.name, count))
		}
	}
	return fmt.Errorf("close-out is refused while finished entries remain on lines whose action is delete: %s; %d in all, each listed last in %s; remove them with go run ./cmd/loop -leftovers -delete <place>",
		strings.Join(lines, ", "), len(refusing), receipt)
}

// sessionFolderName turns a checkout's path into the name of the folder the
// harness keeps that checkout's sessions in, as cmd/loophook memoryTexts
// turns it into the name of its memory folder. The folders seen also turn an
// underscore and a dot into a hyphen; a folder not found is reported as the
// path tried.
var sessionFolderName = strings.NewReplacer(":", "-", `\`, "-", "/", "-")

// said is one line of a removal: what was done with an entry or would be,
// its bytes when they were measured, its place, its path, and the rule or the
// failure, on one line.
func (entry leftover) said(verb, rule string) string {
	size := "-"
	if entry.measured {
		size = fmt.Sprint(entry.bytes)
	}
	return fmt.Sprintf("%s\t%s\t%s\t%s\t%s\n", verb, size, entry.place, entry.path, strings.Join(strings.Fields(rule), " "))
}

// removeEntry removes a finished entry that is a path on disk and no more: an
// experiment's output, a build folder, a scratch entry, which may be a file.
func removeEntry(h hygiene, path string) error { return h.removeTree(path) }

// removeCopy removes a helper copy's directory and then has git clear that
// one registration, only once the directory is gone: asked while it stands,
// git removes the directory itself and follows a junction in it, which is how
// 170 GB of weights were lost. It never prunes, which would also clear the
// registration of a copy whose directory is gone and whose state is unknown.
// When git refuses, a copy locked since it was listed, the failure says what
// is so by then: the directory is gone and the registration stays.
func removeCopy(h hygiene, path string) error {
	if err := h.removeTree(path); err != nil {
		return err
	}
	if _, err := os.Lstat(path); !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("%s is still there after its removal (%v), so git keeps its registration", path, err)
	}
	if err := gitWrite(h.checkout, "worktree", "remove", path); err != nil {
		return fmt.Errorf("its directory is gone, and git still registers it: %w", err)
	}
	return nil
}

// removeBranch deletes a local branch as git does when it is merged, and
// never by force: a branch git finds unmerged stays.
func removeBranch(h hygiene, name string) error {
	return gitWrite(h.checkout, "branch", "-d", strings.TrimPrefix(name, "refs/heads/"))
}

// removing takes the lock of the one removal that runs at a time, without
// waiting: a second removal is refused, since each acts on a listing of its own.
func (h hygiene) removing() (*processlock.Lock, error) {
	if err := processlock.EnsureStateDirectory(h.checkout); err != nil {
		return nil, err
	}
	lock, err := processlock.Acquire(filepath.Join(h.checkout, processlock.StateDirectory, removalLock), clioptions.PrivateFileMode)
	if err != nil {
		return nil, fmt.Errorf("another removal holds the lock, or it cannot be taken, so nothing was removed: %w", err)
	}
	return lock, nil
}

// removeFinished removes each finished entry of a listing of one line, by
// that line's remover, and writes a line for each to output and to the
// receipt in the process state of the trunk's checkout: the word given for
// what was done, removed or withdrawn, or left with
// the failure, or part-removed when the failure came after the entry left its
// path, so that no line says an entry stands that does not: its directory is
// gone, or stands under the other name the failure gives. A failure goes on
// to the next entry; the failures are returned together.
func (h hygiene) removeFinished(remove func(h hygiene, path string) error, commit func() error, done string, found []leftover, output io.Writer) error {
	receipt, err := os.OpenFile(filepath.Join(h.checkout, processlock.StateDirectory, removalReceipt), os.O_APPEND|os.O_CREATE|os.O_WRONLY, clioptions.PrivateFileMode)
	if err != nil {
		return err
	}
	if commit != nil {
		if err := commit(); err != nil {
			return errors.Join(err, receipt.Close())
		}
	}
	for _, entry := range found {
		if entry.state != stateFinished {
			continue
		}
		did := entry.said(done, entry.rule)
		if failure := remove(h, entry.path); failure != nil {
			verb := "left"
			if _, gone := os.Lstat(entry.path); filepath.IsAbs(entry.path) && errors.Is(gone, fs.ErrNotExist) {
				verb = "part-removed"
			}
			did, err = entry.said(verb, failure.Error()), errors.Join(err, fmt.Errorf("%s: %w", entry.path, failure))
		}
		_, receiptErr := io.WriteString(receipt, did)
		_, outputErr := io.WriteString(output, did)
		err = errors.Join(err, receiptErr, outputErr)
	}
	return errors.Join(err, receipt.Close())
}

// deleteLeftovers is the one command that removes leftovers. Named a place
// whose finished entries are deleted, it lists that place afresh under the
// removal lock and prints a line for each finished entry, a line with its
// state and rule for every other, and a token: the first digits of a digest
// over each finished entry's path, bytes and rule. It removes nothing until
// it is given that token back, and then only if the place still lists the
// same: the entries removed are the ones a listing showed. Who runs it
// decides nothing, and the table's rule for the place decides what goes.
func deleteLeftovers(h hygiene, name, token string, output io.Writer) error {
	at := slices.IndexFunc(leftoverPlaces, func(line place) bool { return line.name == name && line.remove != nil })
	if at < 0 {
		return fmt.Errorf("-delete names a place whose finished entries are deleted, one of %s, and %q is none of them", strings.Join(deletingPlaces(), ", "), name)
	}
	lock, err := h.removing()
	if err != nil {
		return err
	}
	defer lock.Close()
	found, err := listLeftovers(h, true, name)
	if err != nil {
		return err
	}
	if agreed, err := confirmed(found, token, "remove", "removed", "the place "+name, output); !agreed {
		return err
	}
	return h.removeFinished(leftoverPlaces[at].remove, nil, "removed", found, output)
}

// deletingPlaces names, in the table's order, the places whose finished
// entries are deleted. The deleting command takes any one of them, and a
// confirmed commit clears them all.
func deletingPlaces() []string {
	var names []string
	for _, line := range leftoverPlaces {
		if line.remove != nil {
			names = append(names, line.name)
		}
	}
	return names
}

// scratchPlace is the place of the checkout's scratch folder, tmp, in the leftovers table.
const scratchPlace = "tmp"

// landedRows are the rows a landing's reference names, item/step each, comma-separated.
func landedRows(reference string) []string {
	if landing.IsPlanOnlyRef(reference) {
		return nil
	}
	var rows []string
	for named := range strings.SplitSeq(reference, ",") {
		if row, _, _ := strings.Cut(strings.TrimSpace(named), "/"); row != "" {
			rows = append(rows, row)
		}
	}
	return rows
}

// landedRowFolder says path is the scratch folder of one of the rows landed: a directory named for the row, in any
// letter case. A loose file of the row's name is no row's folder, and stays for the deleting command (SQA-479).
func landedRowFolder(path string, landed []string) bool {
	info, err := os.Lstat(path)
	return err == nil && info.IsDir() && slices.ContainsFunc(landed, func(row string) bool { return strings.EqualFold(filepath.Base(path), row) })
}

// clearFinished is what a confirmed commit does so that nothing accumulates:
// the deleting command's own removal, with no token, of every place whose
// finished entries are deleted. Under the removal lock, taken without
// waiting, it lists each place afresh, in the table's order, and removes its
// finished entries by that line's remover, a line for each in the receipt.
// It has no rule of its own for what is finished and no list of its own of
// what it clears, and it fails nothing: what it did, or why it could not, is
// the sentence it returns. From the scratch folder it clears only the folders
// of the rows it landed, once nothing holds them: an entry no row is named
// for is listed by -leftovers and left, since a commit must not delete work a
// row has not yet been filed for (the owner's review of 2026-11-23: a commit
// deleted tmp/krea-degrid, the readings of a row being filed, scratch-kept).
func clearFinished(h hygiene, landed []string) string {
	lock, err := h.removing()
	if err != nil {
		return "nothing was cleared: " + err.Error()
	}
	defer lock.Close()
	var said strings.Builder
	unclaimed := 0
	for _, line := range leftoverPlaces {
		if line.remove == nil {
			continue
		}
		found, failure := listLeftovers(h, true, line.name)
		if line.name == scratchPlace {
			found = slices.DeleteFunc(found, func(entry leftover) bool {
				if entry.state == stateFinished && !landedRowFolder(entry.path, landed) {
					unclaimed++
					return true
				}
				return false
			})
		}
		if failure == nil {
			failure = h.removeFinished(line.remove, nil, "removed", found, &said)
		}
		err = errors.Join(err, failure)
	}
	text := fmt.Sprintf("cleared %d of %d finished entries of %s, a line for each in %s", strings.Count("\n"+said.String(), "\nremoved\t"),
		strings.Count(said.String(), "\n"), strings.Join(deletingPlaces(), ", "), filepath.Join(h.checkout, processlock.StateDirectory, removalReceipt))
	if unclaimed > 0 {
		text += fmt.Sprintf("; %s keeps %d entries no landed row is named for, listed by -leftovers", scratchPlace, unclaimed)
	}
	if err != nil {
		text += "; " + strings.Join(strings.Fields(err.Error()), " ")
	}
	return text
}

// confirmed is the half of a removal that removes nothing, which the deleting
// and the withdrawing command share. With no token it prints the listing, a
// line for each finished entry under the verb it would be taken by and a line
// with its state and rule for every other, and then the listing's token. With
// a token that is this listing's it prints only the lines of what is kept and
// reports that the caller may go on, to write a line for each entry it takes;
// a token that is not is refused, naming what holds the entries listed. The
// verb is given as it is asked and as done.
func confirmed(found []leftover, token, verb, done, holder string, output io.Writer) (bool, error) {
	var listing strings.Builder
	digest, finished := sha256.New(), 0
	for _, entry := range found {
		if entry.state != stateFinished {
			listing.WriteString(entry.said("kept", entry.state+": "+entry.rule))
			continue
		}
		finished++
		fmt.Fprintf(digest, "%s\x00%d\x00%s\x00", entry.path, entry.bytes, entry.rule)
		if token == "" {
			listing.WriteString(entry.said("would-"+verb, entry.rule))
		}
	}
	shown := hex.EncodeToString(digest.Sum(nil))[:tokenDigits]
	switch {
	case token == "":
		_, err := fmt.Fprintf(output, "%sloop: nothing was %s; to %s the %d entries marked would-%s, run this again with -confirm %s\n", listing.String(), done, verb, finished, verb, shown)
		return false, err
	case token != shown:
		return false, fmt.Errorf("-confirm %s is not the token of what %s holds now: list it again, and confirm what that listing shows", token, holder)
	}
	_, err := io.WriteString(output, listing.String())
	return err == nil, err
}

// withdrawRegistrations is the one command that withdraws from the store the
// locations of a run's checkpoints, so that the run's directory, once its
// record is committed, reads finished and the deleting command can take it.
// It is the deleting command's sibling: it lists under the removal lock,
// prints a token, changes nothing until it is given that token back, and
// writes its lines to the same receipt. Only locations are withdrawn: every
// identity and every edge stays in the store, and no file is touched.
//
// The directory is a run's output: inside the experiments folder, and named
// itself by a committed record. For each folder in it that holds a checkpoint
// document, the locations withdrawn are those the store registers under that
// folder for the checkpoint, for its weights and their parts, for the
// momentum its resume document holds, and for each model the store says the
// checkpoint produced, with that model's components. Every other location
// under the directory is listed as kept and not touched: a model registered
// from a file there that no checkpoint of the run produced is a prototype,
// which is never withdrawn, whatever serves it, uses it or was made from it.
//
// A component other models also hold loses only its location in the
// checkpoint's folder. When that would leave it no location on this machine,
// the whole withdrawal is refused if one of those models is served, by an
// active alias, or is one no checkpoint of the run produced: whether a model
// is served is read only to refuse, never as grounds to withdraw.
func withdrawRegistrations(h hygiene, directory, token string, output io.Writer) error {
	f := &facts{hygiene: h}
	line := leftoverPlaces[slices.IndexFunc(leftoverPlaces, func(line place) bool { return line.name == "experiment" })]
	directory, err := filepath.Abs(directory)
	lines, citeErr := f.citations(line, "docs")
	switch experiments := f.directory(line); {
	case err != nil || citeErr != nil:
		return errors.Join(err, citeErr)
	case !under(experiments, directory) || under(directory, experiments):
		return fmt.Errorf("-withdraw names the output directory of a run, inside %s, and %s is not inside it", experiments, directory)
	// The record names the directory itself. A line that names only something beneath it does not
	// count: a record of one run names its experiment's folder that way, and that folder would
	// stand for every run in it, one no record names among them, whose weights the deleting
	// command takes once nothing registers them, because it asks only that the experiment be named.
	case cited(lines, h.data, directory+runEnd) == "":
		return fmt.Errorf("no committed record names %s, so nothing says the record of its run is kept: nothing is withdrawn", directory)
	}
	lock, err := h.removing()
	if err != nil {
		return err
	}
	defer lock.Close()
	// The store is opened for writing only to withdraw. An open store reads as it was when it was
	// opened, and the one commit is held to that head: a store another process has changed since
	// the listing was read refuses it, and is listed again.
	open := overgodb.OpenReadOnly
	if token != "" {
		open = overgodb.Open
	}
	store, err := open(h.store)
	if err != nil {
		return err
	}
	defer store.Close()
	// owned names, for each artifact a checkpoint of the run accounts for, the folders of those checkpoints.
	ctx, owned := context.Background(), map[artifact.ID][]string{}
	err = filepath.WalkDir(directory, func(path string, item fs.DirEntry, err error) error {
		if err != nil || item.Name() != trainingprogram.CheckpointFilename {
			return err
		}
		document, err := os.ReadFile(path)
		checkpoint, parseErr := trainingprogram.ParseCheckpoint(document)
		if err = errors.Join(err, parseErr); err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		members := []artifact.ID{checkpoint.ID(), checkpoint.Weights}
		sidecar, err := store.Parents(ctx, checkpoint.Resume)
		for _, edge := range sidecar {
			if edge.Relation == artifact.RelationContains {
				members = append(members, edge.Parent)
			}
		}
		produced, producedErr := store.Children(ctx, checkpoint.ID())
		for _, edge := range produced {
			if edge.Relation == artifact.RelationProducedBy && edge.Child.Kind() == artifact.KindModel {
				members = append(members, edge.Child)
			}
		}
		err = errors.Join(err, producedErr)
		// The range reads the members as they stood when it began: a component that a manifest
		// adds is accounted for, and is not itself read for a manifest.
		for _, member := range members {
			manifest, _, manifestErr := store.Manifest(ctx, member)
			err = errors.Join(err, manifestErr)
			for _, component := range manifest.Components {
				members = append(members, component.Artifact)
			}
		}
		for _, member := range members {
			owned[member] = append(owned[member], filepath.Dir(path))
		}
		return err
	})
	located, locatedErr := localLocations(store, registrationPage)
	if err = errors.Join(err, locatedErr); err != nil {
		return err
	}
	var found []leftover
	var withdrawn []artifact.LocationEvent
	// staying counts, for each artifact, the locations on this machine the withdrawal leaves it.
	staying := map[artifact.ID]int{}
	for _, location := range located {
		entry := leftover{place: line.name, path: location.Value, state: stateKept, rule: "not a run's checkpoint: a location of " + location.Artifact.String()}
		if slices.ContainsFunc(owned[location.Artifact], func(folder string) bool { return under(folder, location.Value) }) {
			entry.state, entry.rule = stateFinished, "a location of "+location.Artifact.String()+", which a checkpoint in the folder accounts for"
			removed := location
			if managed, ok := artifact.EncodeManagedLocation(store.DataRoots(), removed.Value); ok {
				removed.Value = managed.String()
			}
			withdrawn = append(withdrawn, artifact.LocationEvent{Location: removed, Action: artifact.LocationRemove})
		} else {
			if location.Artifact.Kind() != artifact.KindModel {
				staying[location.Artifact]++
			} else {
				root := location.Value
				if location.Kind == artifact.LocationFile {
					root = filepath.Dir(root)
				}
				if _, err := artifact.CanonicalLocalLocation(location.Artifact, artifact.LocationDirectory, root); err == nil {
					staying[location.Artifact]++
				}
			}
			if !under(directory, location.Value) {
				continue
			}
		}
		found = append(found, entry)
	}
	// served holds each model an active alias names; an alias that is no activation names none,
	// and marks only the identity no model has.
	served := map[artifact.ID]bool{}
	err = store.VisitAliases(ctx, "", func(alias overgodb.AliasView) error {
		model, _, _ := modelrecipe.ParseActiveAlias(alias.Name)
		served[model] = true
		return nil
	})
	for _, event := range withdrawn {
		if served[event.Artifact] && staying[event.Artifact] == 0 {
			err = errors.Join(err, fmt.Errorf("the model %s is served and the withdrawal would leave it no directory on this machine: nothing is withdrawn", event.Artifact))
		}
		holders, holdersErr := store.Children(ctx, event.Artifact)
		err = errors.Join(err, holdersErr)
		for _, edge := range holders {
			if model := edge.Child; staying[event.Artifact] == 0 && edge.Relation == artifact.RelationContains && model.Kind() == artifact.KindModel && (served[model] || owned[model] == nil) {
				err = errors.Join(err, fmt.Errorf("the model %s is served, or is one no checkpoint of this run produced, and the withdrawal would leave its component %s no location on this machine: nothing is withdrawn", model, event.Artifact))
			}
		}
	}
	if err != nil {
		return err
	}
	if agreed, err := confirmed(found, token, "withdraw", "withdrawn", "the store under "+directory, output); !agreed || len(withdrawn) == 0 {
		return err
	}
	head, _ := store.Head()
	var committed artifact.CommitID
	err = h.removeFinished(func(hygiene, string) error { return nil }, func() error {
		id, err := store.Commit(ctx, artifact.Batch{Key: withdrawalKey + head.String(), ExpectedHead: &head, Locations: withdrawn})
		if err == nil {
			committed = id
		}
		return err
	}, "withdrawn", found, output)
	if err != nil && committed.Valid() {
		return fmt.Errorf("withdrawal committed at %s; receipt or output failed: %w", committed, err)
	}
	return err
}

// realMachine reads, for the repository the current directory is a worktree
// of, the real machine a listing, a removal and a commit's clearing act on.
// The checkout is the trunk's, which git lists first, so a listing, a removal
// and their receipts are the same from any worktree; the store is the one
// named, or the one the data-root contract gives that checkout.
func realMachine(store string) (h hygiene, err error) {
	trees, err := landing.Worktrees(context.Background(), loopWorktree)
	running, absErr := filepath.Abs(loopWorktree)
	if err = errors.Join(err, absErr); err != nil {
		return h, err
	}
	h = hygiene{checkout: trees[0].Root, running: running, temporary: os.TempDir(), removeTree: fsatomic.RemoveTree}
	fall, err := landing.WeekLandingFall(h.checkout, time.Now())
	if err != nil {
		return h, err
	}
	h.checkoutCache = int64(fall)
	roots, err := dataroot.Resolve()
	if err != nil {
		return h, err
	}
	if roots.Store, err = filepath.Abs(cmp.Or(strings.TrimSpace(store), roots.Store)); err != nil {
		return h, err
	}
	if h.executable, err = os.Executable(); err != nil {
		return h, err
	}
	cache, err := readTool(os.Environ(), "go", "env", "GOCACHE")
	if err != nil {
		return h, err
	}
	h.store, h.data, h.cache = roots.Store, filepath.Dir(roots.Store), strings.TrimSpace(cache)
	h.sessions = filepath.Join(os.TempDir(), "claude", sessionFolderName.Replace(h.checkout))
	h.kept = []string{roots.Store, roots.Models, roots.Models, roots.Datasets, roots.Checkpoints, roots.Store, roots.References(), roots.Libraries(), scorecard.Directory(roots.Store)}
	h.stores = func() ([]leftover, error) {
		printed, err := readTool(loopEnvironment(), "go", "-C", h.checkout, "run", "./cmd/overgodb", "precheck", "-leftovers", "-repo", roots.Store, "-checkout", h.checkout)
		if err != nil {
			return nil, err
		}
		return decodeStoreLeftovers([]byte(printed))
	}
	h.registered = func() ([]string, error) { return storeLocations(roots.Store, registrationPage) }
	h.processes = func() ([]string, error) {
		listed, err := landing.Processes()
		if err != nil {
			return nil, err
		}
		return goProcesses(listed, os.Getppid())
	}
	return h, nil
}

// leftoversFor lists the leftovers of the real machine, or, named a place,
// removes that place's finished entries as deleteLeftovers does, or, named a
// run's directory, withdraws its checkpoints' locations as
// withdrawRegistrations does. With closeout, and neither named, it is the
// campaign's close-out check.
func leftoversFor(store, deleting, withdrawing, token string, closeout bool, output io.Writer) error {
	h, err := realMachine(store)
	switch {
	case err != nil:
		return err
	case deleting != "":
		return deleteLeftovers(h, deleting, token, output)
	case withdrawing != "":
		return withdrawRegistrations(h, withdrawing, token, output)
	}
	return leftoversCommand(h, closeout, output)
}
