package processcontrol

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"

	"overgo/internal/fsatomic"
)

const (
	unixTurnRecordSuffix      = ".turn.json"
	unixTurnLockSuffix        = ".turn.lock"
	unixTransactionLockSuffix = ".tx.lock"
	unixResourceLockSuffix    = ".res.lock"
	unixWaiterToken           = ".waiter."
	unixBackgroundSuffix      = ".background"
	unixHolderToken           = ".holder."
	unixRefusedToken          = ".refused."
	unixPartToken             = ".part."
	unixMemberStagePrefix     = ".staging."
)

var unixWaiterSeq atomic.Uint64

// TurnsHeld lists each active turn held by another process whose name begins with prefix.
func TurnsHeld(prefix string) ([]string, error) {
	records, err := heldTurnRecords(prefix)
	held := make([]string, len(records))
	for index, record := range records {
		held[index] = holderSaid(record, true)
	}
	return held, err
}

func heldTurnRecords(prefix string) ([]turnRecord, error) {
	dir, err := unixResourceDir()
	if err != nil {
		return nil, err
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	self := uint32(os.Getpid())
	var held []turnRecord
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasPrefix(name, unixResourcePrefix) {
			continue
		}
		if !strings.HasSuffix(name, unixTurnRecordSuffix) {
			if err := pruneDeadUnixEntry(dir, name, self); err != nil {
				return nil, err
			}
			continue
		}
		path := filepath.Join(dir, name)
		data, err := os.ReadFile(path)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, fmt.Errorf("processcontrol: read turn record %s: %w", path, err)
		}
		// A turn record is written whole and moved into place (recordTurn), so one that does not decode is corrupt.
		var record turnRecord
		if err := json.Unmarshal(data, &record); err != nil {
			return nil, fmt.Errorf("processcontrol: turn record %s: %w", path, err)
		}
		if record.Process == self {
			continue
		}
		live, err := isUnixTurnLive(record.Name, record.Process)
		if err != nil {
			return nil, err
		}
		if live {
			if strings.HasPrefix(record.Name, prefix) {
				held = append(held, record)
			}
		} else if record.Process == 0 || !ProcessAlive(int(record.Process)) {
			if err := pruneDeadUnixTurnRecord(record.Name, path); err != nil {
				return nil, err
			}
		}
	}
	return held, nil
}

// parseUnixEntryPID parses the leading decimal process id that follows token in a resource filename.
func parseUnixEntryPID(name, token string) (uint32, bool) {
	_, after, ok := strings.Cut(name, token)
	if !ok {
		return 0, false
	}
	pidStr, _, _ := strings.Cut(after, ".")
	return entryPID(pidStr)
}

// entryPID is the process id a resource filename names after its token; a name whose id does not read as one, the
// only failures ParseUint has, is no process's entry.
func entryPID(text string) (uint32, bool) {
	pid64, err := strconv.ParseUint(text, 10, 32)
	if errors.Is(err, strconv.ErrSyntax) || errors.Is(err, strconv.ErrRange) {
		return 0, false
	}
	return uint32(pid64), true
}

// removeUnlockedFile unlinks path only when it already exists and no process holds an flock on it (unlock); one gone
// before it is opened is gone already.
func removeUnlockedFile(path string) error {
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("processcontrol: prune %s: %w", path, err)
	}
	return unlock(path, f)
}

// removeGone unlinks a dead process's file; one another scan removed first is gone already.
func removeGone(path string) error {
	if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("processcontrol: prune %s: %w", path, err)
	}
	return nil
}

// pruneDeadUnixEntry removes, during a directory scan, a lock file no process holds, which its last holder had left as
// it ended, and a dead process's member, refusal, or temp record file.
func pruneDeadUnixEntry(dir, name string, self uint32) error {
	path := filepath.Join(dir, name)
	if strings.HasSuffix(name, unixTurnLockSuffix) || strings.HasSuffix(name, unixTransactionLockSuffix) ||
		strings.HasSuffix(name, unixResourceLockSuffix) || strings.Contains(name, unixPartToken) {
		return removeUnlockedFile(path)
	}
	dead := func(pid uint32) bool { return pid != self && (pid == 0 || !ProcessAlive(int(pid))) }
	for _, token := range []string{unixHolderToken, unixWaiterToken} {
		if pid, ok := parseUnixEntryPID(name, token); ok {
			if dead(pid) {
				return removeUnlockedFile(path)
			}
			return nil
		}
	}
	for _, token := range []string{unixRefusedToken, unixTurnRecordSuffix + ".tmp."} {
		if pid, ok := parseUnixEntryPID(name, token); ok {
			if dead(pid) {
				return removeGone(path)
			}
			return nil
		}
	}
	return nil
}

// pruneDeadUnixTurnRecord removes a dead holder's turn record, and its turn lock, when no live process holds that lock.
func pruneDeadUnixTurnRecord(name, recordPath string) error {
	lockPath, err := unixLockPath(name, unixTurnLockSuffix)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(lockPath, os.O_RDWR, 0)
	if errors.Is(err, os.ErrNotExist) {
		return removeGone(recordPath)
	}
	if err != nil {
		return fmt.Errorf("processcontrol: the lock of turn %q: %w", name, err)
	}
	alone, removed := tryLock(f)
	if alone {
		removed = removeGone(recordPath)
	}
	return errors.Join(removed, unlock(lockPath, f))
}

// isUnixTurnLive says whether the process that recorded the turn named holds it still: it runs, and holds the turn's
// lock, which one gone holds no more.
func isUnixTurnLive(name string, pid uint32) (bool, error) {
	if pid == 0 || !ProcessAlive(int(pid)) {
		return false, nil
	}
	lockPath, err := unixLockPath(name, unixTurnLockSuffix)
	if err != nil {
		return false, err
	}
	f, err := os.Open(lockPath)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("processcontrol: the lock of turn %q: %w", name, err)
	}
	defer f.Close()
	alone, err := tryLock(f)
	if err != nil {
		return false, fmt.Errorf("processcontrol: the lock of turn %q: %w", name, err)
	}
	if alone {
		// Closing the file lets the lock go as well.
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		return false, nil
	}
	return true, nil
}

func recordTurn(name string, record turnRecord) (func(turnRecord) error, func() error, error) {
	recordPath, err := unixLockPath(name, unixTurnRecordSuffix)
	if err != nil {
		return nil, nil, err
	}
	lockPath, err := unixLockPath(name, unixTurnLockSuffix)
	if err != nil {
		return nil, nil, err
	}
	turnLock, err := lockFile(lockPath, syscall.LOCK_SH)
	if err != nil {
		return nil, nil, fmt.Errorf("processcontrol: lock turn %q: %w", name, err)
	}
	writeRecord := func(rec turnRecord) error {
		data, err := json.Marshal(rec)
		if err != nil {
			return err
		}
		tmp := fmt.Sprintf("%s.tmp.%d.%d", recordPath, os.Getpid(), unixWaiterSeq.Add(1))
		if err := os.WriteFile(tmp, data, 0o666); err != nil {
			return fmt.Errorf("processcontrol: write turn %q: %w", name, err)
		}
		if err := fsatomic.Replace(tmp, recordPath); err != nil {
			return errors.Join(fmt.Errorf("processcontrol: commit turn %q: %w", name, err), fsatomic.Remove(tmp))
		}
		return nil
	}
	if err := writeRecord(record); err != nil {
		return nil, nil, errors.Join(err, unlock(lockPath, turnLock))
	}
	unmarkHolder, err := markTurnMember(name, unixHolderToken)
	if err != nil {
		return nil, nil, errors.Join(err, unlock(lockPath, turnLock))
	}
	unrecord := sync.OnceValue(func() error {
		holderErr := unmarkHolder()
		// The last sharer of the turn removes its record, and its lock as it lets it go (unlock).
		last, lockErr := tryLock(turnLock)
		if last {
			// A record left behind names a turn whose lock no one holds, which is no turn (isUnixTurnLive).
			_ = os.Remove(recordPath)
		}
		return errors.Join(holderErr, lockErr, unlock(lockPath, turnLock))
	})
	return writeRecord, unrecord, nil
}

func turnHolder(name string) (turnRecord, bool, error) {
	recordPath, err := unixLockPath(name, unixTurnRecordSuffix)
	if err != nil {
		return turnRecord{}, false, err
	}
	data, err := os.ReadFile(recordPath)
	if errors.Is(err, os.ErrNotExist) {
		return turnRecord{}, false, nil
	}
	if err != nil {
		return turnRecord{}, false, fmt.Errorf("processcontrol: read turn %q: %w", name, err)
	}
	// A turn record is written whole and moved into place (recordTurn), so one that does not decode is corrupt.
	var record turnRecord
	if err := json.Unmarshal(data, &record); err != nil {
		return turnRecord{}, false, fmt.Errorf("processcontrol: turn %q's record: %w", name, err)
	}
	live, err := isUnixTurnLive(name, record.Process)
	return record, live, err
}

func turnUsers(name string) ([]uint32, error) {
	users, err := turnMembers(name, unixHolderToken, false)
	if err != nil {
		return nil, err
	}
	rec, held, err := turnHolder(name)
	if err != nil {
		return nil, err
	}
	if held && !slices.Contains(users, rec.Process) {
		users = append(users, rec.Process)
	}
	return users, nil
}

func markTurnWaiter(name string) (func() error, error) {
	return markTurnMember(name, unixWaiterToken)
}

func turnWaiters(name string, foregroundOnly bool) ([]uint32, error) {
	return turnMembers(name, unixWaiterToken, foregroundOnly)
}

func markTurnMember(name, token string) (func() error, error) {
	dir, err := unixResourceDir()
	if err != nil {
		return nil, err
	}
	seq := unixWaiterSeq.Add(1)
	path := filepath.Join(dir, fmt.Sprintf("%s%s%d.%d", unixResourceHash(name), token, os.Getpid(), seq))
	// Keep the waiter token and PID in place for pruning and for idle
	// holders running older builds. Both turn and part waiters publish here.
	if token == unixWaiterToken && backgroundAttempts() != "" {
		path += unixBackgroundSuffix
	}
	// Stage under a prefix that neither turnMembers nor heldTurnRecords scans,
	// lock before publishing via rename so no scanner can unlink an unlocked
	// staging file or observe an unlocked published member (SQA-641).
	tmp := filepath.Join(dir, fmt.Sprintf("%s%s%s%d.%d", unixMemberStagePrefix, unixResourceHash(name), token, os.Getpid(), seq))
	f, err := openFlockFile(tmp)
	if err != nil {
		return nil, fmt.Errorf("processcontrol: open turn member %q: %w", name, err)
	}
	if err := flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return nil, errors.Join(fmt.Errorf("processcontrol: lock turn member %q: %w", name, err), f.Close(), fsatomic.Remove(tmp))
	}
	if err := fsatomic.Replace(tmp, path); err != nil {
		// Closing the file lets the lock go as well.
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		return nil, errors.Join(fmt.Errorf("processcontrol: publish turn member %q: %w", name, err), f.Close(), fsatomic.Remove(tmp))
	}
	return sync.OnceValue(func() error {
		err := errors.Join(syscall.Flock(int(f.Fd()), syscall.LOCK_UN), f.Close())
		// Unlocked, it is a stale member, which the next reader removes (turnMembers).
		_ = os.Remove(path)
		return err
	}), nil
}

// turnMembers includes our own holdings but never reports us as a waiter
// for a turn we hold.
func turnMembers(name, token string, foregroundOnly bool) ([]uint32, error) {
	dir, err := unixResourceDir()
	if err != nil {
		return nil, err
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	prefix := unixResourceHash(name) + token
	self := uint32(os.Getpid())
	seen := map[uint32]bool{}
	var members []uint32
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		entryName := entry.Name()
		if !strings.HasPrefix(entryName, prefix) || foregroundOnly && strings.HasSuffix(entryName, unixBackgroundSuffix) {
			continue
		}
		path := filepath.Join(dir, entryName)
		rest := strings.TrimPrefix(entryName, prefix)
		pidStr, _, _ := strings.Cut(rest, ".")
		pid, isEntry := entryPID(pidStr)
		if !isEntry {
			continue
		}
		if (token == unixWaiterToken && pid == self) || seen[pid] {
			continue
		}
		if pid == self {
			seen[pid] = true
			members = append(members, pid)
			continue
		}
		// A member file gone since the directory was read is no member; one that cannot be opened otherwise is not
		// read as none, which would let a turn its member holds be taken.
		f, openErr := os.OpenFile(path, os.O_RDWR, 0)
		if errors.Is(openErr, fs.ErrNotExist) {
			continue
		}
		if openErr != nil {
			return nil, openErr
		}
		stale, lockErr := tryLock(f)
		if lockErr != nil {
			return nil, errors.Join(lockErr, f.Close())
		}
		if stale {
			// Stale member file from a dead process; clean up.
			_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
			_ = f.Close()
			_ = os.Remove(path)
			continue
		}
		// It was opened only to ask after its lock.
		_ = f.Close()
		// A lock another process holds guarantees a live process holds an exclusive lock
		// on path; trust the kernel lock rather than guessing via ProcessAlive (SQA-641).
		seen[pid] = true
		members = append(members, pid)
	}
	return members, nil
}

func processLabel(pid uint32) string {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid))
	switch {
	case errors.Is(err, fs.ErrNotExist):
	case err != nil:
		return fmt.Sprintf("pid %d (its name cannot be read: %v)", pid, err)
	default:
		if name := strings.TrimSpace(string(data)); name != "" {
			return fmt.Sprintf("%s (pid %d)", name, pid)
		}
	}
	return fmt.Sprintf("pid %d", pid)
}
