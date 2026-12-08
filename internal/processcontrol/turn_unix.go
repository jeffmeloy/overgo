//go:build !windows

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
	unixTurnRecordSuffix  = ".turn.json"
	unixTurnLockSuffix    = ".turn.lock"
	unixWaiterToken       = ".waiter."
	unixHolderToken       = ".holder."
	unixRefusedToken      = ".refused."
	unixPartToken         = ".part."
	unixMemberStagePrefix = ".staging."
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
			pruneDeadUnixEntry(dir, name, self)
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
		var record turnRecord
		if json.Unmarshal(data, &record) != nil {
			continue
		}
		if record.Process == self {
			continue
		}
		if isUnixTurnLive(record.Name, record.Process) {
			if strings.HasPrefix(record.Name, prefix) {
				held = append(held, record)
			}
		} else if record.Process == 0 || !ProcessAlive(int(record.Process)) {
			pruneDeadUnixTurnRecord(record.Name, path)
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
	pid64, err := strconv.ParseUint(pidStr, 10, 32)
	if err != nil {
		return 0, false
	}
	return uint32(pid64), true
}

// removeUnlockedFile unlinks path only when it already exists and no process holds an flock on it.
func removeUnlockedFile(path string) {
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		return
	}
	if flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) == nil {
		_ = os.Remove(path)
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	}
	_ = f.Close()
}

// pruneDeadUnixEntry removes a dead process's member, refusal, or temp record file during a directory scan.
func pruneDeadUnixEntry(dir, name string, self uint32) {
	if pid, ok := parseUnixEntryPID(name, unixHolderToken); ok {
		if pid != self && (pid == 0 || !ProcessAlive(int(pid))) {
			removeUnlockedFile(filepath.Join(dir, name))
		}
		return
	}
	if pid, ok := parseUnixEntryPID(name, unixWaiterToken); ok {
		if pid != self && (pid == 0 || !ProcessAlive(int(pid))) {
			removeUnlockedFile(filepath.Join(dir, name))
		}
		return
	}
	if pid, ok := parseUnixEntryPID(name, unixRefusedToken); ok {
		if pid != self && (pid == 0 || !ProcessAlive(int(pid))) {
			_ = os.Remove(filepath.Join(dir, name))
		}
		return
	}
	if pid, ok := parseUnixEntryPID(name, unixTurnRecordSuffix+".tmp."); ok {
		if pid != self && (pid == 0 || !ProcessAlive(int(pid))) {
			_ = os.Remove(filepath.Join(dir, name))
		}
	}
}

// pruneDeadUnixTurnRecord removes a dead holder's turn record when no live process holds its turn lock.
// For one-shot per-PID attempt turns (AttemptTurnPrefix), it also removes all unused files of that turn.
func pruneDeadUnixTurnRecord(name, recordPath string) {
	lockPath, err := unixLockPath(name, unixTurnLockSuffix)
	if err != nil {
		return
	}
	f, err := os.OpenFile(lockPath, os.O_RDWR, 0)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			_ = os.Remove(recordPath)
			cleanupEndedTurn(name)
		}
		return
	}
	locked := flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) == nil
	if locked {
		_ = os.Remove(recordPath)
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	}
	_ = f.Close()
	if locked {
		cleanupEndedTurn(name)
	}
}

// cleanupEndedTurn removes the lock, part, member, and refusal files of a one-shot per-PID attempt turn once unused.
func cleanupEndedTurn(name string) {
	if !strings.HasPrefix(name, AttemptTurnPrefix) {
		return
	}
	for _, suffix := range []string{unixTurnLockSuffix, ".tx.lock", ".res.lock"} {
		if path, err := unixLockPath(name, suffix); err == nil {
			removeUnlockedFile(path)
		}
	}
	dir, err := unixResourceDir()
	if err != nil {
		return
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	hashPrefix := unixResourceHash(name) + "."
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		entryName := entry.Name()
		if !strings.HasPrefix(entryName, hashPrefix) {
			continue
		}
		path := filepath.Join(dir, entryName)
		switch {
		case strings.Contains(entryName, unixHolderToken),
			strings.Contains(entryName, unixWaiterToken),
			strings.Contains(entryName, unixPartToken):
			removeUnlockedFile(path)
		case strings.Contains(entryName, unixRefusedToken):
			_ = os.Remove(path)
		}
	}
}

func isUnixTurnLive(name string, pid uint32) bool {
	if pid == 0 || !ProcessAlive(int(pid)) {
		return false
	}
	lockPath, err := unixLockPath(name, unixTurnLockSuffix)
	if err != nil {
		return false
	}
	f, err := os.Open(lockPath)
	if err != nil {
		return false
	}
	defer f.Close()
	if err := flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err == nil {
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		return false
	}
	return true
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
	lockFile, err := openFlockFile(lockPath)
	if err != nil {
		return nil, nil, fmt.Errorf("processcontrol: open turn lock %q: %w", name, err)
	}
	if err := flockRetry(int(lockFile.Fd()), syscall.LOCK_SH); err != nil {
		_ = lockFile.Close()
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
			_ = os.Remove(tmp)
			return fmt.Errorf("processcontrol: commit turn %q: %w", name, err)
		}
		return nil
	}
	if err := writeRecord(record); err != nil {
		_ = syscall.Flock(int(lockFile.Fd()), syscall.LOCK_UN)
		_ = lockFile.Close()
		return nil, nil, err
	}
	unmarkHolder, err := markTurnMember(name, unixHolderToken)
	if err != nil {
		_ = syscall.Flock(int(lockFile.Fd()), syscall.LOCK_UN)
		_ = lockFile.Close()
		return nil, nil, err
	}
	unrecord := sync.OnceValue(func() error {
		holderErr := unmarkHolder()
		// Remove the record only if no other sharer still holds a shared lock on the turn.
		if flockRetry(int(lockFile.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) == nil {
			_ = os.Remove(recordPath)
		}
		return errors.Join(holderErr, syscall.Flock(int(lockFile.Fd()), syscall.LOCK_UN), lockFile.Close())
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
	var record turnRecord
	if json.Unmarshal(data, &record) != nil {
		return turnRecord{}, false, nil
	}
	return record, isUnixTurnLive(name, record.Process), nil
}

func turnUsers(name string) ([]uint32, error) {
	users, err := turnMembers(name, unixHolderToken, true)
	if err != nil {
		return nil, err
	}
	if rec, held, err := turnHolder(name); err == nil && held && !slices.Contains(users, rec.Process) {
		users = append(users, rec.Process)
	}
	return users, nil
}

func markTurnWaiter(name string) (func() error, error) {
	return markTurnMember(name, unixWaiterToken)
}

func turnWaiters(name string) ([]uint32, error) {
	return turnMembers(name, unixWaiterToken, false)
}

func markTurnMember(name, token string) (func() error, error) {
	dir, err := unixResourceDir()
	if err != nil {
		return nil, err
	}
	seq := unixWaiterSeq.Add(1)
	path := filepath.Join(dir, fmt.Sprintf("%s%s%d.%d", unixResourceHash(name), token, os.Getpid(), seq))
	// Stage under a prefix that neither turnMembers nor heldTurnRecords scans,
	// lock before publishing via rename so no scanner can unlink an unlocked
	// staging file or observe an unlocked published member (SQA-641).
	tmp := filepath.Join(dir, fmt.Sprintf("%s%s%s%d.%d", unixMemberStagePrefix, unixResourceHash(name), token, os.Getpid(), seq))
	f, err := openFlockFile(tmp)
	if err != nil {
		return nil, fmt.Errorf("processcontrol: open turn member %q: %w", name, err)
	}
	if err := flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return nil, fmt.Errorf("processcontrol: lock turn member %q: %w", name, err)
	}
	if err := fsatomic.Replace(tmp, path); err != nil {
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		_ = f.Close()
		_ = os.Remove(tmp)
		return nil, fmt.Errorf("processcontrol: publish turn member %q: %w", name, err)
	}
	return sync.OnceValue(func() error {
		err := errors.Join(syscall.Flock(int(f.Fd()), syscall.LOCK_UN), f.Close())
		_ = os.Remove(path)
		return err
	}), nil
}

func turnMembers(name, token string, includeSelf bool) ([]uint32, error) {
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
		if !strings.HasPrefix(entryName, prefix) {
			continue
		}
		path := filepath.Join(dir, entryName)
		rest := strings.TrimPrefix(entryName, prefix)
		pidStr, _, _ := strings.Cut(rest, ".")
		pid64, parseErr := strconv.ParseUint(pidStr, 10, 32)
		if parseErr != nil {
			continue
		}
		pid := uint32(pid64)
		if (!includeSelf && pid == self) || seen[pid] {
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
		lockErr := flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if lockErr == nil {
			// Stale member file from a dead process; clean up.
			_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
			_ = f.Close()
			_ = os.Remove(path)
			continue
		}
		_ = f.Close()
		// A non-nil flock error guarantees a live process holds an exclusive lock
		// on path; trust the kernel lock rather than guessing via ProcessAlive (SQA-641).
		seen[pid] = true
		members = append(members, pid)
	}
	return members, nil
}

func processLabel(pid uint32) string {
	if data, err := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid)); err == nil {
		if name := strings.TrimSpace(string(data)); name != "" {
			return fmt.Sprintf("%s (pid %d)", name, pid)
		}
	}
	return fmt.Sprintf("pid %d", pid)
}
