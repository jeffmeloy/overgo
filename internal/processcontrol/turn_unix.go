//go:build !windows

package processcontrol

import (
	"encoding/json"
	"errors"
	"fmt"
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
	unixTurnRecordSuffix = ".turn.json"
	unixTurnLockSuffix   = ".turn.lock"
	unixWaiterToken      = ".waiter."
	unixHolderToken      = ".holder."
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
	matches, err := filepath.Glob(filepath.Join(dir, unixResourcePrefix+"*"+unixTurnRecordSuffix))
	if err != nil {
		return nil, err
	}
	self := uint32(os.Getpid())
	var held []turnRecord
	for _, path := range matches {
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
		if !strings.HasPrefix(record.Name, prefix) || record.Process == self {
			continue
		}
		if isUnixTurnLive(record.Name, record.Process) {
			held = append(held, record)
		} else if record.Process == 0 || !ProcessAlive(int(record.Process)) {
			pruneDeadUnixTurnRecord(record.Name, path)
		}
	}
	return held, nil
}

// pruneDeadUnixTurnRecord removes a dead holder's turn record when no live process holds its turn lock.
// For one-shot per-PID attempt turns (AttemptTurnPrefix), it also removes the lock files once unused.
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

// cleanupEndedTurn removes the lock files of a one-shot per-PID attempt turn once no process holds them.
func cleanupEndedTurn(name string) {
	if !strings.HasPrefix(name, AttemptTurnPrefix) {
		return
	}
	for _, suffix := range []string{unixTurnLockSuffix, ".tx.lock"} {
		path, err := unixLockPath(name, suffix)
		if err != nil {
			continue
		}
		f, err := os.OpenFile(path, os.O_RDWR, 0)
		if err != nil {
			continue
		}
		if flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) == nil {
			_ = os.Remove(path)
			_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		}
		_ = f.Close()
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
	// Lock the member file before publishing its final name via rename so a
	// directory watcher waking on IN_MOVED_TO never observes an unlocked file.
	tmp := path + ".tmp"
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
	prefix := unixResourceHash(name) + token
	matches, err := filepath.Glob(filepath.Join(dir, prefix+"*"))
	if err != nil {
		return nil, err
	}
	self := uint32(os.Getpid())
	seen := map[uint32]bool{}
	var members []uint32
	for _, path := range matches {
		rest := strings.TrimPrefix(filepath.Base(path), prefix)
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
		f, openErr := os.OpenFile(path, os.O_RDWR, 0)
		if openErr != nil {
			continue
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
		if ProcessAlive(int(pid)) {
			seen[pid] = true
			members = append(members, pid)
		} else {
			_ = os.Remove(path)
		}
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
