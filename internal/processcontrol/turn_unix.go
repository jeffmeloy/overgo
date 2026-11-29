//go:build !windows

package processcontrol

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	unixTurnRecordSuffix = ".turn.json"
	unixTurnLockSuffix   = ".turn.lock"
	unixWaiterToken      = ".waiter."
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
		}
	}
	return held, nil
}

func isUnixTurnLive(name string, pid uint32) bool {
	if pid == 0 || !ProcessAlive(int(pid)) {
		return false
	}
	lockPath, err := unixLockPath(name, unixTurnLockSuffix)
	if err != nil {
		return false
	}
	f, err := openFlockFile(lockPath)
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
	if err := flockRetry(int(lockFile.Fd()), syscall.LOCK_EX); err != nil {
		_ = lockFile.Close()
		return nil, nil, fmt.Errorf("processcontrol: lock turn %q: %w", name, err)
	}
	writeRecord := func(rec turnRecord) error {
		data, err := json.Marshal(rec)
		if err != nil {
			return err
		}
		tmp := fmt.Sprintf("%s.tmp.%d", recordPath, os.Getpid())
		if err := os.WriteFile(tmp, data, 0o666); err != nil {
			return fmt.Errorf("processcontrol: write turn %q: %w", name, err)
		}
		if err := os.Rename(tmp, recordPath); err != nil {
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
	unrecord := sync.OnceValue(func() error {
		_ = os.Remove(recordPath)
		return errors.Join(syscall.Flock(int(lockFile.Fd()), syscall.LOCK_UN), lockFile.Close())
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

func watchTurn(name string, onChange func(turnRecord)) (func(), error) {
	done := make(chan struct{})
	var last turnRecord
	if rec, held, err := turnHolder(name); err == nil && held {
		last = rec
	}
	go func() {
		ticker := time.NewTicker(50 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-done:
				return
			case <-ticker.C:
				rec, held, err := turnHolder(name)
				if err == nil && held && rec != last {
					last = rec
					onChange(rec)
				}
			}
		}
	}()
	return sync.OnceFunc(func() { close(done) }), nil
}

func turnUsers(name string) ([]uint32, error) {
	rec, held, err := turnHolder(name)
	if err != nil || !held {
		return nil, err
	}
	return []uint32{rec.Process}, nil
}

func markTurnWaiter(name string) (func() error, error) {
	dir, err := unixResourceDir()
	if err != nil {
		return nil, err
	}
	seq := unixWaiterSeq.Add(1)
	path := filepath.Join(dir, fmt.Sprintf("%s%s%d.%d", unixResourceHash(name), unixWaiterToken, os.Getpid(), seq))
	f, err := openFlockFile(path)
	if err != nil {
		return nil, fmt.Errorf("processcontrol: open turn waiter %q: %w", name, err)
	}
	if err := flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		_ = os.Remove(path)
		return nil, fmt.Errorf("processcontrol: lock turn waiter %q: %w", name, err)
	}
	return sync.OnceValue(func() error {
		err := errors.Join(syscall.Flock(int(f.Fd()), syscall.LOCK_UN), f.Close())
		_ = os.Remove(path)
		return err
	}), nil
}

func turnWaiters(name string) ([]uint32, error) {
	dir, err := unixResourceDir()
	if err != nil {
		return nil, err
	}
	prefix := unixResourceHash(name) + unixWaiterToken
	matches, err := filepath.Glob(filepath.Join(dir, prefix+"*"))
	if err != nil {
		return nil, err
	}
	self := uint32(os.Getpid())
	seen := map[uint32]bool{}
	var waiters []uint32
	for _, path := range matches {
		rest := strings.TrimPrefix(filepath.Base(path), prefix)
		pidStr, _, _ := strings.Cut(rest, ".")
		pid64, parseErr := strconv.ParseUint(pidStr, 10, 32)
		if parseErr != nil {
			continue
		}
		pid := uint32(pid64)
		if pid == self || seen[pid] {
			continue
		}
		f, openErr := openFlockFile(path)
		if openErr != nil {
			continue
		}
		lockErr := flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if lockErr == nil {
			// Stale waiter file from a dead process; clean up.
			_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
			_ = f.Close()
			_ = os.Remove(path)
			continue
		}
		_ = f.Close()
		if ProcessAlive(int(pid)) {
			seen[pid] = true
			waiters = append(waiters, pid)
		}
	}
	return waiters, nil
}

func processLabel(pid uint32) string {
	if data, err := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid)); err == nil {
		if name := strings.TrimSpace(string(data)); name != "" {
			return fmt.Sprintf("%s (pid %d)", name, pid)
		}
	}
	return fmt.Sprintf("pid %d", pid)
}
