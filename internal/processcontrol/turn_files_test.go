//go:build linux

package processcontrol

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"

	"overgo/internal/testcheck"
)

// TestAReleasedTurnLeavesNoFile holds that what a process takes and lets go leaves no file in the resource directory:
// a turn of any name, a resource held or shared, a transaction, a transaction's probe and the card's parts. Each had left
// its lock file for good, 19,466 of them under the directory on 2026-12-09, which each waiter's and pruner's scan lists
// (turn-files).
func TestAReleasedTurnLeavesNoFile(t *testing.T) {
	t.Parallel()
	name := fmt.Sprintf("turn-files-%d-%s", os.Getpid(), t.Name())
	names := []string{name, name + "-held", name + "-shared", name + "-transaction", name + "-probed", CardTurnPrefix + name}
	testcheck.NoError(t, testcheck.Must(TakeTurn(names[0], "a released turn", io.Discard))(t)())
	testcheck.NoError(t, testcheck.Must(HoldResource(names[1]))(t)())
	testcheck.NoError(t, testcheck.Must(ShareResource(names[2]))(t)())
	testcheck.NoError(t, ResourceTransaction(names[3], func() error { return nil }))
	if held := testcheck.Must(ResourceTransactionHeld(names[4]))(t); held {
		t.Fatalf("a transaction no process began is held")
	}
	parts := testcheck.Must(holdCardParts(names[5], cardUnits, io.Discard))(t)
	testcheck.NoError(t, parts.release())
	dir := testcheck.Must(unixResourceDir())(t)
	entries := testcheck.Must(os.ReadDir(dir))(t)
	for _, released := range names {
		for _, entry := range entries {
			if strings.HasPrefix(entry.Name(), unixResourceHash(released)+".") {
				t.Errorf("%s, let go, left %s", released, entry.Name())
			}
		}
	}
}

// TestALockStaysExclusiveAsItsFileGoes holds that a lock its last holder removes the file of stays exclusive: a locker
// that had opened the file before it went locks a file no later locker finds, sees so, and opens the path again, so no
// two hold it at once, and none is left once all let it go.
func TestALockStaysExclusiveAsItsFileGoes(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "exclusive.lock")
	var holders atomic.Int32
	var lockers sync.WaitGroup
	for range 8 {
		lockers.Go(func() {
			for range 200 {
				f, err := lockFile(path, syscall.LOCK_EX)
				if err != nil {
					t.Error(err)
					return
				}
				if holding := holders.Add(1); holding != 1 {
					t.Errorf("%d lockers hold one exclusive lock", holding)
				}
				holders.Add(-1)
				if err := unlock(path, f); err != nil {
					t.Error(err)
					return
				}
			}
		})
	}
	lockers.Wait()
	if _, err := os.Stat(path); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("the lock's file outlived every lock: %v", err)
	}
}
