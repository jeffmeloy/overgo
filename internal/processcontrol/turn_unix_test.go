//go:build !windows

package processcontrol

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"syscall"
	"testing"

	"overgo/internal/testcheck"
)

// TestTurnMemberStagingPrefixAndLockedMembership holds markTurnMember and
// turnMembers to SQA-641: staging files use a non-matching prefix so scanners
// cannot unlink an unlocked staging file, and turnMembers trusts the OS flock
// on published member files without a ProcessAlive guess.
func TestTurnMemberStagingPrefixAndLockedMembership(t *testing.T) {
	t.Parallel()
	dir := testcheck.Must(unixResourceDir())(t)
	turnName := fmt.Sprintf("overgo-test-staging-race-%d", os.Getpid())

	// 1. An unlocked staging file with unixMemberStagePrefix survives turnMembers.
	staging := filepath.Join(dir, fmt.Sprintf("%s%s%s99999991.1", unixMemberStagePrefix, unixResourceHash(turnName), unixWaiterToken))
	testcheck.NoError(t, os.WriteFile(staging, nil, 0o666))
	t.Cleanup(func() { _ = os.Remove(staging) })

	// 2. A published member file held by an open flock is reported live even
	// when its encoded PID does not match a local process (trusting flock, not ProcessAlive).
	const syntheticPID = 99999992
	lockedPath := filepath.Join(dir, fmt.Sprintf("%s%s%d.1", unixResourceHash(turnName), unixWaiterToken, syntheticPID))
	lockedFile := testcheck.Must(openFlockFile(lockedPath))(t)
	testcheck.NoError(t, flockRetry(int(lockedFile.Fd()), syscall.LOCK_EX|syscall.LOCK_NB))
	t.Cleanup(func() {
		_ = syscall.Flock(int(lockedFile.Fd()), syscall.LOCK_UN)
		_ = lockedFile.Close()
		_ = os.Remove(lockedPath)
	})

	// 3. An unlocked published stale member file is pruned by turnMembers.
	stalePath := filepath.Join(dir, fmt.Sprintf("%s%s99999993.1", unixResourceHash(turnName), unixWaiterToken))
	testcheck.NoError(t, os.WriteFile(stalePath, nil, 0o666))
	t.Cleanup(func() { _ = os.Remove(stalePath) })

	members := testcheck.Must(turnMembers(turnName, unixWaiterToken, false))(t)
	if !slices.Equal(members, []uint32{syntheticPID}) {
		t.Fatalf("turnMembers = %v, want [%d]", members, syntheticPID)
	}
	if _, err := os.Stat(staging); err != nil {
		t.Fatalf("unlocked staging file was removed by turnMembers: %v", err)
	}
	if _, err := os.Stat(lockedPath); err != nil {
		t.Fatalf("locked member file was removed by turnMembers: %v", err)
	}
	if _, err := os.Stat(stalePath); !os.IsNotExist(err) {
		t.Fatalf("unlocked stale member file survived turnMembers: err=%v", err)
	}
}
