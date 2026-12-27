package processcontrol

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestMemoryScratchNeedsBothMountAndGroupHeadroom checks that a mount's free blocks cannot
// overrule its quota or an enclosing cgroup's tighter limit, even when the leaf has no limit.
func TestMemoryScratchNeedsBothMountAndGroupHeadroom(t *testing.T) {
	t.Parallel()
	const options = "rw,nosuid,nodev,size=9639912k,nr_inodes=2409978,mode=700"
	if !usableMemoryMount(options) {
		t.Fatal("private bounded tmpfs refused")
	}
	for _, unusable := range []string{"rw", "ro,size=1024k", options + ",noexec", options + ",usrquota", options + ",grpquota", "rw,size=0"} {
		if usableMemoryMount(unusable) {
			t.Errorf("accepted %s", unusable)
		}
	}
	root := t.TempDir()
	for _, group := range []string{"user", "user/gate"} {
		for _, key := range []string{"high", "max"} {
			testcheck.WriteTextFile(t, root, group+"/memory."+key, "max\n")
		}
	}
	check := func(need uint64) error { return checkGroupMemory(root, "/user/gate", need) }
	testcheck.NoError(t, check(1))
	testcheck.WriteTextFile(t, root, "user/memory.current", "6\n")
	for _, key := range []string{"high", "max"} {
		file := filepath.Join(root, "user", "memory."+key)
		testcheck.NoError(t, os.WriteFile(file, []byte("10\n"), 0o600))
		testcheck.NoError(t, check(4))
		if check(5) == nil {
			t.Fatalf("exceeded parent's memory.%s", key)
		}
		testcheck.NoError(t, os.WriteFile(file, []byte("max\n"), 0o600))
	}
	testcheck.WriteTextFile(t, root, "user/memory.max", "unknown\n")
	if check(1) == nil {
		t.Fatal("unreadable memory limit admitted scratch")
	}
}
