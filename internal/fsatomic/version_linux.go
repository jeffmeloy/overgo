package fsatomic

import (
	"fmt"
	"os"
	"sync"
	"syscall"
	"time"
	"unsafe"
)

// FileVersion binds a stat snapshot to its file and last metadata change.
// A same-size rewrite can restore mtime but also advances ctime. Empty
// means the snapshot cannot support an identity cache.
//
// The device number is left out: btrfs hands a subvolume a new one at every mount, so a version that held it missed
// after each restart, and every recorded read and discovery claim with it (SQA-1015: 12,427 of 12,496 reads, and
// about 4.3 card hours of model tests run again on unchanged code, twice on 2026-12-24).
func FileVersion(info os.FileInfo) string {
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return ""
	}
	return fmt.Sprintf("%d:%d:%x:%d", info.Size(), info.ModTime().UnixNano(), st.Ino, st.Ctim.Nano())
}

// SameFileVersion compares snapshots either side of reading or holding a file.
func SameFileVersion(a, b os.FileInfo) bool {
	v := FileVersion(a)
	return v != "" && v == FileVersion(b)
}

// ChangedAt dates the last inode change, including an overwrite followed by Chtimes.
func ChangedAt(info os.FileInfo) time.Time {
	if st, ok := info.Sys().(*syscall.Stat_t); ok {
		return time.Unix(0, st.Ctim.Nano())
	}
	return time.Time{}
}

// lagTicks is how many ticks of the kernel's coarse clock a change's date is taken to lag the clock a program reads.
// The kernel dates a change by its coarse realtime clock wherever that clock has moved since the file's last stamp. On
// the development machine, whose kernel states a 1 ms tick, that clock read 0.6 to 1.6 ms behind the fine one in 1.2
// million readings under a landing's test load, and 2.4 ms at most: its tick's phase, the part of a tick it has not
// yet counted, and now and then a tick taken late. Eight ticks is three times the most it was seen to lag.
const lagTicks = 8

// coarseRealtime is the kernel's coarse realtime clock, CLOCK_REALTIME_COARSE of linux/time.h.
const coarseRealtime = 5

// changeLag is how far before a clock reading a change made after it may be dated: lagTicks of the tick the kernel
// states for the clock it dates a change by, read once.
var changeLag = sync.OnceValue(func() time.Duration {
	var tick syscall.Timespec
	if _, _, errno := syscall.Syscall(syscall.SYS_CLOCK_GETRES, coarseRealtime, uintptr(unsafe.Pointer(&tick)), 0); errno != 0 {
		panic(fmt.Errorf("fsatomic: the kernel states no tick for the clock it dates a change by: %w", errno))
	}
	return lagTicks * time.Duration(tick.Nano())
})

// ChangedBefore says a change dated changed (ChangedAt) was made before the clock read observed: its date is known
// and more than the lag a change is dated with before it (changeLag), so no change made after the reading is taken for
// one made before it. Compared bare, a file rewritten after a test ended kept the test's pass (2026-12-22).
func ChangedBefore(changed, observed time.Time) bool {
	return !changed.IsZero() && changed.Add(changeLag()).Before(observed)
}
