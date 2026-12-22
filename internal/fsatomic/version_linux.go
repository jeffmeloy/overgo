package fsatomic

import (
	"fmt"
	"os"
	"syscall"
)

// FileVersion binds a stat snapshot to its file and last metadata change.
// A same-size rewrite can restore mtime but also advances ctime. Empty
// means the snapshot cannot support an identity cache.
func FileVersion(info os.FileInfo) string {
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return ""
	}
	return fmt.Sprintf("%d:%d:%x:%x:%d", info.Size(), info.ModTime().UnixNano(), st.Dev, st.Ino, st.Ctim.Nano())
}

// SameFileVersion compares snapshots either side of reading or holding a file.
func SameFileVersion(a, b os.FileInfo) bool {
	v := FileVersion(a)
	return v != "" && v == FileVersion(b)
}
