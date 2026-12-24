package fsatomic

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"

	"overgo/internal/testcheck"
)

// remounted is a file's stat as another mount of its filesystem gives it: everything its own, under the device number
// the mount was handed.
type remounted struct {
	os.FileInfo
	stat syscall.Stat_t
}

func (r remounted) Sys() any { return &r.stat }

// TestAFileVersionOutlivesARemount holds FileVersion to the file and not to the mount it is read through (SQA-1015):
// btrfs gives a subvolume a new device number at every mount, and a version that folded it in dropped every recorded
// read at each restart. The same file under another device number keeps its version; another inode, or the same one
// changed later, does not.
func TestAFileVersionOutlivesARemount(t *testing.T) {
	path := filepath.Join(t.TempDir(), "weights")
	testcheck.NoError(t, os.WriteFile(path, []byte("weights"), 0o600))
	info := testcheck.Must(os.Stat(path))(t)
	version := FileVersion(info)
	again := remounted{FileInfo: info, stat: *info.Sys().(*syscall.Stat_t)}
	again.stat.Dev++
	if FileVersion(again) != version || version == "" {
		t.Errorf("the file reads %q, and %q under another device number; want one version", version, FileVersion(again))
	}
	other, later := again, again
	other.stat.Ino++
	later.stat.Ctim.Nsec++
	if FileVersion(other) == version || FileVersion(later) == version {
		t.Errorf("another inode reads %q and a later change %q, as the file's own %q", FileVersion(other), FileVersion(later), version)
	}
}
