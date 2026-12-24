package processmeasure

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"unsafe"

	"overgo/internal/testcheck"
)

// TestAFileSaysHowMuchOfItIsStoredCompressed holds StoredEncoded to a file's own extents (slow-model-load): the cold
// loads that fell from 2.7 GB/s to 0.3 read weights btrfs had stored compressed, and nothing a load recorded said so.
// On btrfs a file the filesystem is told to compress says all its bytes are stored encoded and one it is told to keep
// plain says none; a filesystem that compresses nothing says none of either. The files are kept in the user's cache
// folder, on a disk as the data root is, as a tmpfs maps no extents.
func TestAFileSaysHowMuchOfItIsStoredCompressed(t *testing.T) {
	const (
		// FS_IOC_SETFLAGS, FS_COMPR_FL and FS_NOCOMP_FL, linux/fs.h; BTRFS_SUPER_MAGIC, linux/magic.h.
		setFlags   = 0x40086602
		compressed = 0x4
		plain      = 0x400
		btrfs      = 0x9123683E
	)
	cache := testcheck.Must(os.UserCacheDir())(t)
	testcheck.NoError(t, os.MkdirAll(cache, 0o700))
	kept := testcheck.Must(os.MkdirTemp(cache, ".stored-encoded-"))(t)
	t.Cleanup(func() { testcheck.NoError(t, os.RemoveAll(kept)) })
	var filesystem syscall.Statfs_t
	testcheck.NoError(t, syscall.Statfs(kept, &filesystem))
	compresses := filesystem.Type == btrfs
	// Bytes that repeat, over several of the extents btrfs compresses and part of one more.
	content := bytes.Repeat([]byte("weights"), 1<<16)
	for _, stored := range []struct {
		name string
		flag uint64
		want uint64
	}{
		{name: "compressed", flag: compressed, want: uint64(len(content))},
		{name: "plain", flag: plain},
	} {
		path := filepath.Join(kept, stored.name)
		file := testcheck.Must(os.Create(path))(t)
		_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, file.Fd(), setFlags, uintptr(unsafe.Pointer(&stored.flag)))
		_, err := file.Write(content)
		testcheck.NoError(t, errors.Join(err, file.Close()))
		if !compresses {
			stored.want = 0
		} else if errno != 0 {
			t.Fatalf("btrfs refused to store %s as told: %v", path, errno)
		}
		if encoded, err := StoredEncoded(path); err != nil || encoded != stored.want {
			t.Errorf("a %s file of %d bytes says %d of them are stored encoded (%v); want %d", stored.name, len(content), encoded, err, stored.want)
		}
	}
}
