package server

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
)

// TestMain runs the page's untagged tests on a data root of the package's own (overgodbtest.MainDataRoot): the video
// page's tests find FFmpeg through the data root's record of its runtimes, which the live root holds.
func TestMain(m *testing.M) {
	folder := processcontrol.CoverFolder()
	if folder == "" {
		os.Exit(overgodbtest.MainDataRoot(m))
	}
	// A covered lane test runs alone. Observe the embedded FS itself so
	// HEAD, revalidation, computed imports and direct opens all count.
	// Leave the embed unopened for covered tests that never serve a page.
	original := webuiFS
	var opened sync.Map
	webuiFS = sync.OnceValue(func() fs.FS {
		return &measuredWebUI{FS: original(), opened: &opened}
	})
	code := overgodbtest.MainDataRoot(m)
	// The cache inventories the root before serving its first asset.
	if _, indexed := opened.Load("."); code == 0 && indexed {
		var unopened []string
		err := fs.WalkDir(original(), ".", func(name string, entry fs.DirEntry, err error) error {
			if _, read := opened.Load(name); err == nil && !entry.IsDir() && !read {
				unopened = append(unopened, name)
			}
			return err
		})
		if err == nil {
			err = jsonfile.WriteCompact(filepath.Join(folder, "webui-unopened.json"), unopened, 0o600)
		}
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	os.Exit(code)
}

type measuredWebUI struct {
	fs.FS
	opened *sync.Map
}

func (files *measuredWebUI) Open(name string) (fs.File, error) {
	files.opened.Store(name, true)
	return files.FS.Open(name)
}
