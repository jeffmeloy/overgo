package pathidentity

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/testcheck"
)

// TestPresentTellsAbsenceFromAnUnreadablePath holds Present to its three answers: a file is there, nothing is (no such
// file, or a file where the path needs a directory), and a path whose stat fails otherwise is an error, never absent.
func TestPresentTellsAbsenceFromAnUnreadablePath(t *testing.T) {
	t.Parallel()
	directory := t.TempDir()
	file := filepath.Join(directory, "file")
	testcheck.NoError(t, os.WriteFile(file, nil, 0o600))
	if info, present, err := Present(file); err != nil || !present || info.IsDir() {
		t.Fatalf("a file reads as present %t (%v)", present, err)
	}
	for _, absent := range []string{filepath.Join(directory, "none"), filepath.Join(file, "below")} {
		if _, present, err := Present(absent); err != nil || present {
			t.Errorf("%s reads as present %t (%v); want absent", absent, present, err)
		}
	}
	if _, present, err := Present("bad\x00path"); err == nil || present {
		t.Errorf("a path the system cannot stat reads as present %t with no error; want an error", present)
	}
	link := filepath.Join(directory, "link")
	testcheck.NoError(t, os.Symlink(filepath.Join(directory, "none"), link))
	if _, present, err := PresentLink(link); err != nil || !present {
		t.Errorf("a dangling link reads as present %t (%v) to PresentLink; want present", present, err)
	}
}

// TestWalkFilesFollowsEachLinkOnce holds WalkFiles to what it gives (SQA-924): every file under the root, a linked file
// as the file it names, a linked directory's files under the link's name, a link that names nothing as the link with
// the error of asking, and nothing an entry it is told to skip holds, under a link too. Each directory a link leads to
// is walked once, and the root never through a link, so links to one another's target, to the root and to the folder
// above it end the walk.
func TestWalkFilesFollowsEachLinkOnce(t *testing.T) {
	t.Parallel()
	above, elsewhere := t.TempDir(), t.TempDir()
	root, there := filepath.Join(above, "root"), filepath.Join(above, "there")
	for _, name := range []string{"root/own.json", "root/sub/deep.json", "root/.git/config", "there/weights.bin", "there/more/config.json", "there/.git/HEAD"} {
		testcheck.WriteTextFile(t, above, name, name)
	}
	testcheck.WriteTextFile(t, elsewhere, "file.bin", "a file of five and more bytes")
	for link, target := range map[string]string{
		"a_linked_dir": there, "b_same_dir": there, "linked_file.bin": filepath.Join(elsewhere, "file.bin"),
		"names_nothing": filepath.Join(elsewhere, "absent"), "sub/to_root": root, "sub/to_above": above,
	} {
		testcheck.NoError(t, os.Symlink(target, filepath.Join(root, filepath.FromSlash(link))))
	}
	walked := func(from string) (given []string) {
		t.Helper()
		testcheck.NoError(t, WalkFiles(from, func(name string) bool { return name == ".git" }, func(path string, entry fs.DirEntry, err error) error {
			relative := filepath.ToSlash(testcheck.Must(filepath.Rel(from, path))(t))
			switch {
			case err != nil && entry != nil && entry.Type()&fs.ModeSymlink != 0 && errors.Is(err, fs.ErrNotExist):
				relative += " names nothing"
			case err != nil:
				return err
			case !entry.Type().IsRegular():
				relative += " is no file"
			default:
				relative += " " + strconv.FormatInt(testcheck.Must(entry.Info())(t).Size(), 10)
			}
			given = append(given, relative)
			return nil
		}))
		return given
	}
	// sub/to_above leads to the folder above, where the root and the linked folder stand as folders, not links: they
	// are walked there under its name, and their links, each led through already, give nothing more.
	want := []string{
		"a_linked_dir/more/config.json 22", "a_linked_dir/weights.bin 17", "linked_file.bin 29", "names_nothing names nothing", "own.json 13",
		"sub/deep.json 18", "sub/to_above/root/linked_file.bin 29", "sub/to_above/root/names_nothing names nothing", "sub/to_above/root/own.json 13",
		"sub/to_above/root/sub/deep.json 18", "sub/to_above/there/more/config.json 22", "sub/to_above/there/weights.bin 17",
	}
	if got := walked(root); !slices.Equal(got, want) {
		t.Errorf("a walk gave %q, want %q", got, want)
	}
	// A root that is a link is followed, and its own name skips nothing.
	testcheck.NoError(t, os.Symlink(filepath.Join(there, ".git"), filepath.Join(elsewhere, ".git")))
	if got, want := walked(filepath.Join(elsewhere, ".git")), []string{"HEAD 15"}; !slices.Equal(got, want) {
		t.Errorf("a walk from a link gave %q, want %q", got, want)
	}
}
