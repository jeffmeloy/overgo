package pathidentity

import (
	"os"
	"path/filepath"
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
