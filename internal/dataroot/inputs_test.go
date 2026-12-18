package dataroot

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestADataFileReadIsNoted holds the data root's files to their readers' notes (ReadsEnvironment, SQA-757): each file a
// process reads is noted once, by its name, in the notes the environment names; a writer's path is no read of it; and
// notes that cannot be added to are removed, so their reader holds nothing by them.
func TestADataFileReadIsNoted(t *testing.T) {
	// Serial: it names the notes in the process environment.
	notes := filepath.Join(t.TempDir(), "reads")
	testcheck.NoError(t, os.WriteFile(notes, nil, 0o600))
	t.Setenv(ReadsEnvironment, notes)
	roots := ForBase(t.TempDir())
	if written, read := roots.Destination(UpscaleReading), roots.File(UpscaleReading); written != read {
		t.Fatalf("the upscale reading is written at %s and read at %s", written, read)
	}
	roots.File(ClipRuntimes)
	roots.File(UpscaleReading)
	roots.RoleRoot(RoleReferences)
	roots.References()
	roots.References()
	if noted := string(testcheck.Must(os.ReadFile(notes))(t)); noted != "upscale-reading.json\nclip-runtimes.json\nreferences\n" {
		t.Fatalf("the reads noted %q; want each file read, once, and no write", noted)
	}
	unwritable := filepath.Join(t.TempDir(), "unwritable")
	testcheck.NoError(t, os.Mkdir(unwritable, 0o700))
	t.Setenv(ReadsEnvironment, unwritable)
	roots.File(TranscriptionPolicy)
	if _, err := os.Stat(unwritable); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("notes that could not be added to remain: %v", err)
	}
}
