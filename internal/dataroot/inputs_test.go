package dataroot

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestADataFileReadIsNoted holds the data root's files to their readers' notes (ReadsEnvironment, SQA-757): each file a
// process reads is noted once, by its name, in the notes the environment names; a writer's path is no read of it; and
// notes that cannot be added to are removed, so their reader holds nothing by them.
func TestADataFileReadIsNoted(t *testing.T) {
	// Serial: it names the notes in the process environment.
	base := t.TempDir()
	notes := filepath.Join(t.TempDir(), "reads")
	testcheck.NoError(t, StartReadNotes(notes, base))
	t.Setenv(ReadsEnvironment, notes)
	roots := ForBase(base)
	if written, read := roots.Destination(UpscaleReading), roots.File(UpscaleReading); written != read {
		t.Fatalf("the upscale reading is written at %s and read at %s", written, read)
	}
	roots.File(ClipRuntimes)
	roots.File(UpscaleReading)
	roots.RoleRoot(RoleReferences)
	roots.References()
	roots.References()
	if noted := testcheck.Must(ReadNotes(notes, base))(t); !slices.Equal(noted, []string{"upscale-reading.json", "clip-runtimes.json", "references"}) {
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

// TestReadNotesFollowTheMonitoredRoot checks a child that takes its paths
// from both a scratch root and its live source under one notes file.
func TestReadNotesFollowTheMonitoredRoot(t *testing.T) {
	// Serial: change the data root independently of the inherited notes.
	base, private := t.TempDir(), t.TempDir()
	path := filepath.Join(t.TempDir(), "reads")
	testcheck.NoError(t, StartReadNotes(path, base))
	t.Setenv(ReadsEnvironment, path)
	t.Setenv(Env, private)
	scratch := ForBase(private)
	scratch.Dataset("wrong")
	scratch.References()
	scratch.File(UpscaleReading)
	ReadPath(filepath.Join(private, "references", "ignored"))
	ReadPath(filepath.Join(base, "datasets", "source"))
	ReadPath(filepath.Join(base, "references", "missing"))
	ReadPath(filepath.Join(base, "clip-runtimes.json"))
	ForBase(base).Dataset("source")
	ForBase(base).File(TranscriptionPolicy)
	for _, name := range []string{"models", "checkpoints", "models/sibling/encoder", "checkpoints/initial.pt", "models/sibling/encoder"} {
		ReadPath(filepath.Join(base, name))
	}
	if got := testcheck.Must(ReadNotes(path, base))(t); !slices.Equal(got, []string{"datasets/source", "references/missing", "clip-runtimes.json", "transcription_policy.json", "models/sibling/encoder", "checkpoints/initial.pt"}) {
		t.Errorf("private root changed the live read set: %q", got)
	}
	if _, err := ReadNotes(path, private); err == nil {
		t.Fatal("kept a log for a different root")
	}
}
