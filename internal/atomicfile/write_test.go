package atomicfile

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

func TestWriteReplacesExistingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "document")
	original := []byte("before")
	testcheck.NoError(t, os.WriteFile(path, original, 0o600))
	failed := errors.New("replace interrupted")
	err := write(path, []byte("after"), 0o600, func(string, string) error { return failed })
	if !errors.Is(err, failed) {
		t.Fatalf("write error = %v, want %v", err, failed)
	}
	got := testcheck.Must(os.ReadFile(path))(t)
	if string(got) != string(original) {
		t.Fatalf("failed replacement changed target: got %q want %q", got, original)
	}
	testcheck.NoError(t, Write(path, []byte("after"), 0o600))
	got = testcheck.Must(os.ReadFile(path))(t)
	if string(got) != "after" {
		t.Fatalf("replacement = %q, want after", got)
	}
}

func TestWriteRequiresExistingParent(t *testing.T) {
	directory := filepath.Join(t.TempDir(), "caller-owned")
	path := filepath.Join(directory, "document")
	if err := Write(path, []byte("after"), 0o600); err == nil {
		t.Fatal("write created a caller-owned parent directory")
	}
	if _, err := os.Stat(directory); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("parent directory state = %v, want absent", err)
	}
}

func TestWriteLeavesUnchangedFileUntouched(t *testing.T) {
	path := filepath.Join(t.TempDir(), "document")
	content := []byte("unchanged")
	testcheck.NoError(t, Write(path, content, 0o600))
	older := time.Now().Add(-2 * time.Hour).Truncate(time.Second)
	testcheck.NoError(t, os.Chtimes(path, older, older))
	before := testcheck.Must(os.Lstat(path))(t).ModTime()

	replaced := false
	err := write(path, content, 0o600, func(string, string) error {
		replaced = true
		return errors.New("unexpected replace")
	})
	if err != nil || replaced {
		t.Fatalf("unchanged write err=%v replaced=%v, want nil/false", err, replaced)
	}
	after := testcheck.Must(os.Lstat(path))(t).ModTime()
	if !after.Equal(before) {
		t.Fatalf("unchanged write changed mtime from %v to %v", before, after)
	}

	modeChanged := errors.New("replace called for mode change")
	if err := write(path, content, 0o644, func(string, string) error { return modeChanged }); !errors.Is(err, modeChanged) {
		t.Fatalf("mode-changing write err = %v, want %v", err, modeChanged)
	}
	contentChanged := errors.New("replace called for content change")
	if err := write(path, []byte("modified!"), 0o600, func(string, string) error { return contentChanged }); !errors.Is(err, contentChanged) {
		t.Fatalf("content-changing write err = %v, want %v", err, contentChanged)
	}
}
