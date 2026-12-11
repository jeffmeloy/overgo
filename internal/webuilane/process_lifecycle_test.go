package webuilane

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/webuilane/chromium"
)

func TestBrowserCloseReportsCleanupFailure(t *testing.T) {
	foreign := t.TempDir()
	marker := filepath.Join(foreign, "keep")
	testcheck.NoError(t, os.WriteFile(marker, []byte("unowned"), 0o600))
	if err := (&Browser{profile: foreign}).Close(); err == nil {
		t.Fatal("unowned cleanup reported success")
	}
	if data, err := os.ReadFile(marker); err != nil || string(data) != "unowned" {
		t.Fatalf("unowned profile changed: %q, %v", data, err)
	}
	// An owned profile is one the lane made in the temporary folder, here the test's own, which goes with the test.
	t.Setenv("TMPDIR", t.TempDir())
	owned := testcheck.Must(chromium.TemporaryFolder())(t)
	browser := &Browser{profile: owned}
	testcheck.NoError(t, browser.Close())
	if _, err := os.Stat(owned); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("owned profile remains: %v", err)
	}
	if err := browser.Close(); err != nil {
		t.Fatalf("repeated close: %v", err)
	}
}
