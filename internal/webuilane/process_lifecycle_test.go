package webuilane

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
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
	owned := testcheck.Must(os.MkdirTemp("", "overgo-webui-lane-"))(t)
	browser := &Browser{profile: owned}
	testcheck.NoError(t, browser.Close())
	if _, err := os.Stat(owned); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("owned profile remains: %v", err)
	}
	if err := browser.Close(); err != nil {
		t.Fatalf("repeated close: %v", err)
	}
}

// TestExternalProcessLifecycle proves the lane detects a supervised
// browser that exits before publishing its DevTools port: the exit is
// observed through the supervisor, not a poll of a raw process.
func TestExternalProcessLifecycle(t *testing.T) {
	if os.Getenv("OVERGO_WEBUILANE_EXIT_HELPER") == "1" {
		return
	}
	self := testcheck.Must(os.Executable())(t)
	supervised := testcheck.Must(processcontrol.Start(t.Context(), processcontrol.Command{
		Path: self,
		Args: []string{"-test.run=^TestExternalProcessLifecycle$"},
		Env:  append(os.Environ(), "OVERGO_WEBUILANE_EXIT_HELPER=1"),
	}))(t)
	if _, err := waitDevToolsPort(t.Context(), processcontrol.WatchLine(nil, devToolsAnnouncement), supervised); err == nil {
		t.Fatal("exited browser reported a DevTools port")
	}
}
