package chromium

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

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
	if _, err := waitEndpoint(t.Context(), processcontrol.WatchLine(nil, devToolsAnnouncement), supervised); err == nil {
		t.Fatal("exited browser reported a DevTools port")
	}
}

// TestABrowserEndsWithItsProfile starts a browser as the lane does and ends it: its endpoint is a browser-wide DevTools
// address, its close ends its process and removes its temporary profile, and a second close does nothing.
func TestABrowserEndsWithItsProfile(t *testing.T) {
	t.Parallel()
	process := testcheck.Must(Start(t.Context(), testcheck.Must(Find(os.Getenv("OVERGO_BROWSER")))(t)))(t)
	if !strings.HasPrefix(process.Endpoint(), "ws://127.0.0.1:") || !strings.Contains(process.Endpoint(), "/devtools/browser/") ||
		process.Environment() != HandedEnvironment+"="+process.Endpoint() {
		t.Errorf("the browser's endpoint is %q and the entry that hands it over %q", process.Endpoint(), process.Environment())
	}
	supervised, profile := process.supervised, process.profile
	testcheck.NoError(t, process.Close())
	select {
	case <-supervised.Done():
	default:
		t.Error("the browser outlived its close")
	}
	if _, err := os.Stat(profile); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("the browser's profile survives its close: %v", err)
	}
	testcheck.NoError(t, process.Close())
}

// TestAFoundBrowserIsNoted holds the browser a test finds to that test's notes (readnotes.Runtime), though the test is
// handed one already running, so an upgraded browser owes the tests that used it (SQA-938).
func TestAFoundBrowserIsNoted(t *testing.T) {
	folder := t.TempDir()
	browser, notes := filepath.Join(folder, "chromium"), filepath.Join(folder, "data-reads")
	testcheck.NoError(t, os.WriteFile(browser, []byte("#!/bin/sh\n"), 0o700))
	testcheck.NoError(t, dataroot.StartReadNotes(notes, folder))
	t.Setenv(dataroot.ReadsEnvironment, notes)
	found := testcheck.Must(Find(browser))(t)
	names := testcheck.Must(dataroot.ReadNotes(notes, folder))(t)
	if len(names) != 1 {
		t.Fatalf("finding %s noted %q, want it alone", found, names)
	}
	if path, runtime := readnotes.NotedRuntime(names[0]); !runtime || path != browser {
		t.Errorf("finding %s noted %q, want the browser as a runtime", found, names)
	}
}
