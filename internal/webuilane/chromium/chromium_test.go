package chromium

import (
	"errors"
	"os"
	"strings"
	"testing"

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

// TestTheBrowsersOutputKeepsItsNewestTail holds what a browser wrote to its newest bytes, bounded, so the diagnostics a
// stall writes last are what a failed wait or run shows.
func TestTheBrowsersOutputKeepsItsNewestTail(t *testing.T) {
	t.Parallel()
	written := &output{}
	_, _ = written.Write([]byte(strings.Repeat("x", outputTailBytes+128)))
	_, _ = written.Write([]byte("\nERROR:media_recorder_encoder: h264 flush stalled\n"))
	if kept := written.String(); len(kept) > outputTailBytes || !strings.HasSuffix(kept, "h264 flush stalled") {
		t.Fatalf("the browser's output kept %d bytes ending %q; want at most %d, ending on the newest line", len(kept), kept[max(len(kept)-40, 0):], outputTailBytes)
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
