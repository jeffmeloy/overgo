package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// pageOpenRecordEnvironment names the record a measured page open is appended to, a path relative to the repository
// and inside it (docs/verification/webui-load.jsonl); with none named the open is measured and logged alone.
const pageOpenRecordEnvironment = "OVERGO_WEBUI_LOAD_RECORD"

// pageOpen is what one open of the page cost, read from the browser's own resource timings once the first tab has
// mounted and the shell awaits nothing: the requests made, the bytes that crossed the wire for them (headers and
// bodies; a response answered from the browser's copy counts none), those of the scripts and of the stylesheet among
// them, the bodies' bytes as sent, when the last response ended, from the navigation's start, and the paths asked for.
type pageOpen struct {
	Requests       int      `json:"requests"`
	Transferred    int64    `json:"transferred"`
	ScriptBytes    int64    `json:"script_bytes"`
	StyleBytes     int64    `json:"style_bytes"`
	BodyBytes      int64    `json:"body_bytes"`
	LastResponseMS float64  `json:"last_response_ms"`
	Paths          []string `json:"paths,omitempty"`
}

// String is the open on one line, for a leg and a log.
func (open pageOpen) String() string {
	return fmt.Sprintf("%d requests, %d bytes transferred (%d of scripts, %d of the stylesheet), %d bytes of bodies, the last response at %.0f ms",
		open.Requests, open.Transferred, open.ScriptBytes, open.StyleBytes, open.BodyBytes, open.LastResponseMS)
}

// pageSource is the code a measurement opened: the commit the checkout held and the paths its tree held changed from
// it, the record's own path left out.
type pageSource struct {
	Commit  string
	Changed []string
}

// pageOpenLine is one measurement as the record keeps it: the commit the checkout held, the paths its tree held
// changed from it, whether the page measured was that commit's alone (no changed path among the client's files or the
// file that serves them), when, and a first and a second open of one browser.
type pageOpenLine struct {
	Commit    string   `json:"commit"`
	Changed   []string `json:"changed"`
	Committed bool     `json:"committed"`
	At        string   `json:"at"`
	First     pageOpen `json:"first"`
	Second    pageOpen `json:"second"`
}

// pageOpenScript reads the open from the page: the document's own entry and every resource entry since its
// navigation began. A script is told by its path's end, since the loader's script elements and a fetch both list as
// resources.
const pageOpenScript = `(() => {
  const entries = [...performance.getEntriesByType("navigation"), ...performance.getEntriesByType("resource")];
  const path = (entry) => new URL(entry.name, location.href).pathname;
  const sum = (kept, read) => kept.reduce((total, entry) => total + (read(entry) || 0), 0);
  const scripts = entries.filter((entry) => path(entry).endsWith(".js"));
  const styles = entries.filter((entry) => path(entry).endsWith(".css"));
  return JSON.stringify({
    requests: entries.length,
    transferred: sum(entries, (entry) => entry.transferSize),
    script_bytes: sum(scripts, (entry) => entry.transferSize),
    style_bytes: sum(styles, (entry) => entry.transferSize),
    body_bytes: sum(entries, (entry) => entry.encodedBodySize),
    last_response_ms: Math.max(...entries.map((entry) => entry.responseEnd)),
    paths: entries.map(path),
  });
})()`

// pageOpened is the page with its first tab mounted and nothing awaited: the state an open is read at.
const pageOpened = `!!window.overgo && !!document.querySelector("#panel-chat.active:not([aria-busy])") && overgo.api.inFlight() === 0`

// readPageOpen reads the open the browser's page holds.
func readPageOpen(ctx context.Context, browser *webuilane.Browser) (pageOpen, error) {
	var encoded string
	if err := browser.Evaluate(ctx, pageOpenScript, &encoded); err != nil {
		return pageOpen{}, err
	}
	var open pageOpen
	if err := json.Unmarshal([]byte(encoded), &open); err != nil {
		return pageOpen{}, fmt.Errorf("the page's open reads %s: %w", encoded, err)
	}
	return open, nil
}

// readPageSource reads the source of the checkout at repository. A record path that is not relative to the repository
// and inside it is refused here, before the page is opened.
func readPageSource(ctx context.Context, repository, record string) (pageSource, error) {
	if !filepath.IsLocal(filepath.FromSlash(record)) {
		return pageSource{}, fmt.Errorf("the page-open record %s is not a path relative to the repository and inside it (as docs/verification/webui-load.jsonl is)", record)
	}
	commit, err := gitauthority.Query(ctx, repository, "rev-parse", "HEAD")
	if err != nil {
		return pageSource{}, err
	}
	status, err := gitauthority.Query(ctx, repository, "status", "--porcelain", "--untracked-files=all")
	if err != nil {
		return pageSource{}, err
	}
	source := pageSource{Commit: strings.TrimSpace(string(commit)), Changed: []string{}}
	for line := range bytes.Lines(status) {
		if path := strings.TrimSpace(string(line[min(3, len(line)):])); path != "" && path != filepath.ToSlash(record) {
			source.Changed = append(source.Changed, path)
		}
	}
	return source, nil
}

// servesThePage says a changed path is one a page open reads: the client's files or the file that serves them.
func servesThePage(path string) bool {
	return strings.HasPrefix(path, "internal/server/webui/") || path == "internal/server/webui_static.go"
}

// appendPageOpen appends line to the record at path in repository, one JSON line, under source, the commit and the
// changed paths read as the measurement began. A checkout whose commit moved while the page was measured appends
// nothing and is refused: its line would name code the browser did not open.
func appendPageOpen(ctx context.Context, repository, path string, source pageSource, line pageOpenLine) error {
	now, err := readPageSource(ctx, repository, path)
	if err != nil {
		return err
	}
	if now.Commit != source.Commit {
		return fmt.Errorf("the checkout moved from %s to %s while the page was measured; nothing is appended", source.Commit, now.Commit)
	}
	line.Commit, line.Changed, line.Committed = source.Commit, source.Changed, !slices.ContainsFunc(source.Changed, servesThePage)
	line.First.Paths, line.Second.Paths = nil, nil
	encoded, err := json.Marshal(line)
	if err != nil {
		return err
	}
	record, err := os.OpenFile(filepath.Join(repository, filepath.FromSlash(path)), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	_, err = record.Write(append(encoded, '\n'))
	return errors.Join(err, record.Close())
}

// TestWebUIBrowserPageOpenIsMeasured measures what opening the page costs, so a change to how the page loads is judged
// against a number (page-baseline/load). Over the fixture server it opens the page in a real browser, waits until the
// first tab has mounted and the shell awaits nothing, and reads the browser's own resource timings; it then reloads
// the page in the same browser and reads them again, the second open being the one a person makes every day.
//
// What it holds is exact and is no property of this machine: an open requests the shell's script, the stylesheet, the
// manifest and the first tab's module; its scripts and its stylesheet cross the wire and are counted in what was
// transferred; and a second open asks for every script and stylesheet the first did. The bytes and the time are
// recorded and never held here: a later step holds the bytes once it has changed them, and the time is this machine's.
//
// With OVERGO_WEBUI_LOAD_RECORD naming a record, a measurement whose checks held is appended to it as one line with
// the commit the checkout held, the paths changed from it, and whether the page was that commit's alone.
func TestWebUIBrowserPageOpenIsMeasured(t *testing.T) {
	// Serial: it records how long a page open took, which a test running beside it would lengthen.
	requireWebUILane(t, "the page-open measurement uses Chromium through cmd/webui-lane")
	repository := filepath.Join("..", "..")
	record := os.Getenv(pageOpenRecordEnvironment)
	var source pageSource
	if record != "" {
		source = testcheck.Must(readPageSource(t.Context(), repository, record))(t)
	}
	store := overgodbtest.Open(t, t.TempDir())
	server := httptest.NewServer(newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{})))
	defer server.Close()
	ctx, browser, _, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()

	settle(pageOpened)
	first := testcheck.Must(readPageOpen(ctx, browser))(t)
	testcheck.NoError(t, browser.Reload(ctx))
	settle(pageOpened)
	second := testcheck.Must(readPageOpen(ctx, browser))(t)

	for _, wanted := range []string{"/boot.js", "/style.css", "/workspace/manifest", "/mod/chat.js"} {
		if !slices.Contains(first.Paths, wanted) {
			t.Errorf("the first open requested %v, and %s is not among them", first.Paths, wanted)
		}
	}
	if first.ScriptBytes <= 0 || first.StyleBytes <= 0 || first.Transferred < first.ScriptBytes+first.StyleBytes {
		t.Errorf("the first open reads %s; want its scripts and its stylesheet to have crossed the wire and to be counted in what was transferred", first)
	}
	// The page's own files, which the browser's own request for an icon, made once a session, is not among.
	for _, path := range first.Paths {
		if (strings.HasSuffix(path, ".js") || strings.HasSuffix(path, ".css")) && !slices.Contains(second.Paths, path) {
			t.Errorf("the second open did not ask for %s, which the first did", path)
		}
	}
	if record != "" && !t.Failed() {
		line := pageOpenLine{At: time.Now().UTC().Format(time.RFC3339), First: first, Second: second}
		testcheck.NoError(t, appendPageOpen(ctx, repository, record, source, line))
	}
	webuilane.Leg(t, "page-open", "first open: %s; second open: %s", first, second)
}
