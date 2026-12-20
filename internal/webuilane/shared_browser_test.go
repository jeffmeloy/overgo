package webuilane

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/webuilane/chromium"
)

// contextChildEnvironment names, for a browser test the check below runs in a process of its own, the page it opens.
const contextChildEnvironment = "OVERGO_WEBUILANE_CONTEXT_CHILD"

// TestWebUIBrowserTestsShareOneBrowserInContextsOfTheirOwn holds the browser tests a run hands a browser to sharing it
// (SQA-760: up to 172 browser tests each started and ended a headless Chromium and its profile, 144-166 s of a
// landing's lanes): the run starts one (chromium.Start, as chromium.Lane does for the webui lane) and hands it to each
// test's process by its environment, as the lane does, and three tests, each in a process of its own and each opening
// two pages at once, start no browser of their own; each page opens in a browser context of its own, so it finds none
// of the cookies, storage or cache another page left; the contexts go with their pages, and the browser with the run.
func TestWebUIBrowserTestsShareOneBrowserInContextsOfTheirOwn(t *testing.T) {
	if page := os.Getenv(contextChildEnvironment); page != "" {
		openTwoPages(t, page)
		return
	}
	if os.Getenv(clioptions.WebUILaneEnvironment) != "1" {
		testskip.NotApplicable(t, "a browser test runs through cmd/webui-lane")
	}
	t.Parallel()
	installed := testcheck.Must(chromium.Find(os.Getenv("OVERGO_BROWSER")))(t)
	folder := t.TempDir()
	starts, counting := filepath.Join(folder, "starts"), filepath.Join(folder, "browser")
	// The browser the tests are given counts each start of it before it runs the installed one.
	testcheck.NoError(t, os.WriteFile(counting, []byte("#!/bin/sh\necho start >> '"+starts+"'\nexec '"+installed+"' \"$@\"\n"), 0o700))
	var fetched atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/cached" {
			fetched.Add(1)
			w.Header().Set("Cache-Control", "max-age=3600")
			_, _ = w.Write([]byte("kept for an hour"))
			return
		}
		w.Header().Set("Content-Type", "text/html")
		_, _ = w.Write([]byte(`<!doctype html><title>a browser test's page</title>`))
	}))
	defer server.Close()
	ctx := t.Context()
	shared := testcheck.Must(chromium.Start(ctx, counting))(t)
	defer shared.Close()
	self := testcheck.Must(os.Executable())(t)
	const tests, pages = 3, 2
	for test := range tests {
		output, err := processcontrol.CombinedOutput(ctx, processcontrol.Command{
			Path: self, Args: []string{"-test.run=^TestWebUIBrowserTestsShareOneBrowserInContextsOfTheirOwn$", "-test.v"},
			Env: append(os.Environ(), "OVERGO_BROWSER="+counting, contextChildEnvironment+"="+server.URL, shared.Environment()),
		})
		if err != nil {
			t.Fatalf("browser test %d of %d failed: %v\n%s", test+1, tests, err, output)
		}
	}
	if started := strings.Count(string(testcheck.Must(os.ReadFile(starts))(t)), "start"); started != 1 {
		t.Errorf("%d browser tests, each in a process of its own, started %d browsers; want the one their run shares", tests, started)
	}
	if answered := fetched.Load(); answered != tests*pages {
		t.Errorf("the server answered %d of the %d pages' fetches of a response cached for an hour; want each page's cache its own", answered, tests*pages)
	}
	// What the pages made went with them: the browser holds no context of theirs.
	control := testcheck.Must(dialWebSocket(ctx, shared.Endpoint()))(t)
	defer control.close()
	var contexts struct {
		BrowserContextIDs []string `json:"browserContextIds"`
	}
	testcheck.NoError(t, control.call(ctx, "Target.getBrowserContexts", nil, &contexts))
	if len(contexts.BrowserContextIDs) != 0 {
		t.Errorf("the closed pages left the browser contexts %v", contexts.BrowserContextIDs)
	}
	testcheck.NoError(t, shared.Close())
	if ended, err := dialWebSocket(ctx, shared.Endpoint()); err == nil {
		_ = ended.close()
		t.Error("the run's browser still answers after its close")
	}
}

// openTwoPages is one browser test of the check above, in a process of its own: it opens two pages at once, in the
// browser its run hands it, and each must find nothing another page left before it leaves its own cookie, storage and
// cached response.
func openTwoPages(t *testing.T, page string) {
	// The handed browser has already started through the counting script.
	// Its real executable must be visible to each child, even without Find.
	executable := os.Getenv("OVERGO_BROWSER")
	notes := os.Getenv(dataroot.ReadsEnvironment)
	if notes == "" {
		notes = filepath.Join(t.TempDir(), "reads")
		testcheck.NoError(t, dataroot.StartReadNotes(notes, filepath.Dir(notes)))
		t.Setenv(dataroot.ReadsEnvironment, notes)
	}
	ctx := t.Context()
	var opened []*Browser
	for range 2 {
		browser := testcheck.Must(Open(ctx, executable, page))(t)
		defer browser.Close()
		opened = append(opened, browser)
	}
	names := testcheck.Must(dataroot.ReadNotes(notes, filepath.Dir(notes)))(t)
	var line struct {
		Arguments []string `json:"arguments"`
	}
	testcheck.NoError(t, opened[0].control.call(ctx, "Browser.getBrowserCommandLine", nil, &line))
	found := false
	for _, name := range names {
		if path, runtime := readnotes.NotedRuntime(name); runtime && path != executable && path == line.Arguments[0] {
			found = true
		}
	}
	if !found {
		t.Fatalf("shared browser launched by %s ran %s but noted %v", executable, line.Arguments[0], names)
	}
	for number, browser := range opened {
		var found json.RawMessage
		testcheck.NoError(t, browser.Evaluate(ctx, `(async () => {
  const found = {cookies: document.cookie, stored: localStorage.length};
  document.cookie = "left=" + Math.random() + "; max-age=3600";
  localStorage.setItem("left", "by an earlier page");
  await (await fetch("/cached")).text();
  return found;
})()`, &found))
		if string(found) != `{"cookies":"","stored":0}` {
			t.Fatalf("page %d opened onto what another page left: %s", number+1, found)
		}
	}
}

// TestWebUIBrowserOpensOnlyInABrowserStartedAsTheLaneStartsOne holds a page to the browser the lane's code starts: one
// handed to a test that runs without a switch every browser the lane drives runs with (chromium.Switches) is refused,
// naming it, so a test's executed reach holds the switches its browser ran with, wherever the browser was started.
func TestWebUIBrowserOpensOnlyInABrowserStartedAsTheLaneStartsOne(t *testing.T) {
	// Serial: it hands its own process another browser through the environment.
	if os.Getenv(clioptions.WebUILaneEnvironment) != "1" {
		testskip.NotApplicable(t, "a browser test runs through cmd/webui-lane")
	}
	installed := testcheck.Must(chromium.Find(os.Getenv("OVERGO_BROWSER")))(t)
	stripping := filepath.Join(t.TempDir(), "browser")
	// The browser given starts the installed one without --disable-background-networking.
	testcheck.NoError(t, os.WriteFile(stripping, []byte("#!/bin/sh\nfor switched; do shift; [ \"$switched\" = --disable-background-networking ] || set -- \"$@\" \"$switched\"; done\nexec '"+installed+"' \"$@\"\n"), 0o700))
	other := testcheck.Must(chromium.Start(t.Context(), stripping))(t)
	defer other.Close()
	t.Setenv(chromium.HandedEnvironment, other.Endpoint())
	if browser, err := Open(t.Context(), installed, "about:blank"); err == nil || !strings.Contains(err.Error(), "runs without --disable-background-networking") {
		_ = browser.Close()
		t.Fatalf("a page opened in a browser started without --disable-background-networking: %v", err)
	}
}
