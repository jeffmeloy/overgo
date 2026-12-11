package webuilane

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/webuilane/chromium"
	"path/filepath"
	"testing"
)

func TestWebUIBrowserDownloadIsolation(t *testing.T) {
	t.Parallel()
	if os.Getenv("OVERGO_WEBUI_LANE") != "1" {
		testskip.NotApplicable(t, "download isolation runs through cmd/webui-lane")
	}
	executable := testcheck.Must(chromium.Find(os.Getenv("OVERGO_BROWSER")))(t)
	const payload = "isolated browser download"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/download" {
			w.Header().Set("Content-Disposition", `attachment; filename="fixture.txt"`)
			w.Write([]byte(payload))
			return
		}
		w.Header().Set("Content-Type", "text/html")
		w.Write([]byte(`<a id="download" href="/download" download="fixture.txt">Download</a>`))
	}))
	defer server.Close()
	browser := testcheck.Must(Open(t.Context(), executable, server.URL))(t)
	defer browser.Close()
	// The page's socket keeps the download events it reads while it answers the page's calls, so the download's end is
	// read there, in the page's own context, which sends its downloads to the page's own folder.
	testcheck.NoError(t, browser.Eventually(t.Context(), `!!document.querySelector('#download')`))
	testcheck.NoError(t, browser.Evaluate(t.Context(), `(async()=>{const b=await (await fetch("/download")).blob();const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="fixture.txt";a.click()})()`, nil))
	testcheck.NoError(t, browser.AwaitDownload(t.Context(), "fixture.txt"))
	destination := filepath.Join(browser.profile, "downloads", "fixture.txt")
	data := testcheck.Must(os.ReadFile(destination))(t)
	if string(data) != payload {
		t.Fatal("download bytes differ")
	}
	profile := browser.profile
	testcheck.NoError(t, browser.Close())
	if _, err := os.Stat(profile); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("download profile survives close: %v", err)
	}
}
