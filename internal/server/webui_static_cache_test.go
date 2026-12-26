package server

import (
	"bytes"
	"compress/gzip"
	"io"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestThePagesFilesRevalidateAndCompress holds how the embedded client is served (page-speed/cache). Each file carries
// a validator made of its own bytes; a request that names it is answered 304 with no body, and one that names another
// is sent the file; a browser that takes gzip is sent the shorter copy, which unpacks to the file's bytes, and one that
// does not is sent the bytes as they are; a development directory is served from disk with no validator and nothing
// kept. Every file had been sent whole and uncompressed on every open: 620,806 bytes on a second open of the page
// (docs/verification/webui-load.jsonl, 2026-11-25).
func TestThePagesFilesRevalidateAndCompress(t *testing.T) {
	t.Parallel()
	get := func(dir string, headers map[string]string) *httptest.ResponseRecorder {
		request := httptest.NewRequest(http.MethodGet, "/boot.js", nil)
		for name, value := range headers {
			request.Header.Set(name, value)
		}
		response := httptest.NewRecorder()
		serveWebUIAssets(response, request, dir)
		return response
	}
	script := testcheck.Must(fs.ReadFile(webuiFS(), "boot.js"))(t)

	plain := get("", nil)
	validator := plain.Header().Get("ETag")
	if plain.Code != http.StatusOK || validator == "" || plain.Header().Get("Content-Encoding") != "" || !bytes.Equal(plain.Body.Bytes(), script) {
		t.Fatalf("a request that takes no coding was answered %d with validator %q, coding %q and %d bytes; want the file's %d bytes as they are, with a validator",
			plain.Code, validator, plain.Header().Get("Content-Encoding"), plain.Body.Len(), len(script))
	}
	if held := get("", map[string]string{"If-None-Match": validator}); held.Code != http.StatusNotModified || held.Body.Len() != 0 || held.Header().Get("ETag") != validator {
		t.Fatalf("a request naming the file's validator was answered %d with %d bytes and validator %q; want 304, no body and the validator", held.Code, held.Body.Len(), held.Header().Get("ETag"))
	}
	if other := get("", map[string]string{"If-None-Match": `W/"0000"`}); other.Code != http.StatusOK || !bytes.Equal(other.Body.Bytes(), script) {
		t.Fatalf("a request naming another validator was answered %d with %d bytes; want the file", other.Code, other.Body.Len())
	}
	zipped := get("", map[string]string{"Accept-Encoding": "br;q=1.0, gzip;q=0.8"})
	if zipped.Code != http.StatusOK || zipped.Header().Get("Content-Encoding") != "gzip" || zipped.Body.Len() >= len(script) || zipped.Header().Get("ETag") != validator {
		t.Fatalf("a request that takes gzip was answered %d, coding %q, %d bytes for a file of %d, validator %q; want the shorter gzip copy under the same validator",
			zipped.Code, zipped.Header().Get("Content-Encoding"), zipped.Body.Len(), len(script), zipped.Header().Get("ETag"))
	}
	unpacked := testcheck.Must(io.ReadAll(testcheck.Must(gzip.NewReader(zipped.Body))(t)))(t)
	if !bytes.Equal(unpacked, script) {
		t.Fatalf("the gzip copy unpacks to %d bytes that are not the file's %d", len(unpacked), len(script))
	}
	seen := map[string]string{}
	for name, load := range webuiAssets() {
		asset := load()
		if earlier, taken := seen[asset.validator]; taken {
			t.Errorf("%s and %s carry one validator, %s", name, earlier, asset.validator)
		}
		seen[asset.validator] = name
	}

	directory := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "boot.js"), []byte("edited"), 0o644))
	edited := get(directory, map[string]string{"If-None-Match": validator, "Accept-Encoding": "gzip"})
	if edited.Code != http.StatusOK || edited.Body.String() != "edited" || edited.Header().Get("ETag") != "" || edited.Header().Get("Cache-Control") != "no-store" {
		t.Fatalf("a development directory's file was answered %d %q with validator %q and Cache-Control %q; want the file from disk, no validator, no-store",
			edited.Code, edited.Body.String(), edited.Header().Get("ETag"), edited.Header().Get("Cache-Control"))
	}
}
