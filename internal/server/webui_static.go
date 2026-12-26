package server

import (
	"bytes"
	"cmp"
	"compress/gzip"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"errors"
	"io/fs"
	"net/http"
	"os"
	"path"
	"strings"
	"sync"
)

//go:embed webui
var webuiEmbed embed.FS

// webuiContentSecurityPolicy locks the self-contained client to same-origin
// scripts/connections with no inline scripts, no plugins, and no framing. Style
// keeps 'unsafe-inline' for the inline style attributes el()/SVG rely on.
const webuiContentSecurityPolicy = "default-src 'self'; " +
	"script-src 'self'; " +
	"style-src 'self' 'unsafe-inline'; " +
	"img-src 'self' data: blob:; " +
	"media-src 'self' data: blob:; " +
	"connect-src 'self'; " +
	"font-src 'self'; " +
	"object-src 'none'; " +
	"base-uri 'self'; " +
	"frame-ancestors 'none'; " +
	"form-action 'self'"

// webuiFS: the embedded client rooted at the webui/ directory, so request path
// "/style.css" maps to "style.css".
var webuiFS = sync.OnceValue(openWebUI)

func openWebUI() fs.FS {
	sub, err := fs.Sub(webuiEmbed, "webui")
	if err != nil {
		panic("server: webui embed sub: " + err.Error())
	}
	return sub
}

// webuiContentTypes: explicit content types for the asset extensions the GUI
// uses, so serving is deterministic regardless of the host's MIME registry.
var webuiContentTypes = map[string]string{
	".html": "text/html; charset=utf-8",
	".css":  "text/css; charset=utf-8",
	".js":   "text/javascript; charset=utf-8",
	".json": "application/json; charset=utf-8",
	".svg":  "image/svg+xml",
	".ico":  "image/x-icon",
	".map":  "application/json; charset=utf-8",
}

// webuiAsset is one embedded file as it is served: its bytes, their gzip where that is shorter, and the validator a
// browser revalidates its copy by, which is the SHA-256 of the bytes. Nothing expires on a clock: a new binary's file
// has other bytes and so another validator, and an unchanged one's is answered 304 (page-speed/cache).
type webuiAsset struct {
	data, zipped []byte
	validator    string
}

// Index names once, but read and compress each file only at its first
// request. Opening the shell then consumes no bytes of an unmounted tab's
// dynamic imports, and a covered test can account for the files it used.
var webuiAssets = sync.OnceValue(func() map[string]func() webuiAsset {
	assets := map[string]func() webuiAsset{}
	err := fs.WalkDir(webuiFS(), ".", func(name string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() {
			return err
		}
		assets[name] = sync.OnceValue(func() webuiAsset {
			data, err := fs.ReadFile(webuiFS(), name)
			if err != nil {
				panic("server: webui embed read: " + err.Error())
			}
			return prepareWebUIAsset(data)
		})
		return nil
	})
	if err != nil {
		panic("server: webui embed walk: " + err.Error())
	}
	return assets
})

func prepareWebUIAsset(data []byte) webuiAsset {
	digest := sha256.Sum256(data)
	asset := webuiAsset{data: data, validator: `W/"` + hex.EncodeToString(digest[:]) + `"`}
	var zipped bytes.Buffer
	writer := gzip.NewWriter(&zipped)
	if _, err := writer.Write(data); err != nil {
		panic("server: webui gzip: " + err.Error())
	}
	if err := writer.Close(); err != nil {
		panic("server: webui gzip: " + err.Error())
	}
	if zipped.Len() < len(data) {
		asset.zipped = zipped.Bytes()
	}
	return asset
}

// headerNames says a comma-separated header names value, as a browser writes If-None-Match and Accept-Encoding: an
// entity tag is compared without its weakness mark, a coding without its quality.
func headerNames(header, value string) bool {
	for entry := range strings.SplitSeq(header, ",") {
		entry, _, _ = strings.Cut(strings.TrimSpace(entry), ";")
		if entry == "*" || strings.TrimPrefix(entry, "W/") == strings.TrimPrefix(value, "W/") {
			return true
		}
	}
	return false
}

// serveWebUI serves the embedded GUI. It is reached only from the router's
// default case, so every API route (all exact-match) takes precedence and can
// never be shadowed. Assets are public — the shell loads without a bearer and
// authenticates its API calls separately. "/" resolves to index.html; the app
// uses hash routing, so no server-side SPA fallback is needed and an unknown
// path returns the same 404 the router used to emit.
func (h *Handler) serveWebUI(response http.ResponseWriter, request *http.Request) {
	serveWebUIAssets(response, request, h.config.WebUIDir)
}

// serveWebUIAssets: the client from the embed, or from dir when set (development: disk on every request, caching off).
func serveWebUIAssets(response http.ResponseWriter, request *http.Request, dir string) {
	if request.Method != http.MethodGet && request.Method != http.MethodHead {
		writeError(response, http.StatusNotFound, "not_found", "route not found")
		return
	}
	name := strings.TrimPrefix(request.URL.Path, "/")
	name = cmp.Or(name, "index.html")
	name = path.Clean(name)
	// path.Clean on a rooted-then-trimmed name cannot escape, but reject any
	// traversal or absolute remnant defensively before touching the FS.
	if name == "." || strings.HasPrefix(name, "../") || strings.HasPrefix(name, "/") {
		writeError(response, http.StatusNotFound, "not_found", "route not found")
		return
	}
	// One shell: the historical workbench address keeps working and serves
	// the same document, so bookmarks, the launcher and the acceptance lane
	// need no change.
	if name == "app.html" {
		name = "index.html"
	}
	// The embed's file carries its validator, so a browser that holds it asks and is answered 304 with no body, and one
	// that takes gzip is sent the shorter copy; a development directory is read from disk on every request, uncached.
	var asset webuiAsset
	cache, status := "no-cache", http.StatusOK
	if dir != "" {
		data, err := fs.ReadFile(os.DirFS(dir), name)
		if errors.Is(err, fs.ErrNotExist) || errors.Is(err, fs.ErrInvalid) {
			writeError(response, http.StatusNotFound, "not_found", "route not found")
			return
		}
		if err != nil {
			writeError(response, http.StatusInternalServerError, "webui_unreadable", err.Error())
			return
		}
		asset, cache = webuiAsset{data: data}, "no-store"
	} else if embedded, found := webuiAssets()[name]; found {
		asset = embedded()
	} else {
		writeError(response, http.StatusNotFound, "not_found", "route not found")
		return
	}
	data := asset.data
	if asset.validator != "" {
		response.Header().Set("ETag", asset.validator)
		response.Header().Set("Vary", "Accept-Encoding")
		if headerNames(request.Header.Get("If-None-Match"), asset.validator) {
			status, data = http.StatusNotModified, nil
		} else if asset.zipped != nil && headerNames(request.Header.Get("Accept-Encoding"), "gzip") {
			response.Header().Set("Content-Encoding", "gzip")
			data = asset.zipped
		}
	}
	if contentType, ok := webuiContentTypes[strings.ToLower(path.Ext(name))]; ok {
		response.Header().Set("Content-Type", contentType)
	}
	response.Header().Set("Cache-Control", cache)
	// The client is fully self-contained (no external hosts) and carries no inline
	// scripts — the page lists the shell's own scripts, of which boot.js loads the
	// libraries and the manifest's modules from the same origin, and DOM handlers are
	// attached via addEventListener — so a strict CSP holds: script from same
	// origin only, no plugins, no framing. Inline STYLE attributes are used
	// throughout (el() and SVG), so style keeps 'unsafe-inline' (style injection
	// is far lower risk than script). This is defense in depth over the markdown
	// renderer's own DOM-only, scheme-checked output.
	response.Header().Set("Content-Security-Policy", webuiContentSecurityPolicy)
	response.Header().Set("X-Content-Type-Options", "nosniff")
	response.Header().Set("Referrer-Policy", "no-referrer")
	response.WriteHeader(status)
	if request.Method == http.MethodHead {
		return
	}
	_, _ = response.Write(data)
}
