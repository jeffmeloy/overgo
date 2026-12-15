package bookstudio

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"overgo/internal/webuilane"
)

func TestMediaUploadMagicByteSniffAndOriginBoundary(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	srv := NewServer(store, NewRunner(store), cfg)
	p, err := store.Create("Upload Guard Test", "A quiet parlour.", cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	// 1. Cross-site Origin must be rejected with 403 Forbidden.
	evilReq := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/assets/upload", bytes.NewReader([]byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00}))
	evilReq.Header.Set("Origin", "https://evil.example")
	evilW := httptest.NewRecorder()
	srv.ServeHTTP(evilW, evilReq)
	if evilW.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for cross-site origin, got %d %s", evilW.Code, evilW.Body.String())
	}

	// 2. HTML/SVG payload masquerading as upload must be rejected with 415 Unsupported Media Type.
	xssReq := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/assets/upload", strings.NewReader("<svg onload=alert(1)></svg>"))
	xssW := httptest.NewRecorder()
	srv.ServeHTTP(xssW, xssReq)
	if xssW.Code != http.StatusUnsupportedMediaType {
		t.Fatalf("expected 415 for SVG/HTML upload, got %d %s", xssW.Code, xssW.Body.String())
	}

	// 3. Valid PNG magic bytes from localhost origin succeed and publish atomically.
	pngBytes := []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d}
	okReq := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/assets/upload", bytes.NewReader(pngBytes))
	okReq.Header.Set("Origin", "http://127.0.0.1:8090")
	okW := httptest.NewRecorder()
	srv.ServeHTTP(okW, okReq)
	if okW.Code != http.StatusOK {
		t.Fatalf("expected 200 for PNG upload, got %d %s", okW.Code, okW.Body.String())
	}
	var out struct {
		Kind string `json:"kind"`
		Path string `json:"path"`
	}
	if err := json.Unmarshal(okW.Body.Bytes(), &out); err != nil {
		t.Fatalf("decode upload response: %v", err)
	}
	if out.Kind != "image" || !strings.HasSuffix(out.Path, ".png") {
		t.Fatalf("unexpected upload response: %+v", out)
	}
}

func TestOvergoDBAndHCSHTTPEndpoints(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	srv := NewServer(store, NewRunner(store), cfg)
	p, err := store.Create("Records & HCS Endpoint Test", "Stormy parlour.", cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	// 1. Commit project to OvergoDB via HTTP and read back snapshot.
	cReq := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/records/commit", nil)
	cW := httptest.NewRecorder()
	srv.ServeHTTP(cW, cReq)
	if cW.Code != http.StatusOK {
		t.Fatalf("POST records/commit status=%d body=%s", cW.Code, cW.Body.String())
	}
	var receipt struct {
		SnapshotID string `json:"snapshot_id"`
	}
	if err := json.Unmarshal(cW.Body.Bytes(), &receipt); err != nil || receipt.SnapshotID == "" {
		t.Fatalf("expected snapshot_id in commit receipt, got %s (err=%v)", cW.Body.String(), err)
	}

	gReq := httptest.NewRequest(http.MethodGet, "/api/projects/"+p.ID+"/records", nil)
	gW := httptest.NewRecorder()
	srv.ServeHTTP(gW, gReq)
	if gW.Code != http.StatusOK || !strings.Contains(gW.Body.String(), receipt.SnapshotID) {
		t.Fatalf("GET records status=%d body=%s", gW.Code, gW.Body.String())
	}

	// 2. Restore snapshot via HTTP.
	rReq := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/records/restore", strings.NewReader(`{"snapshot_id":"`+receipt.SnapshotID+`"}`))
	rW := httptest.NewRecorder()
	srv.ServeHTTP(rW, rReq)
	if rW.Code != http.StatusOK {
		t.Fatalf("POST records/restore status=%d body=%s", rW.Code, rW.Body.String())
	}

	// 3. Probe HCS capabilities & action proxy against an in-memory fake HCS server.
	fakeHCS := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true,"version":"2.5.0","path":"` + r.URL.Path + `"}`))
	}))
	defer fakeHCS.Close()

	capReq := httptest.NewRequest(http.MethodGet, "/api/hcs/capabilities?url="+fakeHCS.URL, nil)
	capW := httptest.NewRecorder()
	srv.ServeHTTP(capW, capReq)
	if capW.Code != http.StatusOK || !strings.Contains(capW.Body.String(), "2.5.0") {
		t.Fatalf("GET hcs/capabilities status=%d body=%s", capW.Code, capW.Body.String())
	}

	actReq := httptest.NewRequest(http.MethodPost, "/api/hcs/action", strings.NewReader(`{"url":"`+fakeHCS.URL+`","action":"get_job","job_id":"job-1"}`))
	actW := httptest.NewRecorder()
	srv.ServeHTTP(actW, actReq)
	if actW.Code != http.StatusOK || !strings.Contains(actW.Body.String(), "/h3c/api/v1/jobs/job-1") {
		t.Fatalf("POST hcs/action status=%d body=%s", actW.Code, actW.Body.String())
	}
}

func TestUIStaticModulesAndXSSSafety(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	srv := NewServer(store, NewRunner(store), DefaultConfig())

	for _, path := range []string{
		"/",
		"/app.js",
		"/view_script_studio.js",
		"/view_scene_state.js",
		"/view_shots_assets.js",
		"/view_nle_timeline.js",
		"/view_review_console.js",
	} {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		w := httptest.NewRecorder()
		srv.ServeHTTP(w, req)
		if w.Code != http.StatusOK {
			t.Fatalf("GET %s status=%d", path, w.Code)
		}
		body := w.Body.String()
		if strings.HasPrefix(path, "/view_") && !strings.Contains(body, "function esc(") {
			t.Fatalf("%s must define HTML escaping helper esc()", path)
		}
		if path == "/app.js" && strings.Contains(body, "function renderAssets(") {
			t.Fatalf("app.js still contains legacy inline renderAssets instead of view_shots_assets.js")
		}
	}
}

// TestBookStudioEditorBrowserLane drives all five modular BookStudio editor views inside a real
// headless Chromium instance via Overgo's internal/webuilane when OVERGO_WEBUI_LANE=1 is set.
func TestBookStudioEditorBrowserLane(t *testing.T) {
	if os.Getenv("OVERGO_WEBUI_LANE") != "1" {
		t.Skip("set OVERGO_WEBUI_LANE=1 to run headless Chromium editor lane")
	}
	chrome := findHeadlessChrome()
	if chrome == "" {
		t.Skip("no chromium/google-chrome binary on PATH")
	}

	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	srv := NewServer(store, NewRunner(store), cfg)
	p, err := store.Create("The Monkey's Paw — Browser Lane", "W.W. Jacobs", cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	// Populate the canonical 3-act screenplay fixture via public HTTP API.
	impReq := httptest.NewRequest(http.MethodPost, "/api/projects/"+p.ID+"/import-screenplan", strings.NewReader(`{"example_id":"monkeys-paw-full-3act"}`))
	impW := httptest.NewRecorder()
	srv.ServeHTTP(impW, impReq)
	if impW.Code != http.StatusOK {
		t.Fatalf("import fixture: %d %s", impW.Code, impW.Body.String())
	}

	ts := httptest.NewServer(srv)
	defer ts.Close()

	ctx := t.Context()
	browser, err := webuilane.Open(ctx, chrome, ts.URL)
	if err != nil {
		t.Fatalf("webuilane.Open: %v", err)
	}
	defer browser.Close()

	// Wait for project title to hydrate in the top bar.
	if err := browser.Eventually(ctx, `document.getElementById('proj-title')?.textContent?.includes('Browser Lane')`); err != nil {
		t.Fatalf("project did not load: %v", err)
	}

	// Walk all 5 core modular editor views and verify non-empty DOM hydration.
	for _, tab := range []struct {
		id       string
		mustHave string
	}{
		{"script", "Screenplay, Scene State"},
		{"scene-state", "Pre-Render"},
		{"assets", "Canonical Reference Cards"},
		{"nle", "Proportional Timeline Strip"},
		{"review", "Review Console"},
	} {
		var ok bool
		expr := `(() => { const b = document.querySelector('.tab[data-tab="` + tab.id + `"]'); if (!b) return false; b.click(); return (document.getElementById('tab-` + tab.id + `')?.textContent || '').includes('` + tab.mustHave + `'); })()`
		if err := browser.Evaluate(ctx, expr, &ok); err != nil || !ok {
			t.Fatalf("tab %q failed browser check (ok=%v err=%v)", tab.id, ok, err)
		}
	}

	// Trigger the live Pre-Render Gate inside Scene State tab and confirm PASS renders.
	if err := browser.Evaluate(ctx, `(() => { document.querySelector('.tab[data-tab="scene-state"]').click(); document.getElementById('btn-run-pre-render-gate').click(); return true; })()`, nil); err != nil {
		t.Fatalf("click pre-render gate: %v", err)
	}
	if err := browser.Eventually(ctx, `(document.getElementById('pre-render-gate-out')?.textContent || '').includes('PASS')`); err != nil {
		t.Fatalf("pre-render gate did not render PASS: %v", err)
	}
}

func TestDiscardTakeAndReorderSceneShotsHTTP(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	srv := NewServer(store, NewRunner(store), cfg)
	p := &Project{
		ID:       "nle-ops-test",
		Title:    "NLE Ops",
		Revision: 1,
		Config:   cfg,
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID: "sc1",
				Shots: []Shot{
					{
						ID:                "sh01",
						Mode:              "t2v",
						SelectedAttemptID: "att-1",
						Attempts: []ShotAttempt{
							{ID: "att-1", VideoPath: "takes/sh01_1.mp4"},
							{ID: "att-2", VideoPath: "takes/sh01_2.mp4"},
						},
					},
					{
						ID:           "sh02",
						Mode:         "continue",
						ParentShotID: "sh01",
						TransitionIn: "continuous_latent",
					},
				},
			}},
		}},
	}
	if err := store.Save(p); err != nil {
		t.Fatalf("store.Save: %v", err)
	}

	// Reject untrusted Origin on discard-take.
	badOrig := httptest.NewRequest(http.MethodPost, "/api/projects/nle-ops-test/shots/sh01/discard-take", strings.NewReader(`{"attempt_id":"att-2"}`))
	badOrig.Header.Set("Origin", "https://evil.example")
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, badOrig)
	if w.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for untrusted origin, got %d", w.Code)
	}

	// Discard candidate att-2 cleanly.
	discReq := httptest.NewRequest(http.MethodPost, "/api/projects/nle-ops-test/shots/sh01/discard-take", strings.NewReader(`{"expected_revision":1,"attempt_id":"att-2"}`))
	w = httptest.NewRecorder()
	srv.ServeHTTP(w, discReq)
	if w.Code != http.StatusOK {
		t.Fatalf("discard-take failed: %d %s", w.Code, w.Body.String())
	}

	// Refusing to discard sole remaining take must return 400.
	lastReq := httptest.NewRequest(http.MethodPost, "/api/projects/nle-ops-test/shots/sh01/discard-take", strings.NewReader(`{"attempt_id":"att-1"}`))
	w = httptest.NewRecorder()
	srv.ServeHTTP(w, lastReq)
	if w.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 discarding sole remaining take, got %d", w.Code)
	}

	// Reorder rejects incomplete shot_ids loudly.
	badOrder := httptest.NewRequest(http.MethodPost, "/api/projects/nle-ops-test/scenes/sc1/reorder-shots", strings.NewReader(`{"shot_ids":["sh01"]}`))
	w = httptest.NewRecorder()
	srv.ServeHTTP(w, badOrder)
	if w.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for incomplete reorder, got %d", w.Code)
	}

	// Valid permutation swaps sh02 ahead of sh01 cleanly.
	okOrder := httptest.NewRequest(http.MethodPost, "/api/projects/nle-ops-test/scenes/sc1/reorder-shots", strings.NewReader(`{"shot_ids":["sh02","sh01"]}`))
	w = httptest.NewRecorder()
	srv.ServeHTTP(w, okOrder)
	if w.Code != http.StatusOK {
		t.Fatalf("reorder-shots failed: %d %s", w.Code, w.Body.String())
	}
	reloaded, err := store.Load("nle-ops-test")
	if err != nil {
		t.Fatalf("store.Load: %v", err)
	}
	if reloaded.Chapters[0].Scenes[0].Shots[0].ID != "sh02" || reloaded.Chapters[0].Scenes[0].Shots[1].ID != "sh01" {
		t.Fatalf("unexpected shot order after reorder: %+v", reloaded.Chapters[0].Scenes[0].Shots)
	}
}

func findHeadlessChrome() string {
	for _, name := range []string{"chromium", "chromium-browser", "google-chrome", "google-chrome-stable"} {
		if p, err := LookTool(name); err == nil {
			return p
		}
	}
	return ""
}
