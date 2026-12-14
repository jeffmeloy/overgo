package bookstudio

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestServerEndToEndAPIAndUI(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	runner := NewRunner(store)
	srv := NewServer(store, runner, DefaultConfig())
	ts := httptest.NewServer(srv)
	defer ts.Close()

	// 1. Embedded HTML UI must serve cleanly.
	resp, err := http.Get(ts.URL + "/")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET / failed: status=%v err=%v", resp, err)
	}
	resp.Body.Close()

	// 2. Catalog endpoint returns engines + curated H3 LoRAs.
	resp, err = http.Get(ts.URL + "/api/catalog")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /api/catalog failed: %v", err)
	}
	var cat struct {
		LoRAs []LoRACatalogEntry `json:"loras"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&cat); err != nil || len(cat.LoRAs) < 8 {
		t.Fatalf("expected >=8 curated H3 LoRAs, got %d (err=%v)", len(cat.LoRAs), err)
	}
	resp.Body.Close()

	// 3. Create project and run dry-run pipeline via HTTP.
	createBody := `{"title":"Glass Tower","book_text":"Elena opened the copper door.\n\n\"Don't touch the dial,\" Marcus warned."}`
	resp, err = http.Post(ts.URL+"/api/projects", "application/json", strings.NewReader(createBody))
	if err != nil || resp.StatusCode != http.StatusCreated {
		t.Fatalf("POST /api/projects failed: %v", err)
	}
	var proj Project
	if err := json.NewDecoder(resp.Body).Decode(&proj); err != nil {
		t.Fatalf("decode project: %v", err)
	}
	resp.Body.Close()

	evCh, unsub := runner.Subscribe(proj.ID)
	defer unsub()

	resp, err = http.Post(ts.URL+"/api/projects/"+proj.ID+"/run", "application/json", bytes.NewReader([]byte(`{}`)))
	if err != nil || resp.StatusCode != http.StatusAccepted {
		t.Fatalf("POST /run failed: %v", err)
	}
	resp.Body.Close()

	// Wait directly on pipeline completion events (event-driven, zero fixed timer).
	for {
		r, err := http.Get(ts.URL + "/api/projects/" + proj.ID)
		if err != nil {
			t.Fatalf("GET project: %v", err)
		}
		_ = json.NewDecoder(r.Body).Decode(&proj)
		r.Body.Close()
		if proj.Status == StatusCompleted || proj.Status == StatusFailed {
			break
		}
		if _, ok := <-evCh; !ok {
			break
		}
	}
	if proj.Status != StatusCompleted {
		t.Fatalf("expected completed status, got %q (err=%q)", proj.Status, proj.LastError)
	}

	// 4. Artifact endpoint must serve generated preview SVG.
	shot0 := proj.Chapters[0].Scenes[0].Shots[0]
	prev := shot0.Attempts[0].PreviewPath
	artResp, err := http.Get(ts.URL + "/artifacts/" + proj.ID + "/" + prev)
	if err != nil || artResp.StatusCode != http.StatusOK {
		t.Fatalf("GET artifact %s failed: %v", prev, err)
	}
	artResp.Body.Close()

	// Verify Drama 3 scaling & Low-VRAM DiT schedule endpoints.
	for _, ep := range []string{"/api/drama3/profile?vram_gb=8", "/api/drama3/profile?vram_gb=24", "/api/lowvram/schedules?vram_gb=12"} {
		resp, err := http.Get(ts.URL + ep)
		if err != nil || resp.StatusCode != http.StatusOK {
			t.Fatalf("GET %s failed: err=%v resp=%v", ep, err, resp)
		}
		resp.Body.Close()
	}

	// Verify on-demand single-shot controlling-model review, Two-Pass H3 Director, 3D blocking bake, & export endpoints.
	revResp, err := http.Post(ts.URL+"/api/projects/"+proj.ID+"/shots/"+shot0.ID+"/review", "application/json", bytes.NewReader([]byte(`{}`)))
	if err != nil || revResp.StatusCode != http.StatusOK {
		t.Fatalf("POST shot review failed: err=%v resp=%v", err, revResp)
	}
	revResp.Body.Close()

	dirResp, err := http.Post(ts.URL+"/api/projects/"+proj.ID+"/shots/"+shot0.ID+"/direct", "application/json", bytes.NewReader([]byte(`{}`)))
	if err != nil || dirResp.StatusCode != http.StatusOK {
		t.Fatalf("POST shot direct failed: err=%v resp=%v", err, dirResp)
	}
	dirResp.Body.Close()

	blkBody, _ := json.Marshal(shot0.StageBlocking)
	blkReq, _ := http.NewRequest(http.MethodPut, ts.URL+"/api/projects/"+proj.ID+"/shots/"+shot0.ID+"/blocking", bytes.NewReader(blkBody))
	blkReq.Header.Set("Content-Type", "application/json")
	blkResp, err := http.DefaultClient.Do(blkReq)
	if err != nil || blkResp.StatusCode != http.StatusOK {
		t.Fatalf("PUT shot blocking failed: err=%v resp=%v", err, blkResp)
	}
	blkResp.Body.Close()

	exportDir := t.TempDir()
	expBody, _ := json.Marshal(map[string]string{"workspace_dir": exportDir})
	expResp, err := http.Post(ts.URL+"/api/projects/"+proj.ID+"/export", "application/json", bytes.NewReader(expBody))
	if err != nil || expResp.StatusCode != http.StatusOK {
		t.Fatalf("POST export failed: err=%v resp=%v", err, expResp)
	}
	var expRep ExportReport
	if err := json.NewDecoder(expResp.Body).Decode(&expRep); err != nil {
		t.Fatalf("decode export report: %v", err)
	}
	expResp.Body.Close()
	if expRep.Images == 0 || expRep.Audio == 0 || expRep.Clips == 0 || len(expRep.FinalOutputs) < 2 {
		t.Fatalf("unexpected export report: %+v", expRep)
	}
}
