package h3

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestHCSClientRoundTripAndContinueToEndExitMode(t *testing.T) {
	var seenPaths []string
	var gotIdempotency string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenPaths = append(seenPaths, r.Method+" "+r.URL.Path)
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/h3c/api/v1/capabilities":
			_ = json.NewEncoder(w).Encode(map[string]any{"api_version": "v1", "hcs_version": "2.5.0"})
		case r.Method == http.MethodPost && r.URL.Path == "/h3c/api/v1/assets":
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{"asset_id": "asset-001", "kind": "image"})
		case r.Method == http.MethodPost && r.URL.Path == "/h3c/api/v1/projects":
			gotIdempotency = r.Header.Get("Idempotency-Key")
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{"project_id": "hcs-proj-1", "revision": 1})
		case r.Method == http.MethodPost && r.URL.Path == "/h3c/api/v1/projects/hcs-proj-1/jobs":
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(map[string]any{"job_id": "job-42", "status": "queued"})
		case r.Method == http.MethodPost && r.URL.Path == "/h3c/api/v1/jobs/job-42/resume":
			_ = json.NewEncoder(w).Encode(map[string]any{"job_id": "job-42", "status": "running"})
		case r.Method == http.MethodGet && r.URL.Path == "/h3c/api/v1/artifacts/art-9/download":
			_, _ = w.Write([]byte("FAKE_LATENT_BYTES"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	client := NewHCSClient(srv.URL)
	ctx := context.Background()

	caps, err := client.Capabilities(ctx)
	if err != nil || caps["hcs_version"] != "2.5.0" {
		t.Fatalf("Capabilities: caps=%v err=%v", caps, err)
	}
	tmp := filepath.Join(t.TempDir(), "ref.png")
	_ = os.WriteFile(tmp, []byte("PNG"), 0o644)
	asset, err := client.UploadAsset(ctx, tmp, "image")
	if err != nil || asset["asset_id"] != "asset-001" {
		t.Fatalf("UploadAsset: %v err=%v", asset, err)
	}
	proj, err := client.CreateProject(ctx, map[string]any{"title": "Monkey's Paw"}, "idem-proj-1")
	if err != nil || proj["project_id"] != "hcs-proj-1" || gotIdempotency != "idem-proj-1" {
		t.Fatalf("CreateProject: %v idem=%q err=%v", proj, gotIdempotency, err)
	}
	job, err := client.CreateJob(ctx, "hcs-proj-1", map[string]any{"kind": "ai_chunk", "exit_mode": "keep_ending"}, "idem-job-1")
	if err != nil || job["job_id"] != "job-42" {
		t.Fatalf("CreateJob: %v err=%v", job, err)
	}
	if _, err := client.ResumeJob(ctx, "job-42"); err != nil {
		t.Fatalf("ResumeJob: %v", err)
	}
	raw, err := client.DownloadArtifact(ctx, "art-9")
	if err != nil || string(raw) != "FAKE_LATENT_BYTES" {
		t.Fatalf("DownloadArtifact: %q err=%v", string(raw), err)
	}

	// Verify continue_to_end exit mode omits suffix anchor node "120", while keep_ending includes it.
	base := RangeEditSpec{
		RenderSpec: RenderSpec{Prompt: "test @chunk", Width: 960, Height: 544, FPS: 24, Steps: 8},
		InSec:      1.0,
		OutSec:     3.0,
		TotalSec:   6.0,
	}
	base.ExitMode = "keep_ending"
	gKeep := BuildRangeEditWorkflowGraph(base, nil, []string{"pre.png"}, []string{"suf.png"}, "", "", "")
	if _, ok := gKeep["120"]; !ok {
		t.Fatalf("expected suffix guide node 120 for exit_mode=keep_ending")
	}
	base.ExitMode = "continue_to_end"
	gCont := BuildRangeEditWorkflowGraph(base, nil, []string{"pre.png"}, []string{"suf.png"}, "", "", "")
	if _, ok := gCont["120"]; ok {
		t.Fatalf("expected NO suffix guide node 120 for exit_mode=continue_to_end")
	}
	if !strings.Contains(strings.Join(seenPaths, ","), "/h3c/api/v1/jobs/job-42/resume") {
		t.Fatalf("missing resume call in %v", seenPaths)
	}
}
