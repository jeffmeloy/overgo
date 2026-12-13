package h3

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// HCSClient is a clean-room Go HTTP client for H3 Continuity Studio's versioned
// /h3c/api/v1 worker API (pinned to v2.5.0). BookStudio owns all canonical project
// records locally; HCS holds only disposable remote execution state.
type HCSClient struct {
	BaseURL    string
	HTTPClient *http.Client
}

// NewHCSClient constructs a client targeting a ComfyUI host running H3 Continuity Studio.
func NewHCSClient(baseURL string) *HCSClient {
	return &HCSClient{
		BaseURL:    strings.TrimRight(strings.TrimSpace(baseURL), "/"),
		HTTPClient: &http.Client{Timeout: 120 * time.Second},
	}
}

func (c *HCSClient) apiURL(path string) string {
	return c.BaseURL + "/h3c/api/v1" + path
}

func (c *HCSClient) client() *http.Client {
	if c.HTTPClient != nil {
		return c.HTTPClient
	}
	return http.DefaultClient
}

// Capabilities queries GET /h3c/api/v1/capabilities to verify HCS worker availability and version.
func (c *HCSClient) Capabilities(ctx context.Context) (map[string]any, error) {
	return c.doJSON(ctx, http.MethodGet, "/capabilities", nil, "")
}

// UploadAsset uploads a local image, video, audio, or .safetensors latent file to
// POST /h3c/api/v1/assets with SHA-256 verification.
func (c *HCSClient) UploadAsset(ctx context.Context, localPath, kind string) (map[string]any, error) {
	data, err := os.ReadFile(localPath)
	if err != nil {
		return nil, fmt.Errorf("read asset %s: %w", localPath, err)
	}
	sum := sha256.Sum256(data)
	expectedHex := hex.EncodeToString(sum[:])

	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	fw, err := mw.CreateFormFile("file", filepath.Base(localPath))
	if err != nil {
		return nil, err
	}
	if _, err := fw.Write(data); err != nil {
		return nil, err
	}
	if strings.TrimSpace(kind) != "" {
		_ = mw.WriteField("kind", kind)
	}
	_ = mw.WriteField("expected_sha256", expectedHex)
	if err := mw.Close(); err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.apiURL("/assets"), &body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	return c.decodeResponse(req)
}

// CreateProject creates a disposable remote HCS project with an idempotency key.
func (c *HCSClient) CreateProject(ctx context.Context, payload map[string]any, idempotencyKey string) (map[string]any, error) {
	return c.doJSON(ctx, http.MethodPost, "/projects", payload, idempotencyKey)
}

// GetProject reads a remote HCS project record including its current revision.
func (c *HCSClient) GetProject(ctx context.Context, projectID string) (map[string]any, error) {
	return c.doJSON(ctx, http.MethodGet, "/projects/"+url.PathEscape(projectID), nil, "")
}

// UpdateProject updates a remote HCS project using optimistic concurrency (expected_revision in payload).
func (c *HCSClient) UpdateProject(ctx context.Context, projectID string, payload map[string]any) (map[string]any, error) {
	return c.doJSON(ctx, http.MethodPut, "/projects/"+url.PathEscape(projectID), payload, "")
}

// PlanProject asks HCS to validate and compute execution windows (17-frame grid, latents, staleness)
// without yet queuing a GPU job.
func (c *HCSClient) PlanProject(ctx context.Context, projectID string, payload map[string]any) (map[string]any, error) {
	return c.doJSON(ctx, http.MethodPost, "/projects/"+url.PathEscape(projectID)+"/plan", payload, "")
}

// CreateJob queues an idempotent render, ai_chunk/keyframe_chunk range patch, bridge, or audio patch job.
func (c *HCSClient) CreateJob(ctx context.Context, projectID string, payload map[string]any, idempotencyKey string) (map[string]any, error) {
	return c.doJSON(ctx, http.MethodPost, "/projects/"+url.PathEscape(projectID)+"/jobs", payload, idempotencyKey)
}

// GetJob reads current status, progress, and produced artifact IDs for an HCS job.
func (c *HCSClient) GetJob(ctx context.Context, jobID string) (map[string]any, error) {
	return c.doJSON(ctx, http.MethodGet, "/jobs/"+url.PathEscape(jobID), nil, "")
}

// ResumeJob resumes an interrupted or disconnected HCS job after a Colab reconnect.
func (c *HCSClient) ResumeJob(ctx context.Context, jobID string) (map[string]any, error) {
	return c.doJSON(ctx, http.MethodPost, "/jobs/"+url.PathEscape(jobID)+"/resume", nil, "")
}

// CancelJob cancels a queued or running HCS job cleanly.
func (c *HCSClient) CancelJob(ctx context.Context, jobID string) (map[string]any, error) {
	return c.doJSON(ctx, http.MethodPost, "/jobs/"+url.PathEscape(jobID)+"/cancel", nil, "")
}

// AbandonJob marks a lost remote job abandoned so a fresh attempt can proceed cleanly.
func (c *HCSClient) AbandonJob(ctx context.Context, jobID, reason string) (map[string]any, error) {
	return c.doJSON(ctx, http.MethodPost, "/jobs/"+url.PathEscape(jobID)+"/abandon", map[string]any{"reason": reason}, "")
}

// ListTakes lists saved takes for a project (optionally filtered by box/clip ID).
func (c *HCSClient) ListTakes(ctx context.Context, projectID, box string) (map[string]any, error) {
	p := "/projects/" + url.PathEscape(projectID) + "/takes"
	if strings.TrimSpace(box) != "" {
		p += "?box=" + url.QueryEscape(box)
	}
	return c.doJSON(ctx, http.MethodGet, p, nil, "")
}

// UseTake switches the active take on a clip box in HCS.
func (c *HCSClient) UseTake(ctx context.Context, projectID string, payload map[string]any) (map[string]any, error) {
	return c.doJSON(ctx, http.MethodPost, "/projects/"+url.PathEscape(projectID)+"/takes/use", payload, "")
}

// DownloadArtifact downloads a produced MP4, PNG, WAV, or .safetensors latent artifact
// into BookStudio's local project storage so Colab state stays 100% disposable.
func (c *HCSClient) DownloadArtifact(ctx context.Context, artifactID string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.apiURL("/artifacts/"+url.PathEscape(artifactID)+"/download"), nil)
	if err != nil {
		return nil, err
	}
	resp, err := c.client().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("hcs download artifact %s: HTTP %d (%s)", artifactID, resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	return raw, nil
}

func (c *HCSClient) doJSON(ctx context.Context, method, path string, payload map[string]any, idempotencyKey string) (map[string]any, error) {
	var body io.Reader
	if payload != nil {
		b, err := json.Marshal(payload)
		if err != nil {
			return nil, err
		}
		body = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.apiURL(path), body)
	if err != nil {
		return nil, err
	}
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if strings.TrimSpace(idempotencyKey) != "" {
		req.Header.Set("Idempotency-Key", strings.TrimSpace(idempotencyKey))
	}
	return c.decodeResponse(req)
}

func (c *HCSClient) decodeResponse(req *http.Request) (map[string]any, error) {
	resp, err := c.client().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	var out map[string]any
	_ = json.Unmarshal(raw, &out)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return out, fmt.Errorf("hcs %s %s: HTTP %d (%s)", req.Method, req.URL.Path, resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	return out, nil
}
