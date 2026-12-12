package bookstudio

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// OvergoProbe summarizes a live Overgo server or overgo-swap proxy.
type OvergoProbe struct {
	Reachable   bool     `json:"reachable"`
	URL         string   `json:"url"`
	SwapProxy   bool     `json:"swap_proxy"`
	ActiveModel string   `json:"active_model,omitempty"`
	Models      []string `json:"models,omitempty"`
	Error       string   `json:"error,omitempty"`
}

// OvergoClient wraps Overgo's native HTTP APIs (/health?swap=, /v1/models, /catalog/models,
// /v1/chat/completions, /v1/images/generations, /v1/audio/speech, /v1/audio/transcriptions,
// /v1/videos/generations, and /artifacts/content?id=).
type OvergoClient struct {
	http *http.Client

	mu           sync.Mutex
	activeModel  string
	aliases      map[string]string
	mediaRecipes map[string]string // key: task+"|"+target -> recipe:sha256:...
}

// NewOvergoClient creates an OvergoClient with generous timeouts for local/Colab GPU inference.
func NewOvergoClient() *OvergoClient {
	return &OvergoClient{
		http:         &http.Client{Timeout: 30 * time.Minute},
		aliases:      map[string]string{},
		mediaRecipes: map[string]string{},
	}
}

// ResolveModel returns the canonical OvergoDB model identifier discovered via /catalog/models
// for human-readable inference model names, or model as-is.
func (c *OvergoClient) ResolveModel(model string) string {
	key := strings.TrimSpace(model)
	c.mu.Lock()
	defer c.mu.Unlock()
	if alias, ok := c.aliases[key]; ok && alias != "" {
		return alias
	}
	return key
}

// ResolveMediaRecipe resolves a human-readable media model name (e.g. "Wan2.1-T2V-1.3B")
// to its verified OvergoDB generation-catalog recipe ID (e.g. "recipe:sha256:...") for
// /v1/videos/generations, /v1/images/generations, or /v1/audio/speech.
// If target is already a recipe ID or no matching capability recipe exists in /catalog/models,
// target is returned unchanged.
func (c *OvergoClient) ResolveMediaRecipe(ctx context.Context, baseURL, apiKey, target, task string) string {
	t := strings.TrimSpace(target)
	if t == "" || strings.HasPrefix(t, "recipe:") {
		return t
	}
	cacheKey := task + "|" + t
	c.mu.Lock()
	if cached, ok := c.mediaRecipes[cacheKey]; ok && cached != "" {
		c.mu.Unlock()
		return cached
	}
	c.mu.Unlock()

	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if recipeID, ok := c.lookupMediaRecipe(ctx, base, apiKey, t, task); ok && recipeID != "" {
		c.mu.Lock()
		c.mediaRecipes[cacheKey] = recipeID
		c.mu.Unlock()
		return recipeID
	}
	return t
}

func authHeaders(req *http.Request, apiKey string) {
	key := strings.TrimSpace(apiKey)
	if key == "" {
		key = strings.TrimSpace(os.Getenv("OVERGO_API_KEY"))
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
}

// Probe checks connectivity, detects overgo-swap proxy capability, and lists available models.
// It probes /health first so an idle overgo-swap proxy (no active child model yet) is detected
// cleanly, then merges registered models from /catalog/models and active models from /v1/models.
func (c *OvergoClient) Probe(ctx context.Context, baseURL, apiKey string) OvergoProbe {
	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if base == "" {
		return OvergoProbe{Error: "overgo_url is empty"}
	}
	probeCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()

	out := OvergoProbe{URL: base}
	seen := map[string]bool{}
	addModel := func(name string) {
		name = strings.TrimSpace(name)
		if name != "" && !seen[name] {
			seen[name] = true
			out.Models = append(out.Models, name)
		}
	}

	// 1. Check /health first (supported by both idle overgo-swap and active overgo-server).
	healthReq, err := http.NewRequestWithContext(probeCtx, http.MethodGet, base+"/health", nil)
	if err != nil {
		out.Error = err.Error()
		return out
	}
	authHeaders(healthReq, apiKey)
	if hResp, err := c.http.Do(healthReq); err == nil {
		if proxyHdr, ok := hResp.Header["X-Overgo-Swap-Proxy"]; ok {
			out.SwapProxy = true
			if len(proxyHdr) > 0 {
				out.ActiveModel = strings.TrimSpace(proxyHdr[0])
			}
		}
		if hResp.StatusCode >= 200 && hResp.StatusCode < 300 {
			out.Reachable = true
			var hBody struct {
				Model string `json:"model"`
			}
			if err := json.NewDecoder(hResp.Body).Decode(&hBody); err == nil && hBody.Model != "" && out.ActiveModel == "" {
				out.ActiveModel = strings.TrimSpace(hBody.Model)
			}
		}
		hResp.Body.Close()
	} else {
		out.Error = err.Error()
		return out
	}

	// 2. Merge registered models from /catalog/models (works even while overgo-swap is idle).
	if catReq, err := http.NewRequestWithContext(probeCtx, http.MethodGet, base+"/catalog/models", nil); err == nil {
		authHeaders(catReq, apiKey)
		if catResp, err := c.http.Do(catReq); err == nil {
			if proxyHdr, ok := catResp.Header["X-Overgo-Swap-Proxy"]; ok {
				out.SwapProxy = true
				if len(proxyHdr) > 0 && out.ActiveModel == "" {
					out.ActiveModel = strings.TrimSpace(proxyHdr[0])
				}
			}
			if catResp.StatusCode == http.StatusOK {
				out.Reachable = true
				var cat struct {
					Models []struct {
						Name  string `json:"name"`
						Model string `json:"model"`
					} `json:"models"`
				}
				if err := json.NewDecoder(catResp.Body).Decode(&cat); err == nil {
					for _, entry := range cat.Models {
						addModel(nonEmpty(entry.Name, entry.Model))
					}
				}
			}
			catResp.Body.Close()
		}
	}

	// 3. Query /v1/models (active child or standalone OpenAI-compatible server).
	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, base+"/v1/models", nil)
	if err == nil {
		authHeaders(req, apiKey)
		if resp, err := c.http.Do(req); err == nil {
			if proxyHdr, ok := resp.Header["X-Overgo-Swap-Proxy"]; ok {
				out.SwapProxy = true
				if len(proxyHdr) > 0 && out.ActiveModel == "" {
					out.ActiveModel = strings.TrimSpace(proxyHdr[0])
				}
			}
			if resp.StatusCode >= 200 && resp.StatusCode < 300 {
				out.Reachable = true
				var v1 struct {
					Data []struct {
						ID string `json:"id"`
					} `json:"data"`
				}
				if err := json.NewDecoder(resp.Body).Decode(&v1); err == nil {
					for _, m := range v1.Data {
						addModel(m.ID)
					}
				}
			} else if !out.Reachable {
				body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
				out.Error = fmt.Sprintf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
			}
			resp.Body.Close()
		} else if !out.Reachable {
			out.Error = err.Error()
		}
	}
	return out
}

// EnsureModel asks overgo-swap to load targetModel via GET /health?swap=<model>
// only when the target differs from the last active model. Returns true if a swap occurred.
func (c *OvergoClient) EnsureModel(ctx context.Context, baseURL, apiKey, targetModel string) (bool, error) {
	target := strings.TrimSpace(targetModel)
	if target == "" {
		return false, nil
	}
	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")

	// Media generation-catalog recipes (e.g. Wan2.1 video-gen) are served by the running
	// overgo-server child via BindGenerationCatalog and must NOT trigger an inference child swap
	// (which would fail trying to open a safetensors VAE as a GGUF LLM).
	if strings.HasPrefix(target, "recipe:") {
		return false, nil
	}
	if _, isMediaOnly := c.lookupMediaOnlyCapability(ctx, base, apiKey, target); isMediaOnly {
		return false, nil
	}

	effective := c.ResolveModel(target)
	c.mu.Lock()
	already := c.activeModel == effective || c.activeModel == target
	c.mu.Unlock()
	if already {
		return false, nil
	}

	doSwap := func(swapName string) (int, string, error) {
		swapURL := base + "/health?swap=" + url.QueryEscape(swapName)
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, swapURL, nil)
		if err != nil {
			return 0, "", err
		}
		authHeaders(req, apiKey)
		resp, err := c.http.Do(req)
		if err != nil {
			return 0, "", fmt.Errorf("overgo-swap %q: %w", swapName, err)
		}
		defer resp.Body.Close()
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return resp.StatusCode, strings.TrimSpace(string(body)), nil
	}

	status, body, err := doSwap(effective)
	if err != nil {
		return false, err
	}
	if status == http.StatusUnprocessableEntity || status == http.StatusNotFound || status == http.StatusBadRequest {
		if resolved := c.resolveFromCatalog(ctx, base, apiKey, target); resolved != "" && resolved != effective {
			if st2, body2, err2 := doSwap(resolved); err2 == nil && st2 < 300 {
				c.mu.Lock()
				c.aliases[target] = resolved
				c.activeModel = resolved
				c.mu.Unlock()
				return true, nil
			} else if err2 == nil {
				status, body = st2, body2
			}
		}
	}
	if status >= 300 {
		// If hitting direct overgo-server (no swap proxy), 404/405 on /health?swap is non-fatal
		// as long as the caller still sends "model" in the endpoint request body.
		if status == http.StatusNotFound || status == http.StatusMethodNotAllowed {
			return false, nil
		}
		return false, fmt.Errorf("overgo-swap %q HTTP %d: %s", effective, status, body)
	}

	c.mu.Lock()
	c.activeModel = effective
	c.mu.Unlock()
	return true, nil
}

type overgoCatalogModel struct {
	Name         string `json:"name"`
	Model        string `json:"model"`
	Location     string `json:"location"`
	Verification string `json:"verification"`
	Capabilities []struct {
		Task   string `json:"task"`
		Recipe string `json:"recipe"`
		Tier   string `json:"tier"`
	} `json:"capabilities"`
}

func (c *OvergoClient) fetchCatalog(ctx context.Context, base, apiKey string) []overgoCatalogModel {
	if base == "" {
		return nil
	}
	reqCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, base+"/catalog/models", nil)
	if err != nil {
		return nil
	}
	authHeaders(req, apiKey)
	resp, err := c.http.Do(req)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil
	}
	var cat struct {
		Models []overgoCatalogModel `json:"models"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&cat); err != nil {
		return nil
	}
	return cat.Models
}

func matchCatalogRank(m overgoCatalogModel, target string) int {
	needle := strings.ToLower(strings.TrimSpace(target))
	if needle == "" {
		return -1
	}
	locLower := strings.ToLower(filepath.ToSlash(m.Location))
	rank := -1
	switch {
	case strings.EqualFold(m.Model, target) || strings.EqualFold(m.Name, target):
		rank = 10
	case locLower != "" && strings.EqualFold(filepath.Base(locLower), needle):
		rank = 8
	case locLower != "" && strings.Contains(locLower, "/"+needle+"/"):
		rank = 7
	case locLower != "" && strings.Contains(locLower, needle):
		rank = 5
	}
	if rank >= 0 && strings.EqualFold(m.Verification, "verified") {
		rank += 2
	}
	return rank
}

func (c *OvergoClient) lookupMediaRecipe(ctx context.Context, base, apiKey, target, task string) (string, bool) {
	models := c.fetchCatalog(ctx, base, apiKey)
	bestRecipe := ""
	bestRank := -1
	for _, m := range models {
		rank := matchCatalogRank(m, target)
		if rank < 0 {
			continue
		}
		for _, cap := range m.Capabilities {
			if cap.Recipe == "" {
				continue
			}
			if task != "" && !strings.EqualFold(cap.Task, task) {
				continue
			}
			r := rank
			if strings.EqualFold(cap.Tier, "verified") {
				r += 3
			}
			if r > bestRank {
				bestRank = r
				bestRecipe = cap.Recipe
			}
		}
	}
	return bestRecipe, bestRecipe != ""
}

func (c *OvergoClient) lookupMediaOnlyCapability(ctx context.Context, base, apiKey, target string) (string, bool) {
	models := c.fetchCatalog(ctx, base, apiKey)
	bestRank := -1
	var best overgoCatalogModel
	for _, m := range models {
		rank := matchCatalogRank(m, target)
		if rank > bestRank {
			bestRank = rank
			best = m
		}
	}
	if bestRank < 0 || len(best.Capabilities) == 0 {
		return "", false
	}
	mediaRecipe := ""
	for _, cap := range best.Capabilities {
		if strings.EqualFold(cap.Task, "inference") {
			return "", false
		}
		if cap.Recipe != "" && mediaRecipe == "" {
			mediaRecipe = cap.Recipe
		}
	}
	if mediaRecipe != "" {
		return mediaRecipe, true
	}
	return "", false
}

func (c *OvergoClient) resolveFromCatalog(ctx context.Context, base, apiKey, target string) string {
	models := c.fetchCatalog(ctx, base, apiKey)
	best := ""
	bestRank := -1
	for _, m := range models {
		id := nonEmpty(m.Model, m.Name)
		if id == "" {
			continue
		}
		rank := matchCatalogRank(m, target)
		if rank > bestRank {
			bestRank = rank
			best = id
		}
	}
	return best
}

// PostJSON sends a JSON POST request and returns raw response bytes plus Content-Type.
func (c *OvergoClient) PostJSON(ctx context.Context, endpoint, apiKey string, payload any) ([]byte, string, error) {
	rawReq, err := json.Marshal(payload)
	if err != nil {
		return nil, "", err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(rawReq))
	if err != nil {
		return nil, "", err
	}
	req.Header.Set("Content-Type", "application/json")
	authHeaders(req, apiKey)
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, "", err
	}
	if resp.StatusCode >= 300 {
		return nil, "", fmt.Errorf("HTTP %d from %s: %s", resp.StatusCode, endpoint, truncateText(string(out), 280))
	}
	return out, resp.Header.Get("Content-Type"), nil
}

// DownloadArtifact fetches a committed Overgo artifact URL (e.g. /artifacts/content?id=...).
func (c *OvergoClient) DownloadArtifact(ctx context.Context, baseURL, apiKey, artifactURL string) ([]byte, string, error) {
	full := artifactURL
	if strings.HasPrefix(artifactURL, "/") {
		full = strings.TrimRight(baseURL, "/") + artifactURL
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, full, nil)
	if err != nil {
		return nil, "", err
	}
	authHeaders(req, apiKey)
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, "", err
	}
	if resp.StatusCode >= 300 {
		return nil, "", fmt.Errorf("download artifact %s HTTP %d: %s", full, resp.StatusCode, truncateText(string(data), 200))
	}
	return data, resp.Header.Get("Content-Type"), nil
}

// TranscribeWAV sends a WAV file to Overgo's POST /v1/audio/transcriptions and returns transcript text.
func (c *OvergoClient) TranscribeWAV(ctx context.Context, baseURL, apiKey, model, wavPath string) (string, error) {
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	if model != "" {
		_ = mw.WriteField("model", model)
	}
	fw, err := mw.CreateFormFile("file", filepath.Base(wavPath))
	if err != nil {
		return "", err
	}
	raw, err := os.ReadFile(wavPath)
	if err != nil {
		return "", err
	}
	if _, err := fw.Write(raw); err != nil {
		return "", err
	}
	if err := mw.Close(); err != nil {
		return "", err
	}

	endpoint := strings.TrimRight(baseURL, "/") + "/v1/audio/transcriptions"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, &body)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	authHeaders(req, apiKey)
	resp, err := c.http.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode >= 300 {
		return "", fmt.Errorf("transcribe HTTP %d: %s", resp.StatusCode, truncateText(string(out), 200))
	}
	var parsed struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(out, &parsed); err != nil {
		return strings.TrimSpace(string(out)), nil
	}
	return strings.TrimSpace(parsed.Text), nil
}

// EncodeImageDataURI reads a local PNG/JPEG/GIF/WEBP image and returns an RFC 2397 data URI
// for OpenAI/Overgo multimodal /v1/chat/completions vision calls.
func EncodeImageDataURI(path string) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	mimeType := "image/png"
	switch strings.ToLower(filepath.Ext(path)) {
	case ".jpg", ".jpeg":
		mimeType = "image/jpeg"
	case ".webp":
		mimeType = "image/webp"
	case ".gif":
		mimeType = "image/gif"
	case ".svg":
		mimeType = "image/svg+xml"
	}
	return fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(raw)), nil
}
