package h3

import (
	"bytes"
	"context"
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

// LoRANodeSpec describes one LoRA in an H3 workflow chain.
type LoRANodeSpec struct {
	File     string  `json:"file"`
	Strength float64 `json:"strength"`
}

// RenderSpec specifies one MiniMax H3 shot submitted to a ComfyUI H3 worker.
type RenderSpec struct {
	Graph          string         // "fl2va" or "ref2va"
	UNETFile       string         // e.g. minimax_h3_ref2va_pruned_int8_convrot.safetensors
	EncoderFile    string         // e.g. qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
	VisualVAEFile  string         // e.g. minimax_h3_video_vae_fp16.safetensors
	AudioVAEFile   string         // e.g. minimax_h3_audio_vae_fp32.safetensors
	Prompt         string
	Width          int
	Height         int
	Frames         int
	FPS            int
	Steps          int
	Seed           int64
	UseSpeedLoRA   bool
	LoRAs          []LoRANodeSpec
	RefImagePaths  []string // local PNG/JPG character/location sheets uploaded via /upload/image
	ParentTailFile string
}

// ComfyWorker bridges BookStudio to an isolated ComfyUI + MiniMax H3 worker
// (e.g. running on Colab L4/H100 at http://127.0.0.1:8188) over pure HTTP.
type ComfyWorker struct {
	BaseURL string
	Client  *http.Client
}

// NewComfyWorker creates a ComfyWorker pointing at baseURL (e.g. http://127.0.0.1:8188).
func NewComfyWorker(baseURL string) *ComfyWorker {
	return &ComfyWorker{
		BaseURL: strings.TrimRight(strings.TrimSpace(baseURL), "/"),
		Client:  &http.Client{Timeout: 30 * time.Minute},
	}
}

// Ping checks whether the ComfyUI H3 worker is reachable.
func (w *ComfyWorker) Ping(ctx context.Context) bool {
	if w.BaseURL == "" {
		return false
	}
	c, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(c, http.MethodGet, w.BaseURL+"/system_stats", nil)
	if err != nil {
		return false
	}
	resp, err := w.Client.Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

// UploadImage uploads one local character/location reference image to ComfyUI's /upload/image
// and returns the remote filename registered in ComfyUI's input folder.
func (w *ComfyWorker) UploadImage(ctx context.Context, localPath string) (string, error) {
	raw, err := os.ReadFile(localPath)
	if err != nil {
		return "", err
	}
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	fw, err := mw.CreateFormFile("image", filepath.Base(localPath))
	if err != nil {
		return "", err
	}
	if _, err := fw.Write(raw); err != nil {
		return "", err
	}
	_ = mw.WriteField("overwrite", "true")
	if err := mw.Close(); err != nil {
		return "", err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, w.BaseURL+"/upload/image", &body)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	resp, err := w.Client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode >= 300 {
		return "", fmt.Errorf("comfy upload HTTP %d: %s", resp.StatusCode, string(out))
	}
	var parsed struct {
		Name string `json:"name"`
	}
	if err := json.Unmarshal(out, &parsed); err != nil || parsed.Name == "" {
		return filepath.Base(localPath), nil
	}
	return parsed.Name, nil
}

// BuildWorkflowGraph builds a clean, deterministic ComfyUI API graph for MiniMax H3
// with chained LoRA loaders (including optional Pika H3 Flex 6-step LCM), reference images,
// and AV decode/save.
func BuildWorkflowGraph(spec RenderSpec, uploadedRefs []string) map[string]any {
	unet := spec.UNETFile
	if unet == "" {
		if spec.Graph == "fl2va" {
			unet = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
		} else {
			unet = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
		}
	}
	enc := spec.EncoderFile
	if enc == "" {
		enc = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
	}
	vvae := spec.VisualVAEFile
	if vvae == "" {
		vvae = "minimax_h3_video_vae_fp16.safetensors"
	}
	avae := spec.AudioVAEFile
	if avae == "" {
		avae = "minimax_h3_audio_vae_fp32.safetensors"
	}
	sampler := "euler"
	steps := spec.Steps
	if steps <= 0 {
		steps = 24
	}
	if spec.UseSpeedLoRA {
		sampler = "lcm"
		steps = 6
	}

	graph := map[string]any{
		"1": map[string]any{
			"class_type": "UNETLoader",
			"inputs":     map[string]any{"unet_name": unet, "weight_dtype": "default"},
		},
		"2": map[string]any{
			"class_type": "CLIPLoader",
			"inputs":     map[string]any{"clip_name": enc, "type": "minimax_h3"},
		},
		"3": map[string]any{
			"class_type": "VAELoader",
			"inputs":     map[string]any{"vae_name": vvae},
		},
		"4": map[string]any{
			"class_type": "VAELoader",
			"inputs":     map[string]any{"vae_name": avae},
		},
	}

	// Chain LoRAs (optional Pika H3 Flex + up to 3 curated LoRAs) onto model output.
	modelRef := []any{"1", 0}
	nextID := 10
	loras := make([]LoRANodeSpec, 0, len(spec.LoRAs)+1)
	if spec.UseSpeedLoRA {
		loras = append(loras, LoRANodeSpec{File: "pika_h3_flex_lcm_lora.safetensors", Strength: 1.0})
	}
	loras = append(loras, spec.LoRAs...)
	for _, lr := range loras {
		id := fmt.Sprintf("%d", nextID)
		nextID++
		graph[id] = map[string]any{
			"class_type": "LoraLoaderModelOnly",
			"inputs": map[string]any{
				"model":          modelRef,
				"lora_name":      lr.File,
				"strength_model": lr.Strength,
			},
		}
		modelRef = []any{id, 0}
	}

	// Reference images for Ref2VA / FL2VA conditioning.
	refNodeIDs := make([][]any, 0, len(uploadedRefs))
	for _, name := range uploadedRefs {
		id := fmt.Sprintf("%d", nextID)
		nextID++
		graph[id] = map[string]any{
			"class_type": "LoadImage",
			"inputs":     map[string]any{"image": name},
		}
		refNodeIDs = append(refNodeIDs, []any{id, 0})
	}

	condInputs := map[string]any{
		"clip":   []any{"2", 0},
		"prompt": spec.Prompt,
	}
	for i, ref := range refNodeIDs {
		condInputs[fmt.Sprintf("image_%d", i+1)] = ref
	}
	graph["50"] = map[string]any{
		"class_type": "MiniMaxH3Conditioning",
		"inputs":     condInputs,
	}

	sampleInputs := map[string]any{
		"model":        modelRef,
		"conditioning": []any{"50", 0},
		"width":        spec.Width,
		"height":       spec.Height,
		"frames":       spec.Frames,
		"fps":          spec.FPS,
		"steps":        steps,
		"sampler_name": sampler,
		"seed":         spec.Seed,
	}
	if spec.ParentTailFile != "" {
		sampleInputs["tail_state"] = spec.ParentTailFile
	}
	graph["60"] = map[string]any{
		"class_type": "MiniMaxH3AVSampler",
		"inputs":     sampleInputs,
	}
	graph["70"] = map[string]any{
		"class_type": "MiniMaxH3AVDecodeSave",
		"inputs": map[string]any{
			"video_latent":    []any{"60", 0},
			"audio_latent":    []any{"60", 1},
			"video_vae":       []any{"3", 0},
			"audio_vae":       []any{"4", 0},
			"fps":             spec.FPS,
			"filename_prefix": "bookstudio_h3",
		},
	}
	return graph
}

// Render uploads any local reference images, queues the H3 workflow graph on ComfyUI,
// polls /history/{prompt_id} until finished, and downloads the resulting MP4 bytes.
func (w *ComfyWorker) Render(ctx context.Context, spec RenderSpec) ([]byte, error) {
	if w.BaseURL == "" {
		return nil, fmt.Errorf("comfy worker URL is empty")
	}
	var uploaded []string
	for _, p := range spec.RefImagePaths {
		if strings.HasSuffix(strings.ToLower(p), ".svg") {
			continue
		}
		if _, err := os.Stat(p); err != nil {
			continue
		}
		name, err := w.UploadImage(ctx, p)
		if err != nil {
			return nil, fmt.Errorf("upload reference %s: %w", p, err)
		}
		uploaded = append(uploaded, name)
	}

	graph := BuildWorkflowGraph(spec, uploaded)
	payload, err := json.Marshal(map[string]any{"prompt": graph})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, w.BaseURL+"/prompt", bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := w.Client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("comfy /prompt: %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 300 {
		return nil, fmt.Errorf("comfy /prompt HTTP %d: %s", resp.StatusCode, string(raw))
	}
	var queued struct {
		PromptID string `json:"prompt_id"`
	}
	if err := json.Unmarshal(raw, &queued); err != nil || queued.PromptID == "" {
		return nil, fmt.Errorf("comfy /prompt returned no prompt_id: %s", string(raw))
	}

	// Poll /history/{prompt_id} until outputs appear.
	ticker := time.NewTicker(150 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-ticker.C:
			filename, subfolder, mediaType, ready, err := w.pollHistory(ctx, queued.PromptID)
			if err != nil {
				return nil, err
			}
			if ready {
				return w.downloadView(ctx, filename, subfolder, mediaType)
			}
		}
	}
}

func (w *ComfyWorker) pollHistory(ctx context.Context, promptID string) (filename, subfolder, mediaType string, ready bool, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, w.BaseURL+"/history/"+url.PathEscape(promptID), nil)
	if err != nil {
		return "", "", "", false, err
	}
	resp, err := w.Client.Do(req)
	if err != nil {
		return "", "", "", false, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", "", "", false, err
	}
	var hist map[string]struct {
		Outputs map[string]struct {
			Videos []struct {
				Filename  string `json:"filename"`
				Subfolder string `json:"subfolder"`
				Type      string `json:"type"`
			} `json:"videos"`
			Gifs []struct {
				Filename  string `json:"filename"`
				Subfolder string `json:"subfolder"`
				Type      string `json:"type"`
			} `json:"gifs"`
		} `json:"outputs"`
	}
	if err := json.Unmarshal(raw, &hist); err != nil {
		return "", "", "", false, nil
	}
	entry, ok := hist[promptID]
	if !ok {
		return "", "", "", false, nil
	}
	for _, node := range entry.Outputs {
		if len(node.Videos) > 0 {
			v := node.Videos[0]
			return v.Filename, v.Subfolder, v.Type, true, nil
		}
		if len(node.Gifs) > 0 {
			v := node.Gifs[0]
			return v.Filename, v.Subfolder, v.Type, true, nil
		}
	}
	return "", "", "", false, nil
}

func (w *ComfyWorker) downloadView(ctx context.Context, filename, subfolder, mediaType string) ([]byte, error) {
	q := url.Values{}
	q.Set("filename", filename)
	if subfolder != "" {
		q.Set("subfolder", subfolder)
	}
	if mediaType != "" {
		q.Set("type", mediaType)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, w.BaseURL+"/view?"+q.Encode(), nil)
	if err != nil {
		return nil, err
	}
	resp, err := w.Client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		return nil, fmt.Errorf("comfy /view HTTP %d", resp.StatusCode)
	}
	return io.ReadAll(resp.Body)
}
