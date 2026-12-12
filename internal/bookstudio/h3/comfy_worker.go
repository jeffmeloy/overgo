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

// BuildWorkflowGraph builds a real ComfyUI API graph using ComfyUI's native
// MiniMaxH3ReferenceToVideo + SamplerCustomAdvanced + VAEDecode + VAEDecodeAudio +
// CreateVideo + SaveVideo nodes (plus chained LoRA loaders for Pika H3 Flex 6-step LCM
// and up to 3 curated film LoRAs).
func BuildWorkflowGraph(spec RenderSpec, uploadedRefs []string) map[string]any {
	unet := spec.UNETFile
	if unet == "" {
		if spec.Graph == "fl2va" {
			unet = "minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
		} else {
			unet = "minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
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
	fps := spec.FPS
	if fps <= 0 {
		fps = 24
	}
	width := spec.Width
	if width <= 0 {
		width = 832
	}
	width = ((width + 16) / 32) * 32
	if width < 32 {
		width = 32
	}
	height := spec.Height
	if height <= 0 {
		height = 480
	}
	height = ((height + 16) / 32) * 32
	if height < 32 {
		height = 32
	}
	// MiniMax H3 temporal VAE requires length == 17*k + 5 (e.g. 5, 22, 39, 56, 73, 90, 107, 124).
	length := spec.Frames
	if length < 5 {
		length = 56
	}
	length = length + (5-(length%17)+17)%17

	sampler := "res_multistep"
	steps := spec.Steps
	if steps <= 0 {
		steps = 20
	}
	if spec.UseSpeedLoRA {
		sampler = "lcm"
		if spec.Steps <= 0 || spec.Steps > 12 {
			steps = 6
		}
	}

	graph := map[string]any{
		"1": map[string]any{
			"class_type": "UNETLoader",
			"inputs":     map[string]any{"unet_name": unet, "weight_dtype": "default"},
		},
		"2": map[string]any{
			"class_type": "CLIPLoader",
			"inputs":     map[string]any{"clip_name": enc, "type": "minimax", "device": "default"},
		},
		"3": map[string]any{
			"class_type": "VAELoader",
			"inputs":     map[string]any{"vae_name": vvae},
		},
		"4": map[string]any{
			"class_type": "VAELoader",
			"inputs":     map[string]any{"vae_name": avae},
		},
		// Chunk H3 MLP activations on 12-24 GB GPUs via ComfyUI-MiniMaxH3-LowVRAM.
		"5": map[string]any{
			"class_type": "MiniMaxH3LowVRAM",
			"inputs": map[string]any{
				"model":               []any{"1", 0},
				"enabled":             true,
				"memory_profile":      "low_vram",
				"custom_chunk_tokens": 8192,
				"block_prefetch":      "keep",
				"verbose":             true,
			},
		},
	}

	// Chain LoRAs (optional Pika H3 Flex 6-step LCM + up to 3 curated LoRAs) onto model output.
	modelRef := []any{"5", 0}
	nextID := 10
	loras := make([]LoRANodeSpec, 0, len(spec.LoRAs)+1)
	if spec.UseSpeedLoRA {
		speedFile := "pika_h3_flex_ref2va_v1_bf16.safetensors"
		if spec.Graph == "fl2va" {
			speedFile = "pika_h3_flex_fl2va_v1_bf16.safetensors"
		}
		loras = append(loras, LoRANodeSpec{File: speedFile, Strength: 1.0})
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

	// Apply MiniMax H3 video/audio dual sigma shift (12.0 video / 3.0 audio).
	graph["45"] = map[string]any{
		"class_type": "MiniMaxH3SigmaShift",
		"inputs": map[string]any{
			"model":       modelRef,
			"shift_video": 12.0,
			"shift_audio": 3.0,
		},
	}
	modelRef = []any{"45", 0}

	// Upload & wire up to 9 reference images in exact <Picture 1..N> order into MiniMaxH3ReferenceToVideo.
	condInputs := map[string]any{
		"clip":           []any{"2", 0},
		"vae":            []any{"3", 0},
		"audio_vae":      []any{"4", 0},
		"prompt":         spec.Prompt,
		"width":          width,
		"height":         height,
		"length":         length,
		"ref_image_size": "match",
	}
	for i, name := range uploadedRefs {
		if i >= 9 {
			break
		}
		id := fmt.Sprintf("%d", nextID)
		nextID++
		graph[id] = map[string]any{
			"class_type": "LoadImage",
			"inputs":     map[string]any{"image": name},
		}
		condInputs[fmt.Sprintf("ref_images.ref_image_%d", i)] = []any{id, 0}
	}
	graph["50"] = map[string]any{
		"class_type": "MiniMaxH3ReferenceToVideo",
		"inputs":     condInputs,
	}

	graph["55"] = map[string]any{
		"class_type": "RandomNoise",
		"inputs":     map[string]any{"noise_seed": spec.Seed},
	}
	graph["56"] = map[string]any{
		"class_type": "BasicGuider",
		"inputs": map[string]any{
			"model":        modelRef,
			"conditioning": []any{"50", 0},
		},
	}
	graph["57"] = map[string]any{
		"class_type": "KSamplerSelect",
		"inputs":     map[string]any{"sampler_name": sampler},
	}
	graph["58"] = map[string]any{
		"class_type": "BasicScheduler",
		"inputs": map[string]any{
			"model":     modelRef,
			"scheduler": "simple",
			"steps":     steps,
			"denoise":   1.0,
		},
	}
	graph["60"] = map[string]any{
		"class_type": "SamplerCustomAdvanced",
		"inputs": map[string]any{
			"noise":        []any{"55", 0},
			"guider":       []any{"56", 0},
			"sampler":      []any{"57", 0},
			"sigmas":       []any{"58", 0},
			"latent_image": []any{"50", 1},
		},
	}
	// Separate H3's nested AV latent pair into [0]=video_latent and [1]=audio_latent.
	graph["62"] = map[string]any{
		"class_type": "LTXVSeparateAVLatent",
		"inputs": map[string]any{
			"av_latent": []any{"60", 0},
		},
	}
	graph["65"] = map[string]any{
		"class_type": "VAEDecode",
		"inputs": map[string]any{
			"samples": []any{"62", 0},
			"vae":     []any{"3", 0},
		},
	}
	graph["66"] = map[string]any{
		"class_type": "VAEDecodeAudio",
		"inputs": map[string]any{
			"samples": []any{"62", 1},
			"vae":     []any{"4", 0},
		},
	}
	graph["68"] = map[string]any{
		"class_type": "CreateVideo",
		"inputs": map[string]any{
			"images": []any{"65", 0},
			"audio":  []any{"66", 0},
			"fps":    float64(fps),
		},
	}
	graph["70"] = map[string]any{
		"class_type": "SaveVideo",
		"inputs": map[string]any{
			"video":           []any{"68", 0},
			"filename_prefix": "bookstudio_h3",
			"format":          "mp4",
			"codec":           "h264",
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

// FreeMemory asks ComfyUI to unload cached models and reclaim GPU VRAM.
func (w *ComfyWorker) FreeMemory(ctx context.Context) error {
	if w.BaseURL == "" {
		return nil
	}
	body := bytes.NewReader([]byte(`{"unload_models":true,"free_memory":true}`))
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, w.BaseURL+"/free", body)
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := w.Client.Do(req)
	if err != nil {
		return err
	}
	resp.Body.Close()
	return nil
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
	type fileRef struct {
		Filename  string `json:"filename"`
		Subfolder string `json:"subfolder"`
		Type      string `json:"type"`
	}
	var hist map[string]struct {
		Status struct {
			StatusStr string `json:"status_str"`
			Messages  []any  `json:"messages"`
		} `json:"status"`
		Outputs map[string]struct {
			Videos []fileRef `json:"videos"`
			Gifs   []fileRef `json:"gifs"`
			Images []fileRef `json:"images"`
		} `json:"outputs"`
	}
	if err := json.Unmarshal(raw, &hist); err != nil {
		return "", "", "", false, nil
	}
	entry, ok := hist[promptID]
	if !ok {
		return "", "", "", false, nil
	}
	if strings.EqualFold(entry.Status.StatusStr, "error") {
		return "", "", "", false, fmt.Errorf("comfy execution error for %s: %v", promptID, entry.Status.Messages)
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
		// Newer ComfyUI SaveVideo nodes emit MP4 files under outputs[node].images.
		if len(node.Images) > 0 {
			v := node.Images[0]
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
