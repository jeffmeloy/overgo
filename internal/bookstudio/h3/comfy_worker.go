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
	"runtime"
	"strings"
	"time"
)

// LoRANodeSpec describes one LoRA in an H3 workflow chain.
type LoRANodeSpec struct {
	File     string  `json:"file"`
	Strength float64 `json:"strength"`
}

// ImageSpec specifies one dedicated MiniMax-H3-Image studio asset (character portrait,
// dual-view empty room, or prop sheet) rendered via ComfyUI's MiniMaxH3ImageConditioning.
type ImageSpec struct {
	UNETFile      string // default: minimax_h3_image_pruned_int8_convrot.safetensors
	EncoderFile   string // default: qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
	ImageVAEFile  string // default: minimax_h3_image_vae_fp16.safetensors
	Prompt        string
	Width         int // default: 1344 (multiple of 32)
	Height        int // default: 768 (multiple of 32)
	Steps         int // default: 8 (euler + simple)
	Seed          int64
	RefImagePaths []string // optional <Picture 1..N> references (e.g., face portrait for full-body, View A for reverse room)
}

// RenderSpec specifies one MiniMax H3 shot submitted to a ComfyUI H3 worker.
type RenderSpec struct {
	Graph                  string // "fl2va" or "ref2va"
	UNETFile               string // default: minimax_h3_ref2va_pruned_int8_convrot.safetensors
	EncoderFile            string // default: qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
	VisualVAEFile          string // default: minimax_h3_video_vae_fp16.safetensors
	AudioVAEFile           string // default: minimax_h3_audio_vae_fp32.safetensors
	Prompt                 string
	Width                  int // default: 960 (multiple of 32; 16:9 sweet spot for Pass 1)
	Height                 int // default: 544 (multiple of 32)
	Frames                 int // snapped to 17*k + 5
	FPS                    int
	Steps                  int // default: 8 with Turbo-8 (er_sde+beta) or 20 native (res_multistep+simple)
	Seed                   int64
	UseSpeedLoRA           bool    // true = Turbo-8 v1.1 768p (er_sde+beta, 8 steps); false = native 20-step res_multistep+simple
	SpeedLoRAFile          string  // optional override; default minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors
	SamplerName            string  // optional override
	SchedulerName          string  // optional override
	ShiftVideo             float64 // optional override (>0 enables MiniMaxH3SigmaShift)
	ShiftAudio             float64 // optional override
	LoRAs                  []LoRANodeSpec
	RefImagePaths          []string // local PNG/JPG character/room/prop sheets uploaded via /upload/image
	RefAudioPaths          []string // optional up to 3 local voice actor reference WAVs (<Audio 1..3>) for speaking characters in THIS shot only
	UploadedRefAudios      []string // internal: ComfyUI filenames after UploadAudio(RefAudioPaths)
	StartGuideVideoPath    string   // optional multi-second trailing MP4 (last half of previous clip, 17*k+5 frames + stereo audio) anchored at frame_idx=0 via LoadVideo -> GetVideoComponents -> MiniMaxH3AddGuide
	StartGuideImagePath    string   // optional single closing frame of previous shot anchored at frame_idx=0
	StartGuideFrames       []string // optional 5-frame closing clip (17*0+5) anchored via ImageBatch -> MiniMaxH3AddGuide(frame_idx=0) for full motion-vector continuity!
	StartGuideAudioPath    string   // optional closing 0.21s audio tail WAV anchored at frame_idx=0 via LoadAudio -> MiniMaxH3AddGuide
	ParentTailFile         string
	ContextWindowFrames    int     // optional: when >0 and Frames > ContextWindowFrames, attaches MiniMaxH3ContextWindows (17*k+5)
	ContextWindowOverlap   int     // optional: overlap frames between rolling windows (17*k+5, default ~50% of ContextWindowFrames)
	ContextSequentialSteps int     // optional: window-by-window sequential steps carrying ContextWindowOverlap fixed frames before joint finish
	LatentUpscaleModel     string  // optional e.g. minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors
	RefineWidth            int     // Stage-2 latent upscale width (e.g. 1536 or 1920, multiple of 32)
	RefineHeight           int     // Stage-2 latent upscale height (e.g. 864 or 1088, multiple of 32)
	RefineSteps            int     // Stage-2 denoise refinement steps (default 4)
	RefineDenoise          float64 // Stage-2 denoise strength (default 0.50 "faithful detail")
	UseSparseAttention            bool    // enables Comfy Kitchen INT8 attention + BlockSparseAttention (sla keep=35%, start=0.2, end=0.9)
	UseMotionContext              bool    // enables zero-VAE masked latent continuation + Geiru 17f drop + SparseHold via ComfyUI-H3-Motion-Context
	MotionContextParentLatentPath string  // optional local .safetensors latent from parent shot (uploaded to ComfyUI input/ for LoadLatent folder="input")
	MotionContextSavePath         string  // optional local path where MiniMaxH3MotionContextSaveLatent output .safetensors is downloaded after render
	MotionContextSavePrefix       string  // ComfyUI output prefix for SaveLatent (default "bookstudio_mc/clip")
	MotionContextLength           int     // carried video frames (5, 22, 39, or 56; default 22)
	MotionContextAudioLength      int     // backwards-reaching audio frames (default 120 = 5s for multi-speaker voice continuity)
	MotionContextGeiruDrop        bool    // drops previous clip's final 17f latent cycle for clean motion energy
	MotionContextSoundRelease     int     // masked-hold audio handover feather ticks (default 12)
	MotionContextLastClip         bool    // true on final clip of a chain so Trim keeps its last 17f ending
	UploadedMotionLatent          string  // internal: ComfyUI input filename after uploading MotionContextParentLatentPath
	SaveLatentPrefix              string  // optional: when set, attaches SaveLatent node ("95") to persist AV latent .safetensors for M6 range edits
	SilentShot                    bool    // when true, omits carried audio guide conditioning & <Audio N> tokens so H3 never hallucinates phantom speech
}

// ComfyWorker bridges BookStudio to an isolated ComfyUI + MiniMax H3 worker
// (e.g. running on Colab L4/H100 at http://127.0.0.1:8188) over pure HTTP.
type ComfyWorker struct {
	BaseURL      string
	Client       *http.Client
	PollInterval time.Duration
}

// NewComfyWorker creates a ComfyWorker pointing at baseURL (e.g. http://127.0.0.1:8188).
// All request lifetimes are governed by the caller's context.
func NewComfyWorker(baseURL string) *ComfyWorker {
	return &ComfyWorker{
		BaseURL: strings.TrimRight(strings.TrimSpace(baseURL), "/"),
		Client:  &http.Client{},
	}
}

// Ping checks whether the ComfyUI H3 worker is reachable under the caller's context.
func (w *ComfyWorker) Ping(ctx context.Context) bool {
	if w.BaseURL == "" {
		return false
	}
	if ctx == nil {
		ctx = context.Background()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, w.BaseURL+"/system_stats", nil)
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

// BuildImageWorkflowGraph builds a dedicated ComfyUI MiniMax-H3-Image API graph
// using minimax_h3_image_pruned_int8_convrot + MiniMaxH3ImageConditioning + euler/simple
// for razor-sharp studio character portraits, dual empty room views, and prop sheets.
func BuildImageWorkflowGraph(spec ImageSpec, uploadedRefs []string) map[string]any {
	unet := spec.UNETFile
	if unet == "" {
		unet = "minimax_h3_image_pruned_int8_convrot.safetensors"
	}
	enc := spec.EncoderFile
	if enc == "" {
		enc = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
	}
	vae := spec.ImageVAEFile
	if vae == "" {
		vae = "minimax_h3_image_vae_fp16.safetensors"
	}
	width := snap32(spec.Width, 1344)
	height := snap32(spec.Height, 768)
	steps := spec.Steps
	if steps <= 0 {
		steps = 20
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
			"inputs":     map[string]any{"vae_name": vae},
		},
	}

	condInputs := map[string]any{
		"clip":   []any{"2", 0},
		"vae":    []any{"3", 0},
		"prompt": spec.Prompt,
		"width":  width,
		"height": height,
	}
	nextID := 10
	for i, name := range uploadedRefs {
		if i >= 6 {
			break
		}
		id := fmt.Sprintf("%d", nextID)
		nextID++
		graph[id] = map[string]any{
			"class_type": "LoadImage",
			"inputs":     map[string]any{"image": name},
		}
		condInputs[fmt.Sprintf("images.image_%d", i)] = []any{id, 0}
	}
	graph["50"] = map[string]any{
		"class_type": "MiniMaxH3ImageConditioning",
		"inputs":     condInputs,
	}
	graph["55"] = map[string]any{
		"class_type": "RandomNoise",
		"inputs":     map[string]any{"noise_seed": spec.Seed},
	}
	graph["56"] = map[string]any{
		"class_type": "BasicGuider",
		"inputs":     map[string]any{"model": []any{"1", 0}, "conditioning": []any{"50", 0}},
	}
	graph["57"] = map[string]any{
		"class_type": "KSamplerSelect",
		"inputs":     map[string]any{"sampler_name": "euler"},
	}
	graph["58"] = map[string]any{
		"class_type": "BasicScheduler",
		"inputs":     map[string]any{"model": []any{"1", 0}, "scheduler": "simple", "steps": steps, "denoise": 1.0},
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
	graph["65"] = map[string]any{
		"class_type": "VAEDecode",
		"inputs":     map[string]any{"samples": []any{"60", 0}, "vae": []any{"3", 0}},
	}
	graph["70"] = map[string]any{
		"class_type": "SaveImage",
		"inputs":     map[string]any{"images": []any{"65", 0}, "filename_prefix": "bookstudio_h3_asset"},
	}
	return graph
}

// FluxImageSpec configures a dedicated FLUX.1-Krea-dev or FLUX.1-Kontext-dev studio image render on ComfyUI.
type FluxImageSpec struct {
	Prompt        string
	Width         int
	Height        int
	Steps         int
	Guidance      float64
	Seed          int64
	UNETFile      string // defaults to flux1-krea-dev_fp8_scaled.safetensors (or flux1-dev-kontext_fp8_scaled.safetensors)
	ClipLFile     string // defaults to clip_l.safetensors
	T5File        string // defaults to t5xxl_fp8_e4m3fn_scaled.safetensors
	VAEFile       string // defaults to ae.safetensors
	FilenamePrefx string
}

// BuildFluxKreaWorkflowGraph builds a ComfyUI API graph for FLUX.1-Krea-dev (FP8 scaled)
// for high-photorealism 35mm hero character portraits, full-res empty room plates, and prop stills.
func BuildFluxKreaWorkflowGraph(spec FluxImageSpec) map[string]any {
	unet := spec.UNETFile
	if unet == "" {
		unet = "flux1-krea-dev_fp8_scaled.safetensors"
	}
	clipL := spec.ClipLFile
	if clipL == "" {
		clipL = "clip_l.safetensors"
	}
	t5 := spec.T5File
	if t5 == "" {
		t5 = "t5xxl_fp8_e4m3fn_scaled.safetensors"
	}
	vae := spec.VAEFile
	if vae == "" {
		vae = "ae.safetensors"
	}
	w := snap32(spec.Width, 1024)
	h := snap32(spec.Height, 1024)
	steps := spec.Steps
	if steps <= 0 {
		steps = 28
	}
	guidance := spec.Guidance
	if guidance <= 0 {
		guidance = 3.5
	}
	prefix := spec.FilenamePrefx
	if prefix == "" {
		prefix = "bookstudio_krea_asset"
	}
	return map[string]any{
		"1": map[string]any{
			"class_type": "UNETLoader",
			"inputs":     map[string]any{"unet_name": unet, "weight_dtype": "default"},
		},
		"2": map[string]any{
			"class_type": "DualCLIPLoader",
			"inputs":     map[string]any{"clip_name1": clipL, "clip_name2": t5, "type": "flux", "device": "default"},
		},
		"3": map[string]any{
			"class_type": "VAELoader",
			"inputs":     map[string]any{"vae_name": vae},
		},
		"4": map[string]any{
			"class_type": "CLIPTextEncode",
			"inputs":     map[string]any{"clip": []any{"2", 0}, "text": spec.Prompt},
		},
		"5": map[string]any{
			"class_type": "FluxGuidance",
			"inputs":     map[string]any{"conditioning": []any{"4", 0}, "guidance": guidance},
		},
		"6": map[string]any{
			"class_type": "CLIPTextEncode",
			"inputs":     map[string]any{"clip": []any{"2", 0}, "text": ""},
		},
		"7": map[string]any{
			"class_type": "EmptySD3LatentImage",
			"inputs":     map[string]any{"width": w, "height": h, "batch_size": 1},
		},
		"8": map[string]any{
			"class_type": "KSampler",
			"inputs": map[string]any{
				"model":        []any{"1", 0},
				"positive":     []any{"5", 0},
				"negative":     []any{"6", 0},
				"latent_image": []any{"7", 0},
				"seed":         spec.Seed,
				"steps":        steps,
				"cfg":          1.0,
				"sampler_name": "euler",
				"scheduler":    "simple",
				"denoise":      1.0,
			},
		},
		"9": map[string]any{
			"class_type": "VAEDecode",
			"inputs":     map[string]any{"samples": []any{"8", 0}, "vae": []any{"3", 0}},
		},
		"90": map[string]any{
			"class_type": "SaveImage",
			"inputs":     map[string]any{"images": []any{"9", 0}, "filename_prefix": prefix},
		},
	}
}

// BuildFluxKontextWorkflowGraph builds a ComfyUI API graph for FLUX.1-Kontext-dev (FP8 scaled)
// conditioned on an uploaded hero portrait via FluxKontextImageScale -> VAEEncode -> ReferenceLatent,
// producing a single high-resolution identity-locked full-body standing reference view.
func BuildFluxKontextWorkflowGraph(spec FluxImageSpec, uploadedRef string) map[string]any {
	unet := spec.UNETFile
	if unet == "" {
		unet = "flux1-dev-kontext_fp8_scaled.safetensors"
	}
	clipL := spec.ClipLFile
	if clipL == "" {
		clipL = "clip_l.safetensors"
	}
	t5 := spec.T5File
	if t5 == "" {
		t5 = "t5xxl_fp8_e4m3fn_scaled.safetensors"
	}
	vae := spec.VAEFile
	if vae == "" {
		vae = "ae.safetensors"
	}
	w := snap32(spec.Width, 768)
	h := snap32(spec.Height, 1024)
	steps := spec.Steps
	if steps <= 0 {
		steps = 24
	}
	guidance := spec.Guidance
	if guidance <= 0 {
		guidance = 2.5
	}
	prefix := spec.FilenamePrefx
	if prefix == "" {
		prefix = "bookstudio_kontext_asset"
	}
	return map[string]any{
		"1": map[string]any{
			"class_type": "UNETLoader",
			"inputs":     map[string]any{"unet_name": unet, "weight_dtype": "default"},
		},
		"2": map[string]any{
			"class_type": "DualCLIPLoader",
			"inputs":     map[string]any{"clip_name1": clipL, "clip_name2": t5, "type": "flux", "device": "default"},
		},
		"3": map[string]any{
			"class_type": "VAELoader",
			"inputs":     map[string]any{"vae_name": vae},
		},
		"10": map[string]any{
			"class_type": "LoadImage",
			"inputs":     map[string]any{"image": uploadedRef},
		},
		"11": map[string]any{
			"class_type": "FluxKontextImageScale",
			"inputs":     map[string]any{"image": []any{"10", 0}},
		},
		"12": map[string]any{
			"class_type": "VAEEncode",
			"inputs":     map[string]any{"pixels": []any{"11", 0}, "vae": []any{"3", 0}},
		},
		"4": map[string]any{
			"class_type": "CLIPTextEncode",
			"inputs":     map[string]any{"clip": []any{"2", 0}, "text": spec.Prompt},
		},
		"13": map[string]any{
			"class_type": "ReferenceLatent",
			"inputs":     map[string]any{"conditioning": []any{"4", 0}, "latent": []any{"12", 0}},
		},
		"5": map[string]any{
			"class_type": "FluxGuidance",
			"inputs":     map[string]any{"conditioning": []any{"13", 0}, "guidance": guidance},
		},
		"6": map[string]any{
			"class_type": "CLIPTextEncode",
			"inputs":     map[string]any{"clip": []any{"2", 0}, "text": ""},
		},
		"7": map[string]any{
			"class_type": "EmptySD3LatentImage",
			"inputs":     map[string]any{"width": w, "height": h, "batch_size": 1},
		},
		"8": map[string]any{
			"class_type": "KSampler",
			"inputs": map[string]any{
				"model":        []any{"1", 0},
				"positive":     []any{"5", 0},
				"negative":     []any{"6", 0},
				"latent_image": []any{"7", 0},
				"seed":         spec.Seed,
				"steps":        steps,
				"cfg":          1.0,
				"sampler_name": "euler",
				"scheduler":    "simple",
				"denoise":      1.0,
			},
		},
		"9": map[string]any{
			"class_type": "VAEDecode",
			"inputs":     map[string]any{"samples": []any{"8", 0}, "vae": []any{"3", 0}},
		},
		"90": map[string]any{
			"class_type": "SaveImage",
			"inputs":     map[string]any{"images": []any{"9", 0}, "filename_prefix": prefix},
		},
	}
}

// RenderFluxKrea queues FLUX.1-Krea-dev on ComfyUI and downloads the resulting PNG bytes.
func (w *ComfyWorker) RenderFluxKrea(ctx context.Context, spec FluxImageSpec) ([]byte, error) {
	if w.BaseURL == "" {
		return nil, fmt.Errorf("comfy worker URL is empty")
	}
	return w.queueAndDownload(ctx, BuildFluxKreaWorkflowGraph(spec))
}

// RenderFluxKontext uploads refImagePath and queues FLUX.1-Kontext-dev on ComfyUI for identity-locked generation.
func (w *ComfyWorker) RenderFluxKontext(ctx context.Context, spec FluxImageSpec, refImagePath string) ([]byte, error) {
	if w.BaseURL == "" {
		return nil, fmt.Errorf("comfy worker URL is empty")
	}
	uploaded, err := w.UploadImage(ctx, refImagePath)
	if err != nil {
		return nil, fmt.Errorf("upload kontext reference %s: %w", refImagePath, err)
	}
	return w.queueAndDownload(ctx, BuildFluxKontextWorkflowGraph(spec, uploaded))
}

func snap32(v, fallback int) int {
	if v <= 0 {
		v = fallback
	}
	v = ((v + 16) / 32) * 32
	if v < 32 {
		v = 32
	}
	return v
}

// UploadAudio uploads one local WAV/MP3 audio tail clip to ComfyUI's /upload/image
// (ComfyUI's upload endpoint accepts audio into the input directory for LoadAudio).
func (w *ComfyWorker) UploadAudio(ctx context.Context, localPath string) (string, error) {
	return w.UploadImage(ctx, localPath)
}

// UploadVideo uploads one local MP4 tail clip (last half of previous shot) to ComfyUI's
// /upload/image endpoint (ComfyUI stores uploaded media in input/ where LoadVideo reads it).
func (w *ComfyWorker) UploadVideo(ctx context.Context, localPath string) (string, error) {
	return w.UploadImage(ctx, localPath)
}

// BuildWorkflowGraphWithTail builds the full MiniMax H3 workflow graph anchoring either
// a single closing frame or a 5-frame motion tail (17*0+5) + optional closing audio tail
// directly into MiniMax H3's AV latent at frame_idx=0 via MiniMaxH3AddGuide.
func BuildWorkflowGraphWithTail(spec RenderSpec, uploadedRefs []string, uploadedGuideFrames []string, uploadedGuideAudio string) map[string]any {
	return BuildWorkflowGraphWithGuides(spec, uploadedRefs, "", uploadedGuideFrames, uploadedGuideAudio)
}

// BuildWorkflowGraphWithGuides builds the MiniMax H3 workflow graph supporting:
//   - multi-second last-half MP4 video+audio latent seeding (LoadVideo -> GetVideoComponents -> MiniMaxH3AddGuide at frame_idx=0)
//   - optional rolling MiniMaxH3ContextWindows with sequential_steps + half-window carry_frames for >15s continuous clips
//   - fallback 5-frame PNG + WAV or single-frame guides for legacy tails.
func BuildWorkflowGraphWithGuides(spec RenderSpec, uploadedRefs []string, uploadedGuideVideo string, uploadedGuideFrames []string, uploadedGuideAudio string) map[string]any {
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
	fps := spec.FPS
	if fps <= 0 {
		fps = 24
	}
	width := snap32(spec.Width, 960)
	height := snap32(spec.Height, 544)
	// MiniMax H3 temporal VAE requires length == 17*k + 5 (e.g. 5, 22, 39, 56, 73, 90, 107, 124, 141, 158).
	length := spec.Frames
	if length < 5 {
		length = 107
	}
	length = length + (5-(length%17)+17)%17

	sampler := spec.SamplerName
	scheduler := spec.SchedulerName
	steps := spec.Steps
	if spec.UseSpeedLoRA || (steps > 0 && steps <= 10) {
		if sampler == "" {
			sampler = "res_multistep"
		}
		if scheduler == "" {
			scheduler = "simple"
		}
		if steps <= 0 || steps > 12 {
			steps = 8
		}
	} else {
		if sampler == "" {
			sampler = "res_multistep"
		}
		if scheduler == "" {
			scheduler = "simple"
		}
		if steps <= 0 {
			steps = 20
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

	// Chain LoRAs (optional Turbo-8 v1.1 768p + up to 3 curated film LoRAs) onto model output.
	modelRef := []any{"5", 0}
	nextID := 10
	loras := make([]LoRANodeSpec, 0, len(spec.LoRAs)+1)
	if spec.UseSpeedLoRA {
		speedFile := spec.SpeedLoRAFile
		if speedFile == "" {
			if spec.Graph == "fl2va" {
				speedFile = "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
			} else {
				speedFile = "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"
			}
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

	// Only override built-in sigma shifts when explicitly configured.
	if spec.ShiftVideo > 0 || spec.ShiftAudio > 0 {
		sv := spec.ShiftVideo
		if sv <= 0 {
			sv = 12.0
		}
		sa := spec.ShiftAudio
		if sa <= 0 {
			sa = 3.0
		}
		graph["45"] = map[string]any{
			"class_type": "MiniMaxH3SigmaShift",
			"inputs": map[string]any{
				"model":       modelRef,
				"shift_video": sv,
				"shift_audio": sa,
			},
		}
		modelRef = []any{"45", 0}
	}

	// Optional Comfy Kitchen INT8 attention + BlockSparseAttention (SLA 20% after 20% dense prefix,
	// preserving exact_kv_and_rows on all reference conditioning tokens for 2x+ high-res speedup).
	if spec.UseSparseAttention {
		graph["46"] = map[string]any{
			"class_type": "ModelAttentionBackend",
			"inputs": map[string]any{
				"model":     modelRef,
				"attention": "comfy kitchen attention",
			},
		}
		graph["47"] = map[string]any{
			"class_type": "BlockSparseAttention",
			"inputs": map[string]any{
				"model":                  []any{"46", 0},
				"selection":              "sla",
				"selection.keep_percent": 20.0,
				"start_percent":          0.2,
				"end_percent":            1.0,
				"dense_blocks":           "",
				"min_tokens":             12288,
				"extra_tokens":           256,
				"sink_conditioning":      "exact_kv_and_rows",
				"verbose":                false,
			},
		}
		modelRef = []any{"47", 0}
	}

	// Optional rolling MiniMaxH3ContextWindows for long (>15s / >362f) shots:
	// Stage 1 runs sequential steps carrying the trailing half fixed before joint finish;
	// Stage 2 refine uses joint-only context windows (sequential_steps=0) for 2x faster refine.
	modelRefRefine := modelRef
	if spec.ContextWindowFrames >= 22 && length > spec.ContextWindowFrames {
		baseModelRef := modelRef
		ctxLen := spec.ContextWindowFrames + (5-(spec.ContextWindowFrames%17)+17)%17
		ctxOverlap := spec.ContextWindowOverlap
		if ctxOverlap <= 0 {
			ctxOverlap = ctxLen / 2
		}
		if ctxOverlap >= ctxLen {
			ctxOverlap = ctxLen - 17
		}
		if ctxOverlap < 5 {
			ctxOverlap = 5
		} else {
			ctxOverlap = 5 + ((ctxOverlap-5)/17)*17
		}
		seqSteps := spec.ContextSequentialSteps
		if seqSteps <= 0 {
			seqSteps = steps / 2
			if seqSteps < 1 {
				seqSteps = 1
			}
		}
		graph["48"] = map[string]any{
			"class_type": "MiniMaxH3ContextWindows",
			"inputs": map[string]any{
				"model":                  baseModelRef,
				"context_length":         ctxLen,
				"context_overlap":        ctxOverlap,
				"fuse_method":            "pyramid",
				"freenoise":              false,
				"split_conds_to_windows": false,
				"sequential_steps":       seqSteps,
				"carry_frames":           ctxOverlap,
			},
		}
		graph["49"] = map[string]any{
			"class_type": "MiniMaxH3ContextWindows",
			"inputs": map[string]any{
				"model":                  baseModelRef,
				"context_length":         ctxLen,
				"context_overlap":        ctxOverlap,
				"fuse_method":            "pyramid",
				"freenoise":              true,
				"split_conds_to_windows": false,
				"sequential_steps":       0,
				"carry_frames":           ctxOverlap,
			},
		}
		modelRef = []any{"48", 0}
		modelRefRefine = []any{"49", 0}
	}

	// Upload & wire up to 9 photorealistic reference images in exact <Picture 1..N> order.
	promptText := spec.Prompt
	if spec.SilentShot {
		promptText = stripSilentAudioFromPrompt(promptText)
	}
	condInputs := map[string]any{
		"clip":           []any{"2", 0},
		"vae":            []any{"3", 0},
		"audio_vae":      []any{"4", 0},
		"prompt":         promptText,
		"width":          width,
		"height":         height,
		"length":         length,
		"ref_image_size": "match",
	}
	refLoadIDs := make([]string, 0, len(uploadedRefs))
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
		refLoadIDs = append(refLoadIDs, id)
	}
	refAudioLoadIDs := make([]string, 0, len(spec.UploadedRefAudios))
	if !spec.SilentShot {
		for i, name := range spec.UploadedRefAudios {
			if i >= 3 || strings.TrimSpace(name) == "" {
				break
			}
			id := fmt.Sprintf("%d", nextID)
			nextID++
			graph[id] = map[string]any{
				"class_type": "LoadAudio",
				"inputs":     map[string]any{"audio": name},
			}
			condInputs[fmt.Sprintf("ref_audios.ref_audio_%d", i)] = []any{id, 0}
			refAudioLoadIDs = append(refAudioLoadIDs, id)
		}
	}
	graph["50"] = map[string]any{
		"class_type": "MiniMaxH3ReferenceToVideo",
		"inputs":     condInputs,
	}

	// True seamless clip continuity:
	// - Preferred path (UseMotionContext): ComfyUI-H3-Motion-Context zero-VAE masked latent hold
	//   (LoadLatent(folder="input") -> MiniMaxH3MotionContext(hold="masked", geiru_drop, audio_context_length=120)
	//   -> MiniMaxH3SparseHold(dense_after=24) -> SaveLatent + Trim(match_tail=true)).
	// - Fallback path: trailing last-half MP4 (LoadVideo -> GetVideoComponents -> MiniMaxH3AddGuide).
	condRef := []any{"50", 0}
	latentImageRef := []any{"50", 1}
	var guideImageRef []any
	var guideAudioRef []any
	if spec.UseMotionContext {
		ctxLen := spec.MotionContextLength
		switch ctxLen {
		case 5, 22, 39, 56:
		default:
			ctxLen = 22
		}
		audioCtxLen := spec.MotionContextAudioLength
		if audioCtxLen <= 0 {
			audioCtxLen = 120
		}
		soundRel := spec.MotionContextSoundRelease
		if soundRel < 0 {
			soundRel = 0
		}
		if soundRel == 0 && spec.MotionContextGeiruDrop {
			soundRel = 12
		}
		mcInputs := map[string]any{
			"conditioning":         condRef,
			"vae":                  []any{"3", 0},
			"latent":               []any{"50", 1},
			"context_length":       fmt.Sprintf("%d", ctxLen),
			"audio_context_length": audioCtxLen,
			"hold":                 "masked",
			"geiru_drop":           spec.MotionContextGeiruDrop,
			"sound_release":        soundRel,
		}
		if strings.TrimSpace(spec.UploadedMotionLatent) != "" {
			graph["51"] = map[string]any{
				"class_type": "MiniMaxH3MotionContextLoadLatent",
				"inputs": map[string]any{
					"latent_path":  spec.UploadedMotionLatent,
					"clip_index":   1,
					"stock_format": false,
					"folder":       "input",
				},
			}
			mcInputs["context_latent"] = []any{"51", 0}
		}
		graph["52"] = map[string]any{
			"class_type": "MiniMaxH3MotionContext",
			"inputs":     mcInputs,
		}
		condRef = []any{"52", 0}
		latentImageRef = []any{"52", 2}
		// When sparse attention is enabled alongside Motion Context, keep the carried join + 24f
		// (1 second after the join) at 100% dense attention via MiniMaxH3SparseHold.
		if spec.UseSparseAttention {
			graph["47b"] = map[string]any{
				"class_type": "MiniMaxH3SparseHold",
				"inputs": map[string]any{
					"model":       modelRef,
					"hold_frames": []any{"52", 1},
					"dense_after": 24,
				},
			}
			sameRefineModel := len(modelRefRefine) == 2 && len(modelRef) == 2 && modelRefRefine[0] == modelRef[0]
			modelRef = []any{"47b", 0}
			if sameRefineModel {
				modelRefRefine = modelRef
			}
		}
	} else {
		if strings.TrimSpace(uploadedGuideVideo) != "" {
			vidID := fmt.Sprintf("%d", nextID)
			nextID++
			graph[vidID] = map[string]any{
				"class_type": "LoadVideo",
				"inputs":     map[string]any{"file": uploadedGuideVideo},
			}
			compID := fmt.Sprintf("%d", nextID)
			nextID++
			graph[compID] = map[string]any{
				"class_type": "GetVideoComponents",
				"inputs":     map[string]any{"video": []any{vidID, 0}},
			}
			guideImageRef = []any{compID, 0}
			if !spec.SilentShot {
				guideAudioRef = []any{compID, 1}
			}
		} else if len(uploadedGuideFrames) > 0 {
			var frameRefs [][]any
			for _, fname := range uploadedGuideFrames {
				if strings.TrimSpace(fname) == "" {
					continue
				}
				id := fmt.Sprintf("%d", nextID)
				nextID++
				graph[id] = map[string]any{
					"class_type": "LoadImage",
					"inputs":     map[string]any{"image": fname},
				}
				frameRefs = append(frameRefs, []any{id, 0})
			}
			if len(frameRefs) == 1 {
				guideImageRef = frameRefs[0]
			} else if len(frameRefs) > 1 {
				cur := frameRefs[0]
				for _, nxt := range frameRefs[1:] {
					bid := fmt.Sprintf("%d", nextID)
					nextID++
					graph[bid] = map[string]any{
						"class_type": "ImageBatch",
						"inputs": map[string]any{
							"image1": cur,
							"image2": nxt,
						},
					}
					cur = []any{bid, 0}
				}
				guideImageRef = cur
			}
		}
		if !spec.SilentShot && guideAudioRef == nil && strings.TrimSpace(uploadedGuideAudio) != "" {
			aid := fmt.Sprintf("%d", nextID)
			nextID++
			graph[aid] = map[string]any{
				"class_type": "LoadAudio",
				"inputs":     map[string]any{"audio": uploadedGuideAudio},
			}
			guideAudioRef = []any{aid, 0}
		}
		if guideImageRef != nil || guideAudioRef != nil {
			guideInputs := map[string]any{
				"positive":  condRef,
				"latent":    []any{"50", 1},
				"frame_idx": 0,
			}
			if guideImageRef != nil {
				guideInputs["vae"] = []any{"3", 0}
				guideInputs["image"] = guideImageRef
			}
			if guideAudioRef != nil {
				guideInputs["audio_vae"] = []any{"4", 0}
				guideInputs["audio"] = guideAudioRef
			}
			graph["52"] = map[string]any{
				"class_type": "MiniMaxH3AddGuide",
				"inputs":     guideInputs,
			}
			condRef = []any{"52", 0}
		}
	}

	graph["55"] = map[string]any{
		"class_type": "RandomNoise",
		"inputs":     map[string]any{"noise_seed": spec.Seed},
	}
	graph["56"] = map[string]any{
		"class_type": "BasicGuider",
		"inputs": map[string]any{
			"model":        modelRef,
			"conditioning": condRef,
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
			"scheduler": scheduler,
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
			"latent_image": latentImageRef,
		},
	}

	finalAVLatent := []any{"60", 0}
	audioSourceAV := []any{"60", 0}

	// Optional Stage-2 Learned 3D-Conv Latent Upscale + Detail Refinement:
	// Upscales ONLY the 3D video latent to RefineWidth x RefineHeight while keeping
	// Pass-1's exact 32 kHz lip-synced stereo audio latent intact, then runs a crisp 4-step detail pass.
	if strings.TrimSpace(spec.LatentUpscaleModel) != "" && spec.RefineWidth > width && spec.RefineHeight > height {
		refW := snap32(spec.RefineWidth, 1536)
		refH := snap32(spec.RefineHeight, 864)
		refSteps := spec.RefineSteps
		if refSteps <= 0 {
			refSteps = 4
		}
		refDenoise := spec.RefineDenoise
		if refDenoise <= 0 || refDenoise >= 1.0 {
			refDenoise = 0.45
		}
		graph["80"] = map[string]any{
			"class_type": "LatentUpscaleModelLoader",
			"inputs":     map[string]any{"model_name": spec.LatentUpscaleModel},
		}
		graph["81"] = map[string]any{
			"class_type": "MiniMaxH3LatentUpscaleWithModel",
			"inputs": map[string]any{
				"model":   []any{"80", 0},
				"samples": []any{"60", 0},
				"width":   refW,
				"height":  refH,
			},
		}
		cond2Inputs := map[string]any{
			"clip":           []any{"2", 0},
			"vae":            []any{"3", 0},
			"audio_vae":      []any{"4", 0},
			"prompt":         promptText,
			"width":          refW,
			"height":         refH,
			"length":         length,
			"ref_image_size": "match",
		}
		for i, loadID := range refLoadIDs {
			cond2Inputs[fmt.Sprintf("ref_images.ref_image_%d", i)] = []any{loadID, 0}
		}
		for i, loadID := range refAudioLoadIDs {
			cond2Inputs[fmt.Sprintf("ref_audios.ref_audio_%d", i)] = []any{loadID, 0}
		}
		graph["82"] = map[string]any{
			"class_type": "MiniMaxH3ReferenceToVideo",
			"inputs":     cond2Inputs,
		}
		cond2Ref := []any{"82", 0}
		if guideImageRef != nil {
			graph["83"] = map[string]any{
				"class_type": "MiniMaxH3AddGuide",
				"inputs": map[string]any{
					"positive":  cond2Ref,
					"vae":       []any{"3", 0},
					"latent":    []any{"81", 0},
					"image":     guideImageRef,
					"frame_idx": 0,
				},
			}
			cond2Ref = []any{"83", 0}
		}
		graph["84"] = map[string]any{
			"class_type": "RandomNoise",
			"inputs":     map[string]any{"noise_seed": spec.Seed + 777},
		}
		graph["85"] = map[string]any{
			"class_type": "BasicGuider",
			"inputs":     map[string]any{"model": modelRefRefine, "conditioning": cond2Ref},
		}
		graph["86"] = map[string]any{
			"class_type": "BasicScheduler",
			"inputs": map[string]any{
				"model":     modelRefRefine,
				"scheduler": scheduler,
				"steps":     refSteps,
				"denoise":   refDenoise,
			},
		}
		graph["87"] = map[string]any{
			"class_type": "SamplerCustomAdvanced",
			"inputs": map[string]any{
				"noise":        []any{"84", 0},
				"guider":       []any{"85", 0},
				"sampler":      []any{"57", 0},
				"sigmas":       []any{"86", 0},
				"latent_image": []any{"81", 0},
			},
		}
		finalAVLatent = []any{"87", 0}
	}

	// Separate H3's nested AV latent pair: video from final (optionally refined) pass,
	// audio from Pass-1 so lip-synced stereo voice stays razor-clean and unperturbed.
	graph["62"] = map[string]any{
		"class_type": "LTXVSeparateAVLatent",
		"inputs":     map[string]any{"av_latent": finalAVLatent},
	}
	audioLatentRef := []any{"62", 1}
	if finalAVLatent[0] != audioSourceAV[0] {
		graph["63"] = map[string]any{
			"class_type": "LTXVSeparateAVLatent",
			"inputs":     map[string]any{"av_latent": audioSourceAV},
		}
		audioLatentRef = []any{"63", 1}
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
			"samples": audioLatentRef,
			"vae":     []any{"4", 0},
		},
	}
	videoOutRef := []any{"65", 0}
	audioOutRef := []any{"66", 0}
	if spec.UseMotionContext {
		graph["67"] = map[string]any{
			"class_type": "MiniMaxH3MotionContextTrim",
			"inputs": map[string]any{
				"images":            []any{"65", 0},
				"trim_frames":       []any{"52", 1},
				"audio":             []any{"66", 0},
				"fps":               float64(fps),
				"level_first_frame": false,
				"match_tail":        true,
				"geiru_drop":        []any{"52", 3},
				"last_clip":         spec.MotionContextLastClip,
			},
		}
		videoOutRef = []any{"67", 0}
		audioOutRef = []any{"67", 1}
	}
	graph["68"] = map[string]any{
		"class_type": "CreateVideo",
		"inputs": map[string]any{
			"images": videoOutRef,
			"audio":  audioOutRef,
			"fps":    float64(fps),
		},
	}
	graph["70"] = map[string]any{
		"class_type": "SaveVideo",
		"inputs": map[string]any{
			"video":                     []any{"68", 0},
			"filename_prefix":           "bookstudio_h3",
			"format":                    "mp4",
			"format.codec":              "h264",
			"format.codec.encoding":     "re-encode",
			"format.codec.encoding.crf": 17,
			"codec":                     "h264",
		},
	}
	if spec.UseMotionContext {
		mcPrefix := strings.TrimSpace(spec.MotionContextSavePrefix)
		if mcPrefix == "" {
			mcPrefix = "bookstudio_mc/clip"
		}
		// Always save Pass-1's AV latent (audioSourceAV = node "60") so when 2-Pass 3D-Conv
		// Latent Upscale (e.g. 960x544 -> 1344x768) is active, the next clip's Pass-1
		// MiniMaxH3MotionContext receives the exact Pass-1 spatial dimensions + untouched audio.
		graph["95"] = map[string]any{
			"class_type": "MiniMaxH3MotionContextSaveLatent",
			"inputs": map[string]any{
				"latent":          audioSourceAV,
				"filename_prefix": mcPrefix,
				"clip_index":      1,
				"pin_frames":      []any{"52", 1},
				"geiru_drop":      []any{"52", 3},
				"conditioning":    []any{"50", 0},
			},
		}
	} else if prefix := strings.TrimSpace(spec.SaveLatentPrefix); prefix != "" {
		graph["95"] = map[string]any{
			"class_type": "SaveLatent",
			"inputs": map[string]any{
				"samples":         finalAVLatent,
				"filename_prefix": prefix,
			},
		}
	}
	return graph
}

// RenderImage uploads optional reference images, queues MiniMax-H3-Image on ComfyUI,
// and downloads the resulting high-resolution PNG bytes.
func (w *ComfyWorker) RenderImage(ctx context.Context, spec ImageSpec) ([]byte, error) {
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
			return nil, fmt.Errorf("upload image reference %s: %w", p, err)
		}
		uploaded = append(uploaded, name)
	}
	graph := BuildImageWorkflowGraph(spec, uploaded)
	return w.queueAndDownload(ctx, graph)
}

// Render uploads any local reference images + optional closing-frame continuity guide,
// queues the H3 workflow graph on ComfyUI, polls /history/{prompt_id}, and returns MP4 bytes.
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
	var uploadedGuideVideo string
	var uploadedGuideFrames []string
	if p := strings.TrimSpace(spec.StartGuideVideoPath); p != "" {
		if _, err := os.Stat(p); err == nil {
			name, err := w.UploadVideo(ctx, p)
			if err != nil {
				return nil, fmt.Errorf("upload start guide video %s: %w", p, err)
			}
			uploadedGuideVideo = name
		}
	}
	if uploadedGuideVideo == "" && len(spec.StartGuideFrames) > 0 {
		for _, p := range spec.StartGuideFrames {
			if strings.TrimSpace(p) == "" || strings.HasSuffix(strings.ToLower(p), ".svg") {
				continue
			}
			if _, err := os.Stat(p); err != nil {
				continue
			}
			name, err := w.UploadImage(ctx, p)
			if err != nil {
				return nil, fmt.Errorf("upload start guide frame %s: %w", p, err)
			}
			uploadedGuideFrames = append(uploadedGuideFrames, name)
		}
	} else if uploadedGuideVideo == "" {
		if p := strings.TrimSpace(spec.StartGuideImagePath); p != "" && !strings.HasSuffix(strings.ToLower(p), ".svg") {
			if _, err := os.Stat(p); err == nil {
				name, err := w.UploadImage(ctx, p)
				if err != nil {
					return nil, fmt.Errorf("upload start guide %s: %w", p, err)
				}
				uploadedGuideFrames = []string{name}
			}
		}
	}
	var uploadedGuideAudio string
	if uploadedGuideVideo == "" {
		if p := strings.TrimSpace(spec.StartGuideAudioPath); p != "" {
			if _, err := os.Stat(p); err == nil {
				if name, err := w.UploadAudio(ctx, p); err == nil {
					uploadedGuideAudio = name
				}
			}
		}
	}
	var uploadedRefAudios []string
	if !spec.SilentShot {
		for _, p := range spec.RefAudioPaths {
			if len(uploadedRefAudios) >= 3 {
				break
			}
			p = strings.TrimSpace(p)
			if p == "" {
				continue
			}
			if _, err := os.Stat(p); err != nil {
				continue
			}
			name, err := w.UploadAudio(ctx, p)
			if err != nil {
				return nil, fmt.Errorf("upload voice reference %s: %w", p, err)
			}
			uploadedRefAudios = append(uploadedRefAudios, name)
		}
	}
	spec.UploadedRefAudios = uploadedRefAudios
	if spec.UseMotionContext && strings.TrimSpace(spec.MotionContextParentLatentPath) != "" {
		if _, err := os.Stat(spec.MotionContextParentLatentPath); err == nil {
			name, err := w.UploadImage(ctx, spec.MotionContextParentLatentPath)
			if err != nil {
				return nil, fmt.Errorf("upload motion context latent %s: %w", spec.MotionContextParentLatentPath, err)
			}
			spec.UploadedMotionLatent = name
		}
	}
	graph := BuildWorkflowGraphWithGuides(spec, uploaded, uploadedGuideVideo, uploadedGuideFrames, uploadedGuideAudio)
	return w.queueAndDownloadWithLatent(ctx, graph, spec.MotionContextSavePath)
}

func (w *ComfyWorker) queueAndDownload(ctx context.Context, graph map[string]any) ([]byte, error) {
	return w.queueAndDownloadWithLatent(ctx, graph, "")
}

func (w *ComfyWorker) queueAndDownloadWithLatent(ctx context.Context, graph map[string]any, saveLatentPath string) ([]byte, error) {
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

	var ticker *time.Ticker
	if w.PollInterval > 0 {
		ticker = time.NewTicker(w.PollInterval)
		defer ticker.Stop()
	}
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		filename, subfolder, mediaType, latentRef, ready, err := w.pollHistory(ctx, queued.PromptID)
		if err != nil {
			return nil, err
		}
		if ready {
			if strings.TrimSpace(saveLatentPath) != "" && latentRef.Filename != "" {
				if lbytes, lerr := w.downloadView(ctx, latentRef.Filename, latentRef.Subfolder, latentRef.Type); lerr == nil && len(lbytes) > 0 {
					_ = os.MkdirAll(filepath.Dir(saveLatentPath), 0o755)
					_ = os.WriteFile(saveLatentPath, lbytes, 0o644)
				}
			}
			return w.downloadView(ctx, filename, subfolder, mediaType)
		}
		if ticker != nil {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-ticker.C:
			}
		} else {
			runtime.Gosched()
		}
	}
}

// FreeMemory asks ComfyUI to unload cached models and reclaim GPU VRAM.
// FreeMemory asks ComfyUI to unload all staged models and free CUDA + host memory.
func (w *ComfyWorker) FreeMemory(ctx context.Context) error {
	return w.postFree(ctx, true)
}

// FreeCacheOnly asks ComfyUI to run CUDA/GC memory cleanup without evicting loaded model weights
// between clips, avoiding repeated multi-gigabyte cold disk reloads when --cache-none is active.
func (w *ComfyWorker) FreeCacheOnly(ctx context.Context) error {
	return w.postFree(ctx, false)
}

func (w *ComfyWorker) postFree(ctx context.Context, unloadModels bool) error {
	if w.BaseURL == "" {
		return nil
	}
	payload := `{"unload_models":false,"free_memory":true}`
	if unloadModels {
		payload = `{"unload_models":true,"free_memory":true}`
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, w.BaseURL+"/free", bytes.NewReader([]byte(payload)))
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

type comfyFileRef struct {
	Filename  string `json:"filename"`
	Subfolder string `json:"subfolder"`
	Type      string `json:"type"`
}

func (w *ComfyWorker) pollHistory(ctx context.Context, promptID string) (filename, subfolder, mediaType string, latentRef comfyFileRef, ready bool, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, w.BaseURL+"/history/"+url.PathEscape(promptID), nil)
	if err != nil {
		return "", "", "", comfyFileRef{}, false, err
	}
	resp, err := w.Client.Do(req)
	if err != nil {
		return "", "", "", comfyFileRef{}, false, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", "", "", comfyFileRef{}, false, err
	}
	var hist map[string]struct {
		Status struct {
			StatusStr string `json:"status_str"`
			Messages  []any  `json:"messages"`
		} `json:"status"`
		Outputs map[string]struct {
			Videos  []comfyFileRef `json:"videos"`
			Gifs    []comfyFileRef `json:"gifs"`
			Images  []comfyFileRef `json:"images"`
			Latents []comfyFileRef `json:"latents"`
		} `json:"outputs"`
	}
	if err := json.Unmarshal(raw, &hist); err != nil {
		return "", "", "", comfyFileRef{}, false, nil
	}
	entry, ok := hist[promptID]
	if !ok {
		return "", "", "", comfyFileRef{}, false, nil
	}
	if strings.EqualFold(entry.Status.StatusStr, "error") {
		return "", "", "", comfyFileRef{}, false, fmt.Errorf("comfy execution error for %s: %v", promptID, entry.Status.Messages)
	}
	if node95, ok := entry.Outputs["95"]; ok && len(node95.Latents) > 0 {
		latentRef = node95.Latents[0]
	} else {
		for _, node := range entry.Outputs {
			if len(node.Latents) > 0 {
				latentRef = node.Latents[0]
				break
			}
		}
	}
	// Prefer explicit final save nodes ("70" SaveVideo, "65" SaveVideo, "90" SaveImage) and type=="output"
	// so intermediate input-node previews (like LoadVideo's has_intermediate_output type=="input")
	// can never shadow the rendered video output!
	pickFromNode := func(nodeID string, requireOutputType bool) (string, string, string, bool) {
		node, ok := entry.Outputs[nodeID]
		if !ok {
			return "", "", "", false
		}
		for _, list := range [][]comfyFileRef{node.Videos, node.Gifs, node.Images} {
			for _, v := range list {
				if requireOutputType && v.Type != "" && !strings.EqualFold(v.Type, "output") {
					continue
				}
				return v.Filename, v.Subfolder, v.Type, true
			}
		}
		return "", "", "", false
	}
	for _, preferredID := range []string{"70", "65", "90"} {
		if f, sf, mt, ok := pickFromNode(preferredID, true); ok {
			return f, sf, mt, latentRef, true, nil
		}
	}
	for nodeID := range entry.Outputs {
		if f, sf, mt, ok := pickFromNode(nodeID, true); ok {
			return f, sf, mt, latentRef, true, nil
		}
	}
	for nodeID := range entry.Outputs {
		if f, sf, mt, ok := pickFromNode(nodeID, false); ok {
			return f, sf, mt, latentRef, true, nil
		}
	}
	return "", "", "", comfyFileRef{}, false, nil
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

// stripSilentAudioFromPrompt removes <Audio N> tags and rewrites speaking definitions
// when a MiniMax H3 shot has no spoken dialogue, preventing phantom garbled speech.
func stripSilentAudioFromPrompt(prompt string) string {
	low := strings.ToLower(prompt)
	var b strings.Builder
	i := 0
	for i < len(prompt) {
		if strings.HasPrefix(low[i:], "<audio ") {
			if closeRel := strings.IndexByte(prompt[i:], '>'); closeRel > 0 && closeRel < 16 {
				i += closeRel + 1
				continue
			}
		}
		b.WriteByte(prompt[i])
		i++
	}
	s := b.String()
	s = strings.ReplaceAll(s, " speaking in this scene.", " in this scene, and does not speak.")
	s = strings.ReplaceAll(s, "who also speaks in this scene.", "who also appears in this scene.")
	return s
}
