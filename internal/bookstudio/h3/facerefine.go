package h3

import (
	"context"
	"fmt"
	"strings"
)

// FaceRefineStrength presets for per-frame H3 face redraw denoise.
const (
	FaceRefineLight  = 0.30
	FaceRefineNormal = 0.40
	FaceRefineStrong = 0.55
)

// FaceRefineSpec configures a targeted MiniMax H3 FaceRefine (or FaceRefine Plus) pass
// to repair small or distorted faces in wide/full-body H3 shots without re-rendering the scene.
type FaceRefineSpec struct {
	VideoPath       string        // local MP4 path (uploaded when calling RenderFaceRefine) or ComfyUI video filename
	FaceImagePath   string        // optional hero face reference image (<Picture 1>)
	CharacterName   string        // character display name for the close-up redraw prompt
	Strength        float64       // default 0.40 (FaceRefineNormal)
	Steps           int           // default 8 (ref2v turbo 8-step 768p)
	Seed            int64         // RNG seed
	FPS             int           // default 24
	UsePlusNodes    bool          // true = H3FaceStitchPlus + H3FaceFlowLock + H3FaceToneMatch
	LoRA            *LoRANodeSpec // optional character LoRA
	UNETFile        string        // default minimax_h3_ref2va_pruned_int8_convrot.safetensors
	EncoderFile     string        // default qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
	VisualVAEFile   string        // default minimax_h3_video_vae_fp16.safetensors
	AudioVAEFile    string        // default minimax_h3_audio_vae_fp32.safetensors
	TurboLoRAFile   string        // default minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors
	FaceDetector    string        // default face_yolov8m.pt
	FilenamePrefix  string        // default bookstudio_facerefine
}

// BuildFaceRefinePrompt produces the identity-locking close-up prompt used inside the cropped
// face-track redraw pass so skin texture, lighting, and pose stay faithful to the shot.
func BuildFaceRefinePrompt(characterName string, hasFaceImage bool) string {
	who := strings.TrimSpace(characterName)
	var subject string
	if hasFaceImage {
		if who != "" {
			subject = fmt.Sprintf("the %s, the person in <Picture 1>", who)
		} else {
			subject = "the person in <Picture 1>"
		}
		return fmt.Sprintf("Close-up of %s. Their face and hair exactly as in <Picture 1>: the same eyes, nose, mouth, skin, and expression, in the shot's own light. Natural realistic skin texture, sharp eyes. The camera, pose, and motion stay as they are.", subject)
	}
	if who == "" {
		who = "the person"
	}
	return fmt.Sprintf("Close-up of %s. Their face and hair exactly as in the shot: the same eyes, nose, mouth, skin, and expression, in the shot's own light. Natural realistic skin texture, sharp eyes. The camera, pose, and motion stay as they are.", who)
}

// BuildFaceRefineWorkflowGraph builds a ComfyUI API graph for targeted MiniMax H3 FaceRefine
// (H3FaceTrackCrop -> 8-step 768p ref2v_turbo redraw -> H3FaceStitch or FaceRefine Plus
// H3FaceStitchPlus + H3FaceFlowLock + H3FaceToneMatch).
func BuildFaceRefineWorkflowGraph(spec FaceRefineSpec, uploadedVideo, uploadedFace string) map[string]any {
	unet := spec.UNETFile
	if unet == "" {
		unet = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
	}
	enc := spec.EncoderFile
	if enc == "" {
		enc = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
	}
	vae := spec.VisualVAEFile
	if vae == "" {
		vae = "minimax_h3_video_vae_fp16.safetensors"
	}
	avae := spec.AudioVAEFile
	if avae == "" {
		avae = "minimax_h3_audio_vae_fp32.safetensors"
	}
	turbo := spec.TurboLoRAFile
	if turbo == "" {
		turbo = "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
	}
	det := spec.FaceDetector
	if det == "" {
		det = "face_yolov8m.pt"
	}
	strength := spec.Strength
	if strength <= 0 {
		strength = FaceRefineNormal
	}
	steps := spec.Steps
	if steps <= 0 {
		steps = 8
	}
	fps := spec.FPS
	if fps <= 0 {
		fps = 24
	}
	prefix := strings.TrimSpace(spec.FilenamePrefix)
	if prefix == "" {
		prefix = "bookstudio_facerefine"
	}
	hasFace := strings.TrimSpace(uploadedFace) != ""

	trackInputs := map[string]any{
		"images":             []any{"1", 0},
		"detector":           det,
		"confidence":         0.35,
		"crop_factor":        3,
		"canvas_width":       768,
		"canvas_height":      768,
		"canvas_mode":        "auto_capped_768",
		"smooth_window":      21,
		"size_smooth_window": 51,
		"smooth_method":      "gaussian",
		"size_mode":          "per_frame",
		"select":             "largest_face",
		"fallback_detector":  "none",
		"cut_detection":      "auto (pyscenedetect)",
	}
	if hasFace {
		trackInputs["identity_reference"] = []any{"2", 0}
		trackInputs["identity_track"] = true
		trackInputs["identity_threshold"] = 0.28
	}

	condInputs := map[string]any{
		"clip":           []any{"11", 0},
		"vae":            []any{"12", 0},
		"audio_vae":      []any{"13", 0},
		"prompt":         BuildFaceRefinePrompt(spec.CharacterName, hasFace),
		"width":          []any{"3", 4},
		"height":         []any{"3", 5},
		"length":         []any{"3", 6},
		"ref_image_size": "match",
	}
	if hasFace {
		condInputs["ref_images.ref_image_0"] = []any{"2", 0}
	}

	graph := map[string]any{
		"1": map[string]any{
			"class_type": "VHS_LoadVideoPath",
			"inputs": map[string]any{
				"video":             uploadedVideo,
				"force_rate":        0,
				"custom_width":      0,
				"custom_height":     0,
				"frame_load_cap":    0,
				"skip_first_frames": 0,
				"select_every_nth":  1,
				"format":            "AnimateDiff",
			},
		},
		"3": map[string]any{
			"class_type": "H3FaceTrackCrop",
			"inputs":     trackInputs,
		},
		"10": map[string]any{
			"class_type": "UNETLoader",
			"inputs":     map[string]any{"unet_name": unet, "weight_dtype": "default"},
		},
		"11": map[string]any{
			"class_type": "CLIPLoader",
			"inputs":     map[string]any{"clip_name": enc, "type": "minimax", "device": "default"},
		},
		"12": map[string]any{
			"class_type": "VAELoader",
			"inputs":     map[string]any{"vae_name": vae},
		},
		"13": map[string]any{
			"class_type": "VAELoader",
			"inputs":     map[string]any{"vae_name": avae},
		},
		"14": map[string]any{
			"class_type": "LoraLoaderModelOnly",
			"inputs":     map[string]any{"model": []any{"10", 0}, "lora_name": turbo, "strength_model": 1.0},
		},
	}
	if hasFace {
		graph["2"] = map[string]any{
			"class_type": "LoadImage",
			"inputs":     map[string]any{"image": uploadedFace},
		}
	}

	modelRef := []any{"14", 0}
	if spec.LoRA != nil && strings.TrimSpace(spec.LoRA.File) != "" {
		st := spec.LoRA.Strength
		if st <= 0 {
			st = 0.8
		}
		graph["15"] = map[string]any{
			"class_type": "LoraLoaderModelOnly",
			"inputs": map[string]any{
				"model":          modelRef,
				"lora_name":      spec.LoRA.File,
				"strength_model": st,
			},
		}
		modelRef = []any{"15", 0}
	}

	graph["20"] = map[string]any{
		"class_type": "MiniMaxH3ReferenceToVideo",
		"inputs":     condInputs,
	}
	graph["21"] = map[string]any{
		"class_type": "VAEEncode",
		"inputs":     map[string]any{"pixels": []any{"3", 0}, "vae": []any{"12", 0}},
	}
	graph["22"] = map[string]any{
		"class_type": "H3InjectVideoLatent",
		"inputs": map[string]any{
			"av_latent":    []any{"20", 1},
			"video_latent": []any{"21", 0},
		},
	}
	graph["23"] = map[string]any{
		"class_type": "H3PerFrameDenoise",
		"inputs": map[string]any{
			"latent":   []any{"22", 0},
			"boxes":    []any{"3", 1},
			"strength": strength,
		},
	}
	graph["24"] = map[string]any{
		"class_type": "RandomNoise",
		"inputs":     map[string]any{"noise_seed": spec.Seed},
	}
	graph["25"] = map[string]any{
		"class_type": "BasicGuider",
		"inputs":     map[string]any{"model": modelRef, "conditioning": []any{"20", 0}},
	}
	graph["26"] = map[string]any{
		"class_type": "KSamplerSelect",
		"inputs":     map[string]any{"sampler_name": "er_sde"},
	}
	graph["27"] = map[string]any{
		"class_type": "BasicScheduler",
		"inputs": map[string]any{
			"model":     modelRef,
			"scheduler": "beta",
			"steps":     steps,
			"denoise":   strength,
		},
	}
	graph["28"] = map[string]any{
		"class_type": "SamplerCustomAdvanced",
		"inputs": map[string]any{
			"noise":        []any{"24", 0},
			"guider":       []any{"25", 0},
			"sampler":      []any{"26", 0},
			"sigmas":       []any{"27", 0},
			"latent_image": []any{"23", 0},
		},
	}
	graph["29"] = map[string]any{
		"class_type": "VAEDecode",
		"inputs":     map[string]any{"samples": []any{"28", 0}, "vae": []any{"12", 0}},
	}

	finalFramesRef := []any{"30", 0}
	if spec.UsePlusNodes {
		// FaceRefine Plus: Flow Lock (pins eyes/mouth frame-by-frame) -> Tone Match -> Stitch Plus.
		graph["30"] = map[string]any{
			"class_type": "H3FaceFlowLock",
			"inputs": map[string]any{
				"source_crop":  []any{"3", 0},
				"refined_crop": []any{"29", 0},
			},
		}
		graph["31"] = map[string]any{
			"class_type": "H3FaceToneMatch",
			"inputs": map[string]any{
				"source_crop":  []any{"3", 0},
				"refined_crop": []any{"30", 0},
			},
		}
		graph["32"] = map[string]any{
			"class_type": "H3FaceStitchPlus",
			"inputs": map[string]any{
				"source_images": []any{"1", 0},
				"refined_crop":  []any{"31", 0},
				"boxes":         []any{"3", 1},
			},
		}
		finalFramesRef = []any{"32", 0}
	} else {
		graph["30"] = map[string]any{
			"class_type": "H3FaceStitch",
			"inputs": map[string]any{
				"source_images": []any{"1", 0},
				"refined_crop":  []any{"29", 0},
				"boxes":         []any{"3", 1},
			},
		}
	}

	graph["90"] = map[string]any{
		"class_type": "VHS_VideoCombine",
		"inputs": map[string]any{
			"images":          finalFramesRef,
			"audio":           []any{"1", 2},
			"frame_rate":      fps,
			"loop_count":      0,
			"filename_prefix": prefix,
			"format":          "video/h264-mp4",
			"pix_fmt":         "yuv420p",
			"crf":             18,
			"save_metadata":   true,
			"pingpong":        false,
			"save_output":     true,
		},
	}
	return graph
}

// RenderFaceRefine uploads the target video (and optional hero face reference) to ComfyUI,
// runs the FaceRefine/FaceRefine Plus workflow, downloads the refined MP4 bytes, and flushes VRAM.
func (w *ComfyWorker) RenderFaceRefine(ctx context.Context, spec FaceRefineSpec) ([]byte, error) {
	if w.BaseURL == "" {
		return nil, fmt.Errorf("comfy worker URL is empty")
	}
	uploadedVideo, err := w.UploadVideo(ctx, spec.VideoPath)
	if err != nil {
		return nil, fmt.Errorf("upload face-refine video: %w", err)
	}
	uploadedFace := ""
	if strings.TrimSpace(spec.FaceImagePath) != "" {
		uploadedFace, err = w.UploadImage(ctx, spec.FaceImagePath)
		if err != nil {
			return nil, fmt.Errorf("upload face-refine reference: %w", err)
		}
	}
	graph := BuildFaceRefineWorkflowGraph(spec, uploadedVideo, uploadedFace)
	defer func() { _ = w.FreeMemory(ctx) }()
	return w.queueAndDownload(ctx, graph)
}
