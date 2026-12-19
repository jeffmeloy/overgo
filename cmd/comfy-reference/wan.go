package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/devicelibraries"
	"overgo/internal/jsonfile"
	"overgo/internal/modelartifact"
	"overgo/internal/pathidentity"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
)

// wanOfficialFixture is where the four official Wan 2.1 workflow templates and
// their ComfyUI reference receipts live.
var wanOfficialFixture = filepath.FromSlash("fixtures/comfy/wan-official")

// wanBlockTensor describes one captured tensor inside a Wan DiT block capture.
type wanBlockTensor struct {
	OrigDType  string `json:"orig_dtype"`
	SavedDType string `json:"saved_dtype"`
	Shape      []int  `json:"shape"`
}

// wanBlockCapture is the strict receipt written for each of the four official
// Wan workflows' captured DiT block (wan-references/block).
type wanBlockCapture struct {
	Workflow          string                    `json:"workflow"`
	WorkflowFile      string                    `json:"workflow_file"`
	WorkflowSHA256    string                    `json:"workflow_sha256"`
	Recording         string                    `json:"recording"`
	BlockIndex        int                       `json:"block_index"`
	CallIndex         int                       `json:"call_index"`
	CondOrUncond      []int                     `json:"cond_or_uncond"`
	GridSizes         []int                     `json:"grid_sizes,omitzero"`
	WeightDType       string                    `json:"weight_dtype"`
	SafetensorsFile   string                    `json:"safetensors_file"`
	SafetensorsSHA256 string                    `json:"safetensors_sha256"`
	SafetensorsBytes  int                       `json:"safetensors_bytes"`
	LatentSHA256      string                    `json:"latent_sha256"`
	Tensors           map[string]wanBlockTensor `json:"tensors"`
}

// wanVariantSpec defines one Wan workflow variant recorded during the single
// ComfyUI sitting.
type wanVariantSpec struct {
	Name          string
	WorkflowKind  string // "t2v", "inp", "control", "camera"
	WorkflowFile  string
	Seed1         int64
	Seed2         int64
	RecordWarm    bool // true: record pass-1, seed-2, pass-2; false: pass-1 only
	BlockWorkflow string
	Precision     recordedPrecision
	Build         func(seed int64, negPrompt string) map[string]apiNode
}

const (
	wanOvergoProfile = "bf16 weights under fp32 activations (internal/latentvideo/profiles.json)"
	wanBlockIndex    = 15
	wanBlockCall     = 1
)

// wanVariants returns the full list of official Wan 2.1 workflow variants and
// ablations recorded in one ComfyUI sitting.
func wanVariants() []wanVariantSpec {
	t2vPrec := recordedPrecision{
		ComfyUIDiT:         "fp16 (wan2.1_t2v_1.3B_fp16)",
		ComfyUITextEncoder: "fp8_e4m3fn_scaled (umt5_xxl_fp8_e4m3fn_scaled)",
		ComfyUIVAE:         "bf16/fp16 (wan_2.1_vae)",
		OvergoProfile:      wanOvergoProfile,
	}
	funPrec := func(model string) recordedPrecision {
		return recordedPrecision{
			ComfyUIDiT:         "bf16 (" + model + ")",
			ComfyUITextEncoder: "fp8_e4m3fn_scaled (umt5_xxl_fp8_e4m3fn_scaled)",
			ComfyUIVAE:         "bf16/fp16 (wan_2.1_vae)",
			ComfyUICLIPVision:  "fp16 (clip_vision_h)",
			OvergoProfile:      wanOvergoProfile,
		}
	}
	return []wanVariantSpec{
		{
			Name:          "t2v-33f",
			WorkflowKind:  "t2v",
			WorkflowFile:  "text_to_video_wan.json",
			Seed1:         10101,
			Seed2:         20101,
			RecordWarm:    true,
			BlockWorkflow: "t2v",
			Precision:     t2vPrec,
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanT2VRequest("t2v-33f", 832, 480, 33, 30, seed, neg)
			},
		},
		{
			Name:         "t2v-81f",
			WorkflowKind: "t2v",
			WorkflowFile: "text_to_video_wan.json",
			Seed1:        10101,
			Seed2:        20101,
			RecordWarm:   true,
			Precision:    t2vPrec,
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanT2VRequest("t2v-81f", 832, 480, 81, 50, seed, neg)
			},
		},
		{
			Name:          "inp-published",
			WorkflowKind:  "inp",
			WorkflowFile:  "wan2.1_fun_inp.json",
			Seed1:         10201,
			Seed2:         20201,
			RecordWarm:    true,
			BlockWorkflow: "inp",
			Precision:     funPrec("wan2.1_fun_inp_1.3B_bf16"),
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanInPRequest("inp-published", true, true, true, true, seed, neg)
			},
		},
		{
			Name:         "inp-start-only",
			WorkflowKind: "inp",
			WorkflowFile: "wan2.1_fun_inp.json",
			Seed1:        10201,
			Seed2:        20201,
			RecordWarm:   true,
			Precision:    funPrec("wan2.1_fun_inp_1.3B_bf16"),
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanInPRequest("inp-start-only", false, true, true, true, seed, neg)
			},
		},
		{
			Name:         "inp-guidance-off",
			WorkflowKind: "inp",
			WorkflowFile: "wan2.1_fun_inp.json",
			Seed1:        10201,
			Seed2:        20201,
			RecordWarm:   true,
			Precision:    funPrec("wan2.1_fun_inp_1.3B_bf16"),
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanInPRequest("inp-guidance-off", true, false, false, false, seed, neg)
			},
		},
		{
			Name:         "inp-only-slg",
			WorkflowKind: "inp",
			WorkflowFile: "wan2.1_fun_inp.json",
			Seed1:        10201,
			RecordWarm:   false,
			Precision:    funPrec("wan2.1_fun_inp_1.3B_bf16"),
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanInPRequest("inp-only-slg", true, true, false, false, seed, neg)
			},
		},
		{
			Name:         "inp-only-cfg-zero-star",
			WorkflowKind: "inp",
			WorkflowFile: "wan2.1_fun_inp.json",
			Seed1:        10201,
			RecordWarm:   false,
			Precision:    funPrec("wan2.1_fun_inp_1.3B_bf16"),
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanInPRequest("inp-only-cfg-zero-star", true, false, true, false, seed, neg)
			},
		},
		{
			Name:         "inp-only-temp-attn",
			WorkflowKind: "inp",
			WorkflowFile: "wan2.1_fun_inp.json",
			Seed1:        10201,
			RecordWarm:   false,
			Precision:    funPrec("wan2.1_fun_inp_1.3B_bf16"),
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanInPRequest("inp-only-temp-attn", true, false, false, true, seed, neg)
			},
		},
		{
			Name:          "control-published",
			WorkflowKind:  "control",
			WorkflowFile:  "wan2.1_fun_control.json",
			Seed1:         10301,
			Seed2:         20301,
			RecordWarm:    true,
			BlockWorkflow: "control",
			Precision:     funPrec("wan2.1_fun_control_1.3B_bf16"),
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanControlRequest("control-published", true, true, true, seed, neg)
			},
		},
		{
			Name:         "control-guidance-off",
			WorkflowKind: "control",
			WorkflowFile: "wan2.1_fun_control.json",
			Seed1:        10301,
			Seed2:        20301,
			RecordWarm:   true,
			Precision:    funPrec("wan2.1_fun_control_1.3B_bf16"),
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanControlRequest("control-guidance-off", false, false, false, seed, neg)
			},
		},
		{
			Name:          "camera-zoom-in",
			WorkflowKind:  "camera",
			WorkflowFile:  "video_wan2.1_fun_camera_v1.1_1.3B.json",
			Seed1:         10401,
			Seed2:         20401,
			RecordWarm:    true,
			BlockWorkflow: "camera",
			Precision:     funPrec("wan2.1_fun_camera_v1.1_1.3B_bf16"),
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanCameraRequest("camera-zoom-in", "Zoom In", seed, neg)
			},
		},
		{
			Name:         "camera-pan-right",
			WorkflowKind: "camera",
			WorkflowFile: "video_wan2.1_fun_camera_v1.1_1.3B.json",
			Seed1:        10401,
			Seed2:        20401,
			RecordWarm:   true,
			Precision:    funPrec("wan2.1_fun_camera_v1.1_1.3B_bf16"),
			Build: func(seed int64, neg string) map[string]apiNode {
				return buildWanCameraRequest("camera-pan-right", "Pan Right", seed, neg)
			},
		},
	}
}

// readTemplateNegativePrompt reads node 7's negative prompt string directly
// from an official Wan workflow template JSON.
func readTemplateNegativePrompt(path string) (string, string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", "", err
	}
	var wf struct {
		Nodes []struct {
			ID            int    `json:"id"`
			Type          string `json:"type"`
			WidgetsValues []any  `json:"widgets_values"`
		} `json:"nodes"`
	}
	if err := json.Unmarshal(data, &wf); err != nil {
		return "", "", fmt.Errorf("comfy-reference: parse template %s: %w", path, err)
	}
	for _, n := range wf.Nodes {
		if n.ID == 7 && n.Type == "CLIPTextEncode" && len(n.WidgetsValues) > 0 {
			if text, ok := n.WidgetsValues[0].(string); ok && text != "" {
				return text, hashOf(data), nil
			}
		}
	}
	return "", "", fmt.Errorf("comfy-reference: template %s has no CLIPTextEncode node 7 negative prompt", path)
}

func buildWanT2VRequest(tag string, width, height, length, steps int, seed int64, neg string) map[string]apiNode {
	return map[string]apiNode{
		"37":                     {ClassType: "UNETLoader", Inputs: map[string]any{"unet_name": "wan2.1_t2v_1.3B_fp16.safetensors", "weight_dtype": "default"}},
		"38":                     {ClassType: "CLIPLoader", Inputs: map[string]any{"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
		"39":                     {ClassType: "VAELoader", Inputs: map[string]any{"vae_name": "wan_2.1_vae.safetensors"}},
		"6":                      {ClassType: "CLIPTextEncode", Inputs: map[string]any{"clip": []any{"38", 0}, "text": "a small wooden sailboat drifting across a quiet mountain lake at sunrise, gentle ripples on the water"}},
		"7":                      {ClassType: "CLIPTextEncode", Inputs: map[string]any{"clip": []any{"38", 0}, "text": neg}},
		"40":                     {ClassType: "EmptyHunyuanLatentVideo", Inputs: map[string]any{"width": width, "height": height, "length": length, "batch_size": 1}},
		"48":                     {ClassType: "ModelSamplingSD3", Inputs: map[string]any{"model": []any{"37", 0}, "shift": 8.0}},
		"3":                      {ClassType: "KSampler", Inputs: map[string]any{"model": []any{"48", 0}, "positive": []any{"6", 0}, "negative": []any{"7", 0}, "latent_image": []any{"40", 0}, "seed": seed, "steps": steps, "cfg": 6.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0}},
		"8":                      {ClassType: "VAEDecode", Inputs: map[string]any{"samples": []any{"3", 0}, "vae": []any{"39", 0}}},
		"49":                     {ClassType: "CreateVideo", Inputs: map[string]any{"images": []any{"8", 0}, "fps": 16.0}},
		"50":                     {ClassType: "SaveVideo", Inputs: map[string]any{"video": []any{"49", 0}, "filename_prefix": "overgo-wan/" + tag, "format": "auto", "codec": "auto"}},
		"overgo-save-pos":        {ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-pos", "source": []any{"6", 0}}},
		"overgo-save-neg":        {ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-neg", "source": []any{"7", 0}}},
		"overgo-save-init":       {ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-init", "source": []any{"40", 0}}},
		"overgo-save-frames-png": {ClassType: "SaveImage", Inputs: map[string]any{"images": []any{"8", 0}, "filename_prefix": "overgo-wan/" + tag + "-frame"}},
	}
}

// wireFunGuidanceChain wires the official Fun model patch chain in exact
// template order: UNETLoader -> [SLG] -> ModelSamplingSD3(5.0) -> [TempAttn] -> [CFGZeroStar].
func wireFunGuidanceChain(req map[string]apiNode, slg, cfgZeroStar, tempAttn bool) string {
	cur := "37"
	if slg {
		req["65"] = apiNode{ClassType: "SkipLayerGuidanceDiT", Inputs: map[string]any{
			"model": []any{cur, 0}, "double_layers": "9,10", "single_layers": "9,10",
			"scale": 3.0, "start_percent": 0.01, "end_percent": 0.8, "rescaling_scale": 0.0,
		}}
		cur = "65"
	}
	req["67"] = apiNode{ClassType: "ModelSamplingSD3", Inputs: map[string]any{"model": []any{cur, 0}, "shift": 5.0}}
	cur = "67"
	if tempAttn {
		req["68"] = apiNode{ClassType: "UNetTemporalAttentionMultiply", Inputs: map[string]any{
			"model": []any{cur, 0}, "self_structural": 1.0, "self_temporal": 1.0, "cross_structural": 1.2, "cross_temporal": 1.3,
		}}
		cur = "68"
	}
	if cfgZeroStar {
		req["66"] = apiNode{ClassType: "CFGZeroStar", Inputs: map[string]any{"model": []any{cur, 0}}}
		cur = "66"
	}
	return cur
}

func buildWanInPRequest(tag string, withEnd, slg, cfgZeroStar, tempAttn bool, seed int64, neg string) map[string]apiNode {
	req := map[string]apiNode{
		"37": {ClassType: "UNETLoader", Inputs: map[string]any{"unet_name": "wan2.1_fun_inp_1.3B_bf16.safetensors", "weight_dtype": "default"}},
		"38": {ClassType: "CLIPLoader", Inputs: map[string]any{"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
		"39": {ClassType: "VAELoader", Inputs: map[string]any{"vae_name": "wan_2.1_vae.safetensors"}},
		"49": {ClassType: "CLIPVisionLoader", Inputs: map[string]any{"clip_name": "clip_vision_h.safetensors"}},
		"52": {ClassType: "LoadImage", Inputs: map[string]any{"image": "overgo_wan_inp_start.png"}},
		"51": {ClassType: "CLIPVisionEncode", Inputs: map[string]any{"clip_vision": []any{"49", 0}, "image": []any{"52", 0}, "crop": "none"}},
		"6":  {ClassType: "CLIPTextEncode", Inputs: map[string]any{"clip": []any{"38", 0}, "text": "a coastal lighthouse transitioning slowly from golden sunrise to deep twilight sky, calm ocean waves"}},
		"7":  {ClassType: "CLIPTextEncode", Inputs: map[string]any{"clip": []any{"38", 0}, "text": neg}},
	}
	inpInputs := map[string]any{
		"positive": []any{"6", 0}, "negative": []any{"7", 0}, "vae": []any{"39", 0},
		"width": 480, "height": 768, "length": 81, "batch_size": 1,
		"clip_vision_output": []any{"51", 0}, "start_image": []any{"52", 0},
	}
	if withEnd {
		req["72"] = apiNode{ClassType: "LoadImage", Inputs: map[string]any{"image": "overgo_wan_inp_end.png"}}
		inpInputs["end_image"] = []any{"72", 0}
	}
	req["76"] = apiNode{ClassType: "WanFunInpaintToVideo", Inputs: inpInputs}
	modelNode := wireFunGuidanceChain(req, slg, cfgZeroStar, tempAttn)
	req["3"] = apiNode{ClassType: "KSampler", Inputs: map[string]any{
		"model": []any{modelNode, 0}, "positive": []any{"76", 0}, "negative": []any{"76", 1}, "latent_image": []any{"76", 2},
		"seed": seed, "steps": 20, "cfg": 6.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0,
	}}
	req["8"] = apiNode{ClassType: "VAEDecode", Inputs: map[string]any{"samples": []any{"3", 0}, "vae": []any{"39", 0}}}
	req["79"] = apiNode{ClassType: "CreateVideo", Inputs: map[string]any{"images": []any{"8", 0}, "fps": 16.0}}
	req["80"] = apiNode{ClassType: "SaveVideo", Inputs: map[string]any{"video": []any{"79", 0}, "filename_prefix": "overgo-wan/" + tag, "format": "auto", "codec": "auto"}}
	req["overgo-save-pos"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-pos", "source": []any{"6", 0}}}
	req["overgo-save-neg"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-neg", "source": []any{"7", 0}}}
	req["overgo-save-clipv"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-clipv", "source": []any{"51", 0}}}
	req["overgo-save-cond-pos"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-cond-pos", "source": []any{"76", 0}}}
	req["overgo-save-cond-neg"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-cond-neg", "source": []any{"76", 1}}}
	req["overgo-save-init"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-init", "source": []any{"76", 2}}}
	req["overgo-save-frames-png"] = apiNode{ClassType: "SaveImage", Inputs: map[string]any{"images": []any{"8", 0}, "filename_prefix": "overgo-wan/" + tag + "-frame"}}
	return req
}

func buildWanControlRequest(tag string, slg, cfgZeroStar, tempAttn bool, seed int64, neg string) map[string]apiNode {
	req := map[string]apiNode{
		"37": {ClassType: "UNETLoader", Inputs: map[string]any{"unet_name": "wan2.1_fun_control_1.3B_bf16.safetensors", "weight_dtype": "default"}},
		"38": {ClassType: "CLIPLoader", Inputs: map[string]any{"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
		"39": {ClassType: "VAELoader", Inputs: map[string]any{"vae_name": "wan_2.1_vae.safetensors"}},
		"49": {ClassType: "CLIPVisionLoader", Inputs: map[string]any{"clip_name": "clip_vision_h.safetensors"}},
		"52": {ClassType: "LoadImage", Inputs: map[string]any{"image": "overgo_wan_control_start.png"}},
		"51": {ClassType: "CLIPVisionEncode", Inputs: map[string]any{"clip_vision": []any{"49", 0}, "image": []any{"52", 0}, "crop": "none"}},
		"80": {ClassType: "LoadVideo", Inputs: map[string]any{"file": "overgo_wan_control_clip.mp4"}},
		"81": {ClassType: "GetVideoComponents", Inputs: map[string]any{"video": []any{"80", 0}}},
		"71": {ClassType: "Canny", Inputs: map[string]any{"image": []any{"81", 0}, "low_threshold": 0.2, "high_threshold": 0.5}},
		"6":  {ClassType: "CLIPTextEncode", Inputs: map[string]any{"clip": []any{"38", 0}, "text": "a red and white sailboat gliding across bright blue water under drifting white clouds, clear daylight"}},
		"7":  {ClassType: "CLIPTextEncode", Inputs: map[string]any{"clip": []any{"38", 0}, "text": neg}},
		"55": {ClassType: "WanFunControlToVideo", Inputs: map[string]any{
			"positive": []any{"6", 0}, "negative": []any{"7", 0}, "vae": []any{"39", 0},
			"width": 960, "height": 544, "length": 77, "batch_size": 1,
			"clip_vision_output": []any{"51", 0}, "start_image": []any{"52", 0}, "control_video": []any{"71", 0},
		}},
	}
	modelNode := wireFunGuidanceChain(req, slg, cfgZeroStar, tempAttn)
	req["3"] = apiNode{ClassType: "KSampler", Inputs: map[string]any{
		"model": []any{modelNode, 0}, "positive": []any{"55", 0}, "negative": []any{"55", 1}, "latent_image": []any{"55", 2},
		"seed": seed, "steps": 20, "cfg": 6.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0,
	}}
	req["8"] = apiNode{ClassType: "VAEDecode", Inputs: map[string]any{"samples": []any{"3", 0}, "vae": []any{"39", 0}}}
	req["79"] = apiNode{ClassType: "CreateVideo", Inputs: map[string]any{"images": []any{"8", 0}, "fps": 16.0}}
	req["78"] = apiNode{ClassType: "SaveVideo", Inputs: map[string]any{"video": []any{"79", 0}, "filename_prefix": "overgo-wan/" + tag, "format": "auto", "codec": "auto"}}
	req["overgo-save-canny"] = apiNode{ClassType: "SaveImage", Inputs: map[string]any{"images": []any{"71", 0}, "filename_prefix": "overgo-wan/" + tag + "-canny"}}
	req["overgo-save-pos"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-pos", "source": []any{"6", 0}}}
	req["overgo-save-neg"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-neg", "source": []any{"7", 0}}}
	req["overgo-save-clipv"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-clipv", "source": []any{"51", 0}}}
	req["overgo-save-cond-pos"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-cond-pos", "source": []any{"55", 0}}}
	req["overgo-save-cond-neg"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-cond-neg", "source": []any{"55", 1}}}
	req["overgo-save-init"] = apiNode{ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-init", "source": []any{"55", 2}}}
	req["overgo-save-frames-png"] = apiNode{ClassType: "SaveImage", Inputs: map[string]any{"images": []any{"8", 0}, "filename_prefix": "overgo-wan/" + tag + "-frame"}}
	return req
}

func buildWanCameraRequest(tag, pose string, seed int64, neg string) map[string]apiNode {
	return map[string]apiNode{
		"37": {ClassType: "UNETLoader", Inputs: map[string]any{"unet_name": "wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors", "weight_dtype": "default"}},
		"38": {ClassType: "CLIPLoader", Inputs: map[string]any{"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
		"39": {ClassType: "VAELoader", Inputs: map[string]any{"vae_name": "wan_2.1_vae.safetensors"}},
		"49": {ClassType: "CLIPVisionLoader", Inputs: map[string]any{"clip_name": "clip_vision_h.safetensors"}},
		"52": {ClassType: "LoadImage", Inputs: map[string]any{"image": "overgo_wan_camera_start.png"}},
		"51": {ClassType: "CLIPVisionEncode", Inputs: map[string]any{"clip_vision": []any{"49", 0}, "image": []any{"52", 0}, "crop": "none"}},
		"57": {ClassType: "WanCameraEmbedding", Inputs: map[string]any{
			"camera_pose": pose, "width": 832, "height": 480, "length": 81, "speed": 1.0,
			"fx": 0.5, "fy": 0.5, "cx": 0.5, "cy": 0.5,
		}},
		"6": {ClassType: "CLIPTextEncode", Inputs: map[string]any{"clip": []any{"38", 0}, "text": "a peaceful alpine valley with a red wooden barn beside a winding river and pine trees under soft morning clouds"}},
		"7": {ClassType: "CLIPTextEncode", Inputs: map[string]any{"clip": []any{"38", 0}, "text": neg}},
		"56": {ClassType: "WanCameraImageToVideo", Inputs: map[string]any{
			"positive": []any{"6", 0}, "negative": []any{"7", 0}, "vae": []any{"39", 0},
			"width": []any{"57", 1}, "height": []any{"57", 2}, "length": []any{"57", 3}, "batch_size": 1,
			"clip_vision_output": []any{"51", 0}, "start_image": []any{"52", 0}, "camera_conditions": []any{"57", 0},
		}},
		"54":                     {ClassType: "ModelSamplingSD3", Inputs: map[string]any{"model": []any{"37", 0}, "shift": 8.0}},
		"3":                      {ClassType: "KSampler", Inputs: map[string]any{"model": []any{"54", 0}, "positive": []any{"56", 0}, "negative": []any{"56", 1}, "latent_image": []any{"56", 2}, "seed": seed, "steps": 20, "cfg": 6.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0}},
		"8":                      {ClassType: "VAEDecode", Inputs: map[string]any{"samples": []any{"3", 0}, "vae": []any{"39", 0}}},
		"58":                     {ClassType: "CreateVideo", Inputs: map[string]any{"images": []any{"8", 0}, "fps": 16.0}},
		"59":                     {ClassType: "SaveVideo", Inputs: map[string]any{"video": []any{"58", 0}, "filename_prefix": "overgo-wan/" + tag, "format": "auto", "codec": "auto"}},
		"overgo-save-pos":        {ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-pos", "source": []any{"6", 0}}},
		"overgo-save-neg":        {ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-neg", "source": []any{"7", 0}}},
		"overgo-save-clipv":      {ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-clipv", "source": []any{"51", 0}}},
		"overgo-save-camera":     {ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-camera", "source": []any{"57", 0}}},
		"overgo-save-cond-pos":   {ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-cond-pos", "source": []any{"56", 0}}},
		"overgo-save-cond-neg":   {ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-cond-neg", "source": []any{"56", 1}}},
		"overgo-save-init":       {ClassType: "OvergoSaveTensor", Inputs: map[string]any{"prefix": tag + "-init", "source": []any{"56", 2}}},
		"overgo-save-frames-png": {ClassType: "SaveImage", Inputs: map[string]any{"images": []any{"8", 0}, "filename_prefix": "overgo-wan/" + tag + "-frame"}},
	}
}

// attachWanBlockCapture inserts OvergoCaptureWanBlock immediately before
// KSampler's model input and removes redundant PNG/video saves so the block
// capture verifies exact latent agreement while capturing block_index call 1.
func attachWanBlockCapture(req map[string]apiNode, prefix string) error {
	ks, ok := req["3"]
	if !ok {
		return errors.New("comfy-reference: Wan request has no KSampler node 3")
	}
	modelInput := ks.Inputs["model"]
	req["overgo-block-capture"] = apiNode{
		ClassType: "OvergoCaptureWanBlock",
		Inputs: map[string]any{
			"model":       modelInput,
			"block_index": wanBlockIndex,
			"call_index":  wanBlockCall,
			"prefix":      prefix,
		},
	}
	ks.Inputs["model"] = []any{"overgo-block-capture", 0}
	req["3"] = ks
	return nil
}

// recordedLatentTensorSHA256 hashes the raw latent_tensor payload inside node
// 3's saved .latent safetensors file, ignoring ComfyUI's embedded prompt
// metadata header so an instrumented block-capture run compares bit-for-bit
// against its uninstrumented pass-1 latent.
func recordedLatentTensorSHA256(runDir, slug string, taken recording) (string, error) {
	for _, f := range taken.Files {
		if f.Node != latentSaver("3") || f.Kind != "latents" {
			continue
		}
		source, err := safetensors.OpenFile(filepath.Join(runDir, slug, f.Name))
		if err != nil {
			return "", err
		}
		defer source.Close()
		tensor, ok := source.Tensors["latent_tensor"]
		if !ok {
			return "", fmt.Errorf("%s holds no latent_tensor", f.Name)
		}
		hasher := sha256.New()
		if _, err := io.Copy(hasher, tensor.Reader()); err != nil {
			return "", err
		}
		return hex.EncodeToString(hasher.Sum(nil)), nil
	}
	return "", errors.New("recording holds no sampler 3 latent")
}

// driverVersion is the GPU driver's version in its report, the word of it that begins with a digit, as 620.85.02 in
// "... Kernel Module for x86_64  620.85.02  Release Build"; empty where the report holds none.
func driverVersion(report string) string {
	words := strings.Fields(report)
	if at := slices.IndexFunc(words, func(word string) bool { return word[0] >= '0' && word[0] <= '9' }); at >= 0 {
		return words[at]
	}
	return ""
}

// recordWanSitting records all four official Wan workflows, their ablations,
// warm repeats, second seeds, and DiT block captures in a single ComfyUI
// sitting under one quiet-machine hold. A sitting's receipts and files are kept
// under the machine it ran on (host-os-arch, as runrecord.ThisMachine names it), in
// recordings/<machine>/<run> of the fixture and <machine>/<run> of dataOut, apart
// from another machine's; the Windows sitting of 2026-12-01 named none, and its
// receipts and files stay in recordings/<run> and <run>. The folder names the GPU driver too, since a time under one
// is no reference for another's; the Linux sitting of 2026-12-15, under 615.78.08, named none. modelsRoot is the folder
// of the models ComfyUI loads, where a cold run finds the recipe's files.
func recordWanSitting(ctx context.Context, fixtureDir, dataOut, modelsRoot, server, installDir string, recipe modelartifact.LocalImport, filter []string, out io.Writer) error {
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return err
	}
	folder := machine.Host + "-" + machine.OS + "-" + machine.Arch
	if version := driverVersion(devicelibraries.DriverReport()); version != "" {
		folder += "-" + version
	}
	receipts, dataOut := filepath.Join(fixtureDir, "recordings", folder), filepath.Join(dataOut, folder)
	baseRec := recorder{recipe: recipe, server: server, install: installDir, out: dataOut, poll: time.Second, output: out}
	releaseQuiet, _, err := baseRec.holdQuietMachine(ctx)
	if err != nil {
		return err
	}
	defer func() { _ = releaseQuiet() }()

	variants := wanVariants()
	for _, spec := range variants {
		if len(filter) > 0 && !slices.Contains(filter, spec.Name) {
			continue
		}
		neg, wfHash, err := readTemplateNegativePrompt(filepath.Join(fixtureDir, spec.WorkflowFile))
		if err != nil {
			return err
		}
		type passJob struct {
			run  string
			seed int64
			cold string
		}
		jobs := []passJob{{run: "pass-1", seed: spec.Seed1}}
		if spec.RecordWarm {
			// Run seed-2 between pass-1 and pass-2 so ComfyUI's prompt cache does
			// not return pass-1's cached KSampler output on pass-2 while keeping
			// the models warm in VRAM and pass-1/pass-2 requests identical.
			// The cold run is last: it has ComfyUI give up what the others kept warm.
			jobs = append(jobs,
				passJob{run: "seed-2", seed: spec.Seed2},
				passJob{run: "pass-2", seed: spec.Seed1},
				passJob{run: "cold", seed: spec.Seed1, cold: filepath.Join(modelsRoot, recipe.Name)},
			)
		}
		var pass1Latent string
		for _, job := range jobs {
			receiptDir := filepath.Join(receipts, job.run)
			receiptFile := filepath.Join(receiptDir, spec.Name+".json")
			_, recorded, statErr := pathidentity.Present(receiptFile)
			if statErr != nil {
				return statErr
			}
			if recorded {
				fmt.Fprintf(out, "comfy-reference: skipping existing %s/%s\n", job.run, spec.Name)
				if job.run == "pass-1" {
					var existing recording
					if err := readJSON(receiptFile, &existing); err != nil {
						return fmt.Errorf("wan %s/%s existing receipt: %w", job.run, spec.Name, err)
					}
					pass1Latent, err = recordedLatentTensorSHA256(filepath.Join(dataOut, job.run), spec.Name, existing)
					if err != nil {
						return fmt.Errorf("wan %s/%s existing latent tensor hash: %w", job.run, spec.Name, err)
					}
				}
				continue
			}
			rec := recorder{
				recipe:     recipe,
				server:     server,
				install:    installDir,
				out:        filepath.Join(dataOut, job.run),
				receiptOut: receiptDir,
				latents:    []string{"3"},
				poll:       time.Second,
				skipQuiet:  true,
				output:     out,
				cold:       job.cold,
			}
			prec := spec.Precision
			req := spec.Build(job.seed, neg)
			fmt.Fprintf(out, "comfy-reference: recording wan %s/%s (seed=%d)...\n", job.run, spec.Name, job.seed)
			taken, err := rec.recordAPIRequest(ctx, spec.Name, spec.WorkflowFile, wfHash, &prec, req)
			if err != nil {
				return fmt.Errorf("wan %s/%s: %w", job.run, spec.Name, err)
			}
			if job.run == "pass-1" {
				pass1Latent, err = recordedLatentTensorSHA256(filepath.Join(dataOut, job.run), spec.Name, taken)
				if err != nil {
					return fmt.Errorf("wan %s/%s latent tensor hash: %w", job.run, spec.Name, err)
				}
			}
			fmt.Fprintf(out, "comfy-reference: recorded wan %s/%s (%s)\n", job.run, spec.Name, taken.summary())
		}
		if spec.BlockWorkflow != "" {
			if err := recordWanBlock(ctx, fixtureDir, dataOut, server, installDir, recipe, spec, neg, wfHash, pass1Latent, out); err != nil {
				return err
			}
		}
	}
	return nil
}

func recordWanBlock(ctx context.Context, fixtureDir, dataOut, server, installDir string, recipe modelartifact.LocalImport, spec wanVariantSpec, neg, wfHash, wantLatent string, out io.Writer) error {
	blockReceipt := filepath.Join(fixtureDir, "blocks", spec.BlockWorkflow+".json")
	_, recorded, err := pathidentity.Present(blockReceipt)
	if err != nil {
		return err
	}
	if recorded {
		fmt.Fprintf(out, "comfy-reference: skipping existing block %s\n", spec.BlockWorkflow)
		return nil
	}
	prefix := "block-" + spec.BlockWorkflow
	req := spec.Build(spec.Seed1, neg)
	if err := attachWanBlockCapture(req, prefix); err != nil {
		return err
	}
	// Write temporary block run receipt under dataOut/block-runs so only the
	// structured block capture receipt is tracked in fixtures/comfy/wan-official/blocks/.
	// Remove any partial previous block run when the final block receipt is absent.
	blockRunDir := filepath.Join(dataOut, "block-runs")
	// What an earlier run left would be read as this one's.
	if err := errors.Join(os.RemoveAll(filepath.Join(blockRunDir, prefix+".json")), os.RemoveAll(filepath.Join(blockRunDir, prefix))); err != nil {
		return err
	}
	rec := recorder{
		recipe:     recipe,
		server:     server,
		install:    installDir,
		out:        blockRunDir,
		receiptOut: blockRunDir,
		latents:    []string{"3"},
		poll:       time.Second,
		skipQuiet:  true,
		output:     out,
	}
	prec := spec.Precision
	fmt.Fprintf(out, "comfy-reference: capturing wan block %s (block=%d call=%d)...\n", spec.BlockWorkflow, wanBlockIndex, wanBlockCall)
	taken, err := rec.recordAPIRequest(ctx, "block-"+spec.BlockWorkflow, spec.WorkflowFile, wfHash, &prec, req)
	if err != nil {
		return fmt.Errorf("wan block %s: %w", spec.BlockWorkflow, err)
	}
	gotLatent, err := recordedLatentTensorSHA256(blockRunDir, "block-"+spec.BlockWorkflow, taken)
	if err != nil {
		return fmt.Errorf("wan block %s latent tensor hash: %w", spec.BlockWorkflow, err)
	}
	if wantLatent != "" && gotLatent != wantLatent {
		return fmt.Errorf("wan block %s: block capture latent tensor %s != pass-1 latent tensor %s", spec.BlockWorkflow, gotLatent, wantLatent)
	}
	srcDir := filepath.Join(installDir, "output", "overgo-wan")
	sfBytes, err := os.ReadFile(filepath.Join(srcDir, prefix+".safetensors"))
	if err != nil {
		return fmt.Errorf("wan block %s: read safetensors: %w", spec.BlockWorkflow, err)
	}
	metaBytes, err := os.ReadFile(filepath.Join(srcDir, prefix+".meta.json"))
	if err != nil {
		return fmt.Errorf("wan block %s: read meta json: %w", spec.BlockWorkflow, err)
	}
	var meta struct {
		BlockIndex   int                       `json:"block_index"`
		CallIndex    int                       `json:"call_index"`
		CondOrUncond []int                     `json:"cond_or_uncond"`
		GridSizes    []int                     `json:"grid_sizes"`
		WeightDType  string                    `json:"weight_dtype"`
		Tensors      map[string]wanBlockTensor `json:"tensors"`
	}
	if err := json.Unmarshal(metaBytes, &meta); err != nil {
		return fmt.Errorf("wan block %s: parse meta json: %w", spec.BlockWorkflow, err)
	}
	blocksDataDir := filepath.Join(dataOut, "blocks")
	if err := os.MkdirAll(blocksDataDir, 0o755); err != nil {
		return err
	}
	sfName := spec.BlockWorkflow + ".safetensors"
	if err := os.WriteFile(filepath.Join(blocksDataDir, sfName), sfBytes, fixtureMode); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(blockReceipt), 0o755); err != nil {
		return err
	}
	capture := wanBlockCapture{
		Workflow:          spec.BlockWorkflow,
		WorkflowFile:      spec.WorkflowFile,
		WorkflowSHA256:    wfHash,
		Recording:         filepath.ToSlash(filepath.Join(wanOfficialFixture, "recordings", "pass-1", spec.Name+".json")),
		BlockIndex:        meta.BlockIndex,
		CallIndex:         meta.CallIndex,
		CondOrUncond:      meta.CondOrUncond,
		GridSizes:         meta.GridSizes,
		WeightDType:       strings.TrimSpace(meta.WeightDType),
		SafetensorsFile:   sfName,
		SafetensorsSHA256: hashOf(sfBytes),
		SafetensorsBytes:  len(sfBytes),
		LatentSHA256:      gotLatent,
		Tensors:           meta.Tensors,
	}
	if err := jsonfile.Write(blockReceipt, capture, fixtureMode); err != nil {
		return err
	}
	fmt.Fprintf(out, "comfy-reference: captured wan block %s (%d bytes, latent=%s)\n", spec.BlockWorkflow, len(sfBytes), gotLatent[:12])
	return nil
}
