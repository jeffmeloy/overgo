package latentvideo

import (
	"fmt"
	"os"
	"path/filepath"

	"overgo/internal/artifact"
)

// OfficialPresetInP names the official ComfyUI Wan 2.1 Fun 1.3B InP preset.
const OfficialPresetInP = "wan-fun-inp"

const (
	officialT2VRel        = "diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors"
	officialInPRel        = "diffusion_models/wan2.1_fun_inp_1.3B_bf16.safetensors"
	officialControlRel    = "diffusion_models/wan2.1_fun_control_1.3B_bf16.safetensors"
	officialCameraRel     = "diffusion_models/wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors"
	officialUMT5Rel       = "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
	officialVAERel        = "vae/wan_2.1_vae.safetensors"
	officialCLIPVisionRel = "clip_vision/clip_vision_h.safetensors"
)

func regularFileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

// IsWanOfficial recognizes ComfyUI's repackaged Wan 2.1 1.3B directory layout
// (vae/wan_2.1_vae.safetensors, text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors,
// and at least one diffusion_models/wan2.1_*.safetensors checkpoint).
func IsWanOfficial(path string) bool {
	if !regularFileExists(filepath.Join(path, filepath.FromSlash(officialVAERel))) ||
		!regularFileExists(filepath.Join(path, filepath.FromSlash(officialUMT5Rel))) {
		return false
	}
	return officialDefaultDenoiser(path) != ""
}

// HasOfficialInP reports whether path is an official Wan directory holding the
// Wan 2.1 Fun 1.3B InP checkpoint and CLIP Vision H encoder.
func HasOfficialInP(path string) bool {
	return IsWanOfficial(path) &&
		regularFileExists(filepath.Join(path, filepath.FromSlash(officialInPRel))) &&
		regularFileExists(filepath.Join(path, filepath.FromSlash(officialCLIPVisionRel)))
}

func officialDefaultDenoiser(path string) string {
	for _, rel := range []string{officialT2VRel, officialInPRel, officialControlRel, officialCameraRel} {
		candidate := filepath.Join(path, filepath.FromSlash(rel))
		if regularFileExists(candidate) {
			return candidate
		}
	}
	return ""
}

func wanRequestUsesInP(request WanRequest) bool {
	return request.Preset == OfficialPresetInP ||
		request.StartImage != (artifact.ID{}) ||
		request.EndImage != (artifact.ID{}) ||
		(request.Conditioning != nil && request.Conditioning.Mode == WanConditioningInP)
}

type wanArtifacts struct {
	denoiserPath    string
	vaePath         string
	textEncoderPath string
	tokenizerDir    string
	clipVisionPath  string
	mode            WanConditioningMode
}

func resolveWanArtifacts(path string, request WanRequest) (wanArtifacts, error) {
	if !IsWanOfficial(path) {
		if wanRequestUsesInP(request) && request.Conditioning == nil {
			return wanArtifacts{}, fmt.Errorf("latent video: %s does not hold Wan2.1-Fun-1.3B-InP", path)
		}
		return wanArtifacts{
			denoiserPath:    path,
			vaePath:         AutoencoderWeights(path),
			textEncoderPath: filepath.Join(path, wanEncoderCheckpoint),
			tokenizerDir:    filepath.Join(path, filepath.FromSlash(wanTokenizerDir)),
		}, nil
	}
	art := wanArtifacts{
		vaePath:         filepath.Join(path, filepath.FromSlash(officialVAERel)),
		textEncoderPath: filepath.Join(path, filepath.FromSlash(officialUMT5Rel)),
	}
	if wanRequestUsesInP(request) {
		if !HasOfficialInP(path) {
			return wanArtifacts{}, fmt.Errorf("latent video: %s is missing Wan2.1-Fun-1.3B-InP or clip_vision_h", path)
		}
		art.denoiserPath = filepath.Join(path, filepath.FromSlash(officialInPRel))
		art.clipVisionPath = filepath.Join(path, filepath.FromSlash(officialCLIPVisionRel))
		art.mode = WanConditioningInP
		return art, nil
	}
	art.denoiserPath = officialDefaultDenoiser(path)
	if art.denoiserPath == "" {
		return wanArtifacts{}, fmt.Errorf("latent video: %s holds no official Wan diffusion checkpoint", path)
	}
	return art, nil
}
