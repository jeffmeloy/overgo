package latentvideo

import (
	"fmt"
	"os"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
)

// OfficialPresetInP names the official ComfyUI Wan 2.1 Fun 1.3B InP preset.
const OfficialPresetInP = "wan-fun-inp"

// OfficialPresetControl names the official ComfyUI Wan 2.1 Fun 1.3B Control preset.
const OfficialPresetControl = "wan-fun-control"

// OfficialPresetCamera names the official ComfyUI Wan 2.1 Fun 1.3B Camera preset.
const OfficialPresetCamera = "wan-fun-camera"

const (
	officialT2VRel        = "diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors"
	officialInPRel        = "diffusion_models/wan2.1_fun_inp_1.3B_bf16.safetensors"
	officialControlRel    = "diffusion_models/wan2.1_fun_control_1.3B_bf16.safetensors"
	officialCameraRel     = "diffusion_models/wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors"
	officialUMT5Rel       = "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
	officialVAERel        = "vae/wan_2.1_vae.safetensors"
	officialCLIPVisionRel = "clip_vision/clip_vision_h.safetensors"
	officialDepthRel      = "depth/depth_anything_v2_vits.pth"
	siblingDepthDir       = "depth-anything-v2-small"
	depthCheckpointName   = "depth_anything_v2_vits.pth"
	wanDepthResolution    = 512
)

// regularFileExists says a file stands at path, and notes the asking as a read of the data root (dataroot.ReadPath): a
// layout probed and found without one of its files is held by that file's absence, so the file's coming owes the run
// again. Probes of an official Wan layout had noted nothing, and a checkpoint added later left credit carried (SQA-925).
func regularFileExists(path string) bool {
	info, err := os.Stat(dataroot.ReadPath(path))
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

func hasOfficialConditioned(path, checkpointRel string) bool {
	return IsWanOfficial(path) &&
		regularFileExists(filepath.Join(path, filepath.FromSlash(checkpointRel))) &&
		regularFileExists(filepath.Join(path, filepath.FromSlash(officialCLIPVisionRel)))
}

// HasOfficialInP reports whether path is an official Wan directory holding the
// Wan 2.1 Fun 1.3B InP checkpoint and CLIP Vision H encoder.
func HasOfficialInP(path string) bool { return hasOfficialConditioned(path, officialInPRel) }

// HasOfficialControl reports whether path is an official Wan directory holding
// the Wan 2.1 Fun 1.3B Control checkpoint and CLIP Vision H encoder.
func HasOfficialControl(path string) bool { return hasOfficialConditioned(path, officialControlRel) }

// HasOfficialCamera reports whether path is an official Wan directory holding
// the Wan 2.1 Fun 1.3B Camera checkpoint and CLIP Vision H encoder.
func HasOfficialCamera(path string) bool { return hasOfficialConditioned(path, officialCameraRel) }

func officialDepthModelPath(path string) string {
	local := dataroot.ReadPath(filepath.Join(path, filepath.FromSlash(officialDepthRel)))
	if regularFileExists(local) {
		return local
	}
	return dataroot.ReadPath(filepath.Join(filepath.Dir(path), siblingDepthDir, depthCheckpointName))
}

// OfficialModelFile names a weight file used by an official ComfyUI Wan model.
type OfficialModelFile struct {
	Path string
	Name string
	// Related identifies an optional, independently loaded checkpoint.
	Related bool
}

// OfficialModelFiles returns the diffusion checkpoint(s) and CLIP Vision
// encoder present in an official Wan directory so standalone Wan 2.1 Fun
// directories (InP, Control, Camera) each carry a distinct weight identity.
func OfficialModelFiles(path string) []OfficialModelFile {
	var files []OfficialModelFile
	for _, entry := range []struct{ rel, name string }{
		{officialT2VRel, "denoiser/t2v"},
		{officialInPRel, "denoiser/fun_inp"},
		{officialControlRel, "denoiser/fun_control"},
		{officialCameraRel, "denoiser/fun_camera"},
		{officialCLIPVisionRel, "clip_vision/weights"},
	} {
		candidate := filepath.Join(path, filepath.FromSlash(entry.rel))
		if regularFileExists(candidate) {
			files = append(files, OfficialModelFile{Path: candidate, Name: entry.name})
		}
	}
	// Only a control request with a source clip runs the depth model.
	// A tensor-form request can still run without the checkpoint.
	if HasOfficialControl(path) {
		if depth := officialDepthModelPath(path); regularFileExists(depth) {
			files = append(files, OfficialModelFile{Path: depth, Name: "depth/weights", Related: true})
		}
	}
	return files
}

// officialExclusivePreset returns the official Fun preset name when path holds
// exactly one conditioned Wan 2.1 Fun checkpoint and no T2V checkpoint.
func officialExclusivePreset(path string) string {
	if regularFileExists(filepath.Join(path, filepath.FromSlash(officialT2VRel))) {
		return ""
	}
	var matched string
	for _, entry := range []struct{ rel, preset string }{
		{officialInPRel, OfficialPresetInP},
		{officialControlRel, OfficialPresetControl},
		{officialCameraRel, OfficialPresetCamera},
	} {
		if hasOfficialConditioned(path, entry.rel) {
			if matched != "" {
				return ""
			}
			matched = entry.preset
		}
	}
	return matched
}

func officialPresetMode(preset string) WanConditioningMode {
	switch preset {
	case OfficialPresetInP:
		return WanConditioningInP
	case OfficialPresetControl:
		return WanConditioningControl
	case OfficialPresetCamera:
		return WanConditioningCamera
	default:
		return ""
	}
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

func wanRequestMode(request WanRequest) WanConditioningMode {
	if request.Conditioning != nil && request.Conditioning.Mode != "" {
		return request.Conditioning.Mode
	}
	if request.Preset == OfficialPresetCamera || request.CameraMove != "" {
		return WanConditioningCamera
	}
	if request.Preset == OfficialPresetControl ||
		request.SourceClip != (artifact.ID{}) ||
		request.ControlClip != (artifact.ID{}) {
		return WanConditioningControl
	}
	if request.Preset == OfficialPresetInP ||
		request.StartImage != (artifact.ID{}) ||
		request.EndImage != (artifact.ID{}) {
		return WanConditioningInP
	}
	return ""
}

type wanArtifacts struct {
	denoiserPath    string
	vaePath         string
	textEncoderPath string
	tokenizerDir    string
	clipVisionPath  string
	depthModelPath  string
	mode            WanConditioningMode
}

func resolveWanArtifacts(path string, request WanRequest) (wanArtifacts, error) {
	mode := wanRequestMode(request)
	if !IsWanOfficial(path) {
		if mode != "" && request.Conditioning == nil {
			return wanArtifacts{}, fmt.Errorf("latent video: %s does not hold official Wan 2.1 Fun (%s)", path, mode)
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
	if mode == "" {
		mode = officialPresetMode(officialExclusivePreset(path))
	}
	switch mode {
	case WanConditioningInP, WanConditioningControl, WanConditioningCamera:
		rel := officialInPRel
		switch mode {
		case WanConditioningControl:
			rel = officialControlRel
		case WanConditioningCamera:
			rel = officialCameraRel
		}
		if !hasOfficialConditioned(path, rel) {
			return wanArtifacts{}, fmt.Errorf("latent video: %s is missing official Wan %s checkpoint or clip_vision_h", path, mode)
		}
		art.denoiserPath = filepath.Join(path, filepath.FromSlash(rel))
		art.clipVisionPath = filepath.Join(path, filepath.FromSlash(officialCLIPVisionRel))
		art.mode = mode
		if mode == WanConditioningControl && request.SourceClip != (artifact.ID{}) {
			art.depthModelPath = officialDepthModelPath(path)
		}
		return art, nil
	}
	art.denoiserPath = officialDefaultDenoiser(path)
	if art.denoiserPath == "" {
		return wanArtifacts{}, fmt.Errorf("latent video: %s holds no official Wan diffusion checkpoint", path)
	}
	return art, nil
}
