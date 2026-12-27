package mediacapability

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/latentvideo"
	"overgo/internal/modelrecipe"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestStandaloneWanFunDirectoriesResolveDistinctIdentitiesAndDefaults verifies
// that standalone Wan2.1-Fun-1.3B-{InP,Control,Camera} directories inventory
// their own diffusion checkpoints into distinct content-addressed model IDs and
// lift a small verified request through PersonRequest to each model's official
// served geometry and step count.
func TestStandaloneWanFunDirectoriesResolveDistinctIdentitiesAndDefaults(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name, checkpoint                             string
		inChannels                                   int
		wantWidth, wantHeight, wantFrames, wantSteps int
	}{
		{"Wan2.1-Fun-1.3B-InP", "wan2.1_fun_inp_1.3B_bf16.safetensors", 36, 480, 768, 81, 20},
		{"Wan2.1-Fun-1.3B-Control", "wan2.1_fun_control_1.3B_bf16.safetensors", 48, 960, 544, 77, 20},
		{"Wan2.1-Fun-1.3B-Camera", "wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors", 36, 832, 480, 81, 20},
	}
	seenIDs := map[artifact.ID]string{}
	for index, tc := range cases {
		dir := filepath.Join(t.TempDir(), tc.name)
		for _, sub := range []string{"diffusion_models", "text_encoders", "vae", "clip_vision"} {
			testcheck.NoError(t, os.MkdirAll(filepath.Join(dir, sub), 0o755))
		}
		patch := make([]float32, 128*tc.inChannels*1*2*2)
		patch[0] = float32(index + 1)
		testcheck.NoError(t, safetensors.Save(
			filepath.Join(dir, "diffusion_models", tc.checkpoint),
			map[string][]float32{
				"patch_embedding.weight":           patch,
				"head.head.weight":                 make([]float32, 64*128),
				"blocks.0.modulation":              make([]float32, 6*128),
				"blocks.0.ffn.0.weight":            make([]float32, 256*128),
				"blocks.0.self_attn.q.weight":      make([]float32, 128*128),
				"blocks.0.cross_attn.k_img.weight": make([]float32, 128*128),
				"text_embedding.0.weight":          make([]float32, 128*16),
				"time_embedding.0.weight":          make([]float32, 128*16),
			},
			map[string][]int{
				"patch_embedding.weight":           {128, tc.inChannels, 1, 2, 2},
				"head.head.weight":                 {64, 128},
				"blocks.0.modulation":              {1, 6, 128},
				"blocks.0.ffn.0.weight":            {256, 128},
				"blocks.0.self_attn.q.weight":      {128, 128},
				"blocks.0.cross_attn.k_img.weight": {128, 128},
				"text_embedding.0.weight":          {128, 16},
				"time_embedding.0.weight":          {128, 16},
			},
			nil,
		))
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), []byte("umt5"), 0o600))
		testcheck.NoError(t, safetensors.Save(filepath.Join(dir, "vae", "wan_2.1_vae.safetensors"), map[string][]float32{"w": {1}}, map[string][]int{"w": {1}}, nil))
		testcheck.NoError(t, safetensors.Save(filepath.Join(dir, "clip_vision", "clip_vision_h.safetensors"), map[string][]float32{"w": {1}}, map[string][]int{"w": {1}}, nil))

		source := testcheck.Must(resolveVideoSource(t.Context(), dir, nil))(t)
		modelID := source.Inventory.Manifest.ID
		if prev, dup := seenIDs[modelID]; dup {
			t.Fatalf("%s shared model ID %s with %s", tc.name, modelID, prev)
		}
		seenIDs[modelID] = tc.name
		// A source clip uses an optional depth encoder. Its identity
		// follows its bytes independently of the activated denoiser.
		const depth = "depth_anything_v2_vits.pth"
		sibling := filepath.Join(filepath.Dir(dir), "depth-anything-v2-small", depth)
		local := filepath.Join(dir, "depth", depth)
		writeDepth := func(path, value string) Source {
			t.Helper()
			testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
			testcheck.NoError(t, os.WriteFile(path, testutil.TorchTensor(t, "weight", value), 0600))
			got := testcheck.Must(resolveVideoSource(t.Context(), dir, nil))(t)
			if got.Inventory.Manifest.ID != modelID {
				t.Fatal("conditional depth input changed the active generator")
			}
			return got
		}
		with := writeDepth(sibling, "\x00\x00\x80\x3f")
		if latentvideo.HasOfficialControl(dir) {
			if len(with.Related) != 1 || !slices.Contains(runrecord.LoadFiles(with.Related...), sibling) {
				t.Fatal("the dropped load omitted the sibling depth encoder")
			}
			replaced := writeDepth(sibling, "\x00\x00\x00\x40")
			if replaced.Related[0].Manifest.ID == with.Related[0].Manifest.ID {
				t.Error("changed depth bytes retained their inventory")
			}
			preferred := writeDepth(local, "\x00\x00\x80\x3f")
			if !slices.Equal(runrecord.LoadFiles(preferred.Related...), []string{local}) || preferred.Related[0].Manifest.ID != with.Related[0].Manifest.ID {
				t.Error("local depth weights did not displace their sibling")
			}
		} else if len(with.Related) != 0 {
			t.Error("a non-control model acquired a depth encoder")
		}

		profile := testcheck.Must(latentvideo.ResolveProfile(dir))(t)
		if profile.Generation.Width != tc.wantWidth || profile.Generation.Height != tc.wantHeight ||
			profile.Generation.Frames != tc.wantFrames || profile.Generation.Steps != tc.wantSteps {
			t.Fatalf("%s profile = %dx%d %df %d steps, want %dx%d %df %d steps",
				tc.name, profile.Generation.Width, profile.Generation.Height, profile.Generation.Frames, profile.Generation.Steps,
				tc.wantWidth, tc.wantHeight, tc.wantFrames, tc.wantSteps)
		}

		sized, lifted, err := PersonRequest(modelrecipe.ModuleLatentVideoPrepare, dir, `{"prompt":"a sailboat","width":64,"height":64,"frames":5,"steps":2,"seed":2026}`)
		testcheck.NoError(t, err)
		if !lifted {
			t.Fatalf("%s PersonRequest did not lift small verified request", tc.name)
		}
		var req latentvideo.WanRequest
		testcheck.NoError(t, json.Unmarshal([]byte(sized), &req))
		if req.Width != tc.wantWidth || req.Height != tc.wantHeight || req.Frames != tc.wantFrames || req.Steps != tc.wantSteps {
			t.Fatalf("%s PersonRequest = %dx%d %df %d steps, want %dx%d %df %d steps",
				tc.name, req.Width, req.Height, req.Frames, req.Steps,
				tc.wantWidth, tc.wantHeight, tc.wantFrames, tc.wantSteps)
		}
	}

	// A multi-checkpoint wan-official directory holds all four checkpoints in
	// one diffusion_models/ directory with identical tensor names; each must
	// inventory under its own component namespace without colliding.
	shared := filepath.Join(t.TempDir(), "wan-official")
	for _, sub := range []string{"diffusion_models", "text_encoders", "vae", "clip_vision"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(shared, sub), 0o755))
	}
	for index, checkpoint := range []string{
		"wan2.1_t2v_1.3B_fp16.safetensors",
		"wan2.1_fun_inp_1.3B_bf16.safetensors",
		"wan2.1_fun_control_1.3B_bf16.safetensors",
		"wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors",
	} {
		patch := make([]float32, 128*16*1*2*2)
		patch[0] = float32(index + 1)
		testcheck.NoError(t, safetensors.Save(
			filepath.Join(shared, "diffusion_models", checkpoint),
			map[string][]float32{"blocks.0.self_attn.q.weight": make([]float32, 128*128), "patch_embedding.weight": patch},
			map[string][]int{"blocks.0.self_attn.q.weight": {128, 128}, "patch_embedding.weight": {128, 16, 1, 2, 2}},
			nil,
		))
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(shared, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), []byte("umt5"), 0o600))
	testcheck.NoError(t, safetensors.Save(filepath.Join(shared, "vae", "wan_2.1_vae.safetensors"), map[string][]float32{"w": {1}}, map[string][]int{"w": {1}}, nil))
	testcheck.NoError(t, safetensors.Save(filepath.Join(shared, "clip_vision", "clip_vision_h.safetensors"), map[string][]float32{"w": {1}}, map[string][]int{"w": {1}}, nil))
	sharedSource := testcheck.Must(resolveVideoSource(t.Context(), shared, nil))(t)
	for _, namespace := range []string{"denoiser/t2v", "denoiser/fun_inp", "denoiser/fun_control", "denoiser/fun_camera"} {
		if _, ok := sharedSource.Inventory.TensorInventory.Tensor(namespace + "/blocks.0.self_attn.q.weight"); !ok {
			t.Fatalf("wan-official inventory missing %s/blocks.0.self_attn.q.weight", namespace)
		}
	}
}
