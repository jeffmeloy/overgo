package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestComfyUIExtraModelPathsMapsOvergoModels verifies ComfyUI install path resolution (flag, OVERGO_COMFYUI_DIR, and
// missing refusal) and extra_model_paths.yaml validation against overgo's models root, accepting both single-line and
// multi-line YAML mappings and refusing configs that omit overgo's models root or required categories.
func TestComfyUIExtraModelPathsMapsOvergoModels(t *testing.T) {
	installDir := t.TempDir()
	modelsRoot := filepath.Join(t.TempDir(), "models")
	testcheck.NoError(t, os.MkdirAll(modelsRoot, 0o755))

	// Explicit flag wins over environment; OVERGO_COMFYUI_DIR resolves when flag is empty.
	t.Setenv(comfyInstallEnv, installDir)
	if got := testcheck.Must(resolveInstallDir("/explicit/comfy"))(t); got != filepath.Clean("/explicit/comfy") {
		t.Fatalf("resolveInstallDir(explicit) = %q; want %q", got, filepath.Clean("/explicit/comfy"))
	}
	if got := testcheck.Must(resolveInstallDir(""))(t); got != installDir {
		t.Fatalf("resolveInstallDir(env) = %q; want %q", got, installDir)
	}

	// Config without overgo's models root is refused.
	testutil.WriteTextFile(t, installDir, "extra_model_paths.yaml", "other:\n    base_path: /elsewhere\n    vae: vae/\n", 0o600)
	if err := validateExtraModelPaths(installDir, modelsRoot); err == nil || !strings.Contains(err.Error(), "maps no section") {
		t.Fatalf("validateExtraModelPaths without overgo section = %v; want refusal", err)
	}

	// Config mapping modelsRoot but omitting clip_vision is refused naming the missing category.
	incomplete := "overgo:\n    base_path: " + modelsRoot + "\n    diffusion_models: diffusion_models/\n    text_encoders: text_encoders/\n    vae: vae/\n"
	testutil.WriteTextFile(t, installDir, "extra_model_paths.yaml", incomplete, 0o600)
	if err := validateExtraModelPaths(installDir, modelsRoot); err == nil || !strings.Contains(err.Error(), "clip_vision") {
		t.Fatalf("validateExtraModelPaths missing clip_vision = %v; want refusal naming clip_vision", err)
	}

	// Complete config using multi-line block scalars passes validation.
	complete := strings.Join([]string{
		"overgo:",
		"    base_path: " + modelsRoot,
		"    diffusion_models: |",
		"        diffusion_models/",
		"        wan-official/diffusion_models/",
		"    text_encoders: |",
		"        text_encoders/",
		"        wan-official/text_encoders/",
		"    vae: vae/",
		"    clip_vision: clip_vision/",
		"",
	}, "\n")
	testutil.WriteTextFile(t, installDir, "extra_model_paths.yaml", complete, 0o600)
	testcheck.NoError(t, validateExtraModelPaths(installDir, modelsRoot))
}

// TestTheComfyUIInstallIsFoundByItsEntryScript verifies that default install
// discovery under ~/ComfyUI requires ComfyUI's main.py entry script rather than
// an arbitrary custom_nodes directory.
func TestTheComfyUIInstallIsFoundByItsEntryScript(t *testing.T) {
	// Serial: overrides HOME/USERPROFILE and OVERGO_COMFYUI_DIR.
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv(comfyInstallEnv, "")

	candidate := filepath.Join(home, "ComfyUI")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(candidate, "custom_nodes"), 0o755))
	if got, err := resolveInstallDir(""); err == nil {
		t.Fatalf("resolveInstallDir admitted ~/ComfyUI without main.py as %q", got)
	}

	testutil.WriteTextFile(t, candidate, "main.py", "# ComfyUI entry\n", 0o600)
	if got := testcheck.Must(resolveInstallDir(""))(t); got != candidate {
		t.Fatalf("resolveInstallDir with main.py = %q, want %q", got, candidate)
	}
}
