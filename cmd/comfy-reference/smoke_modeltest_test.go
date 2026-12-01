//go:build modeltest

package main

import (
	"cmp"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestLinuxComfyUIHoldsEveryWanWorkflowNode verifies live against the local ComfyUI server that /system_stats reports
// the GPU, git commit provenance reads cleanly from the install, extra_model_paths.yaml maps overgo's models root,
// /models/* lists all seven fetched Wan 2.1 1.3B files, and /object_info provides every execution node class used by
// the four official Wan 2.1 1.3B workflows (linux-comfyui-wire/smoke).
func TestLinuxComfyUIHoldsEveryWanWorkflowNode(t *testing.T) {
	root := testutil.RepoRoot(t)
	installDir := testcheck.Must(resolveInstallDir(""))(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	testcheck.NoError(t, validateExtraModelPaths(installDir, roots.StoreModels))

	recipe := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	workflows := []string{
		testutil.FixturePath(t, "fixtures/comfy/wan-official/text_to_video_wan.json"),
		testutil.FixturePath(t, "fixtures/comfy/wan-official/wan2.1_fun_inp.json"),
		testutil.FixturePath(t, "fixtures/comfy/wan-official/wan2.1_fun_control.json"),
		testutil.FixturePath(t, "fixtures/comfy/wan-official/video_wan2.1_fun_camera_v1.1_1.3B.json"),
	}
	server := cmp.Or(os.Getenv("OVERGO_COMFYUI_SERVER"), "http://127.0.0.1:8189")
	report := testcheck.Must(smokeCheck(t.Context(), server, installDir, workflows, recipe))(t)
	if report.CheckedNodes == 0 || report.CheckedModels != 7 || report.DeviceVRAM == 0 {
		t.Fatalf("unexpected smoke report: %+v", report)
	}
	t.Logf("ComfyUI %s verified: VRAM=%d GiB, commits=%v, classes=%d, checked_nodes=%d, checked_models=%d",
		report.Version, report.DeviceVRAM>>30, report.Commits, report.ObjectClasses, report.CheckedNodes, report.CheckedModels)
}
