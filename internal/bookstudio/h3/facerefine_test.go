package h3

import (
	"strings"
	"testing"
)

func TestBuildFaceRefineWorkflowGraphStandardAndPlus(t *testing.T) {
	spec := FaceRefineSpec{
		CharacterName: "Herbert White",
		Strength:      FaceRefineNormal,
		Steps:         8,
		Seed:          42,
		FPS:           24,
		UsePlusNodes:  false,
		LoRA:          &LoRANodeSpec{File: "herbert_lora.safetensors", Strength: 0.75},
	}
	std := BuildFaceRefineWorkflowGraph(spec, "clip_01.mp4", "herbert_face.png")
	if _, ok := std["3"]; !ok {
		t.Fatalf("missing H3FaceTrackCrop node")
	}
	if node30, ok := std["30"].(map[string]any); !ok || node30["class_type"] != "H3FaceStitch" {
		t.Fatalf("expected standard H3FaceStitch node, got %+v", std["30"])
	}
	if _, ok := std["15"]; !ok {
		t.Fatalf("expected optional character LoRA node 15")
	}
	cond := std["20"].(map[string]any)["inputs"].(map[string]any)
	if !strings.Contains(cond["prompt"].(string), "<Picture 1>") {
		t.Fatalf("expected face reference <Picture 1> in prompt, got %q", cond["prompt"])
	}

	spec.UsePlusNodes = true
	plus := BuildFaceRefineWorkflowGraph(spec, "clip_01.mp4", "herbert_face.png")
	for id, want := range map[string]string{
		"30": "H3FaceFlowLock",
		"31": "H3FaceToneMatch",
		"32": "H3FaceStitchPlus",
	} {
		node, ok := plus[id].(map[string]any)
		if !ok || node["class_type"] != want {
			t.Fatalf("node %s: want %s, got %+v", id, want, plus[id])
		}
	}
}

func TestSilentShotSuppressesGuideAudioInComfyGraph(t *testing.T) {
	spec := RenderSpec{
		Graph:      "ref2va",
		Prompt:     "<Subject 1> from <Picture 1> using <Audio 1> speaking in this scene.",
		Width:      960,
		Height:     544,
		Frames:     124,
		FPS:        24,
		Steps:      8,
		Seed:       7,
		SilentShot: true,
	}
	g := BuildWorkflowGraphWithGuides(spec, []string{"char.png"}, "tail.mp4", nil, "tail.wav")
	cond := g["50"].(map[string]any)["inputs"].(map[string]any)
	if strings.Contains(cond["prompt"].(string), "<Audio 1>") {
		t.Fatalf("expected <Audio 1> stripped on silent shot, got %q", cond["prompt"])
	}
	guide := g["52"].(map[string]any)["inputs"].(map[string]any)
	if _, hasAudio := guide["audio"]; hasAudio {
		t.Fatalf("expected silent shot MiniMaxH3AddGuide to omit audio guide, got %+v", guide)
	}
	if _, hasImg := guide["image"]; !hasImg {
		t.Fatalf("expected silent shot MiniMaxH3AddGuide to preserve visual image guide")
	}
}
