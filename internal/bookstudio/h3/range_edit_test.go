package h3

import "testing"

func TestSnapRangeToH3GridAndRangeEditWorkflowGraph(t *testing.T) {
	plan := SnapRangeToH3Grid(1.8, 3.6, 8.4, 24)
	if plan.SpanFrames < 22 || (plan.SpanFrames-5)%17 != 0 {
		t.Fatalf("expected SpanFrames on 17*k+5 H3 grid, got %+v", plan)
	}
	if plan.PrefixFrames != 5 || plan.SuffixFrames != 5 {
		t.Fatalf("expected 5 prefix and 5 suffix anchor frames for interior range, got %+v", plan)
	}

	spec := RangeEditSpec{
		RenderSpec: RenderSpec{
			Graph:              "ref2va",
			UNETFile:           "PRISM_DMAD_PDMD_int8.safetensors",
			Prompt:             "Repair hand placement on chessboard",
			Width:              960,
			Height:             544,
			FPS:                24,
			Steps:              8,
			Seed:               4242,
			UseSparseAttention: true,
			SaveLatentPrefix:   "bookstudio_m6_latent",
		},
		InSec:       1.8,
		OutSec:      3.6,
		TotalSec:    8.4,
		FixFrameSec: 2.7,
		Denoise:     0.72,
	}

	graph := BuildRangeEditWorkflowGraph(
		spec,
		[]string{"char_mr_white.png", "loc_parlour.png"},
		[]string{"pre_01.png", "pre_02.png", "pre_03.png", "pre_04.png", "pre_05.png"},
		[]string{"suf_01.png", "suf_02.png", "suf_03.png", "suf_04.png", "suf_05.png"},
		"fix_01_repaired.png",
		"pre_audio.wav",
		"shot_av_latent.safetensors",
	)

	// Verify prefix guide (52), suffix guide (120, frame_idx=-1), fix-frame guide (126), LoadLatent (130), and SaveLatent (95).
	for _, id := range []string{"52", "120", "126", "130", "95"} {
		if _, ok := graph[id]; !ok {
			t.Fatalf("expected node %s in M6 range edit graph", id)
		}
	}
	suf := graph["120"].(map[string]any)["inputs"].(map[string]any)
	if suf["frame_idx"] != -1 {
		t.Fatalf("expected suffix guide frame_idx=-1, got %v", suf["frame_idx"])
	}
	fix := graph["126"].(map[string]any)["inputs"].(map[string]any)
	fixIdx, _ := fix["frame_idx"].(int)
	if fixIdx <= 0 || fixIdx >= plan.SpanFrames-1 {
		t.Fatalf("expected fix-frame guide strictly inside span (0, %d), got %d", plan.SpanFrames-1, fixIdx)
	}
	sched := graph["58"].(map[string]any)["inputs"].(map[string]any)
	if sched["denoise"] != 0.72 {
		t.Fatalf("expected partial denoise 0.72 on LoadLatent range edit, got %v", sched["denoise"])
	}
	guider := graph["56"].(map[string]any)["inputs"].(map[string]any)
	condRef, _ := guider["conditioning"].([]any)
	if len(condRef) != 2 || condRef[0] != "126" {
		t.Fatalf("expected BasicGuider conditioning chained through fix-frame guide 126, got %v", condRef)
	}
}
