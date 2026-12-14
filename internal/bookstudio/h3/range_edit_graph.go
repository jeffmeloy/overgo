package h3

import (
	"context"
	"fmt"
	"math"
	"os"
	"strings"
)

// RangeGridPlan describes an [In, Out] surgical edit span aligned cleanly onto
// MiniMax H3's 17*k + 5 temporal latent grid.
type RangeGridPlan struct {
	FPS           int     `json:"fps"`
	StartFrame    int     `json:"start_frame"`
	EndFrame      int     `json:"end_frame"`
	SpanFrames    int     `json:"span_frames"` // always == 17*k + 5 (>= 22)
	AlignedInSec  float64 `json:"aligned_in_sec"`
	AlignedOutSec float64 `json:"aligned_out_sec"`
	PrefixFrames  int     `json:"prefix_frames"` // locked anchor frames at frame_idx=0
	SuffixFrames  int     `json:"suffix_frames"` // locked anchor frames at frame_idx=-1
}

// SnapRangeToH3Grid aligns an [inSec, outSec] range inside a clip of totalSec
// onto MiniMax H3's 17*k + 5 temporal grid so prefix and suffix anchors stay frame-exact.
func SnapRangeToH3Grid(inSec, outSec, totalSec float64, fps int) RangeGridPlan {
	if fps <= 0 {
		fps = 24
	}
	if totalSec <= 0 {
		totalSec = math.Max(outSec, 4.0)
	}
	if inSec < 0 {
		inSec = 0
	}
	if outSec <= inSec {
		outSec = math.Min(totalSec, inSec+2.0)
	}
	if outSec > totalSec {
		outSec = totalSec
	}
	totalFrames := int(math.Round(totalSec * float64(fps)))
	if totalFrames < 22 {
		totalFrames = 22
	}
	startFrame := int(math.Floor(inSec * float64(fps)))
	endFrame := int(math.Ceil(outSec * float64(fps)))
	if startFrame < 0 {
		startFrame = 0
	}
	if endFrame > totalFrames {
		endFrame = totalFrames
	}
	rawSpan := endFrame - startFrame
	if rawSpan < 22 {
		rawSpan = 22
	}
	// Snap span up to nearest 17*k + 5 (22, 39, 56, 73, 90, ...).
	span := rawSpan + (5-(rawSpan%17)+17)%17
	if span < 22 {
		span = 22
	}
	if startFrame+span > totalFrames {
		startFrame = totalFrames - span
		if startFrame < 0 {
			startFrame = 0
			// Fit largest 17*k + 5 <= totalFrames if clip is shorter than requested span.
			k := (totalFrames - 5) / 17
			if k < 0 {
				k = 0
			}
			span = 17*k + 5
		}
	}
	endFrame = startFrame + span
	prefix := 5
	if startFrame == 0 {
		prefix = 1
	}
	suffix := 5
	if endFrame >= totalFrames {
		suffix = 1
	}
	return RangeGridPlan{
		FPS:           fps,
		StartFrame:    startFrame,
		EndFrame:      endFrame,
		SpanFrames:    span,
		AlignedInSec:  math.Round((float64(startFrame)/float64(fps))*1000) / 1000,
		AlignedOutSec: math.Round((float64(endFrame)/float64(fps))*1000) / 1000,
		PrefixFrames:  prefix,
		SuffixFrames:  suffix,
	}
}

// RangeEditSpec configures an M6 surgical in-place [In, Out] MiniMax H3 range edit.
type RangeEditSpec struct {
	RenderSpec
	PatchKind         string   // "ai_chunk" (@chunk video ref), "keyframe_chunk" (Fix Frame), or "audio_ai"
	ExitMode          string   // "keep_ending" (default dual-end pin) or "continue_to_end" (prefix-only pin)
	InSec             float64  // range start in source clip (seconds)
	OutSec            float64  // range end in source clip (seconds)
	TotalSec          float64  // total source clip duration (seconds)
	PrefixFramePaths  []string // 1..5 closing frames right before InSec -> anchored at frame_idx=0
	SuffixFramePaths  []string // 1..5 opening frames right after OutSec -> anchored at frame_idx=-1 (ignored when ExitMode=="continue_to_end")
	FixFrameImagePath string   // optional VLM-verified MiniMax-H3-Image repaired keyframe
	FixFrameSec       float64  // timestamp of FixFrame inside source clip
	SourceLatentPath  string   // optional persisted .safetensors AV latent for latent-grid editing
	Denoise           float64  // denoise strength when SourceLatentPath is used (default 0.72)
}

// BuildRangeEditWorkflowGraph constructs a MiniMax H3 ComfyUI graph that regenerates ONLY
// the H3-grid-aligned [In, Out] span while locking:
//   - Prefix anchor frames at frame_idx=0 via MiniMaxH3AddGuide
//   - Suffix anchor frames at frame_idx=-1 via MiniMaxH3AddGuide
//   - Optional VLM-verified Fix-Frame keyframe at frame_idx=fixOffset via MiniMaxH3AddGuide
//   - Optional persisted .safetensors AV latent via LoadLatent with partial denoise (zero VAE drift)
func BuildRangeEditWorkflowGraph(
	spec RangeEditSpec,
	uploadedRefs []string,
	uploadedPrefix []string,
	uploadedSuffix []string,
	uploadedFixFrame string,
	uploadedAudio string,
	uploadedLatent string,
) map[string]any {
	plan := SnapRangeToH3Grid(spec.InSec, spec.OutSec, spec.TotalSec, spec.FPS)
	baseSpec := spec.RenderSpec
	baseSpec.Frames = plan.SpanFrames
	baseSpec.FPS = plan.FPS

	// Start from the full production H3 graph (INT8/PRISM + LowVRAM + LoRAs + Shift + SparseAttn + Stage-2 Upscale).
	graph := BuildWorkflowGraphWithTail(baseSpec, uploadedRefs, uploadedPrefix, uploadedAudio)

	// Determine the current conditioning reference entering BasicGuider ("56").
	guider, _ := graph["56"].(map[string]any)
	guiderInputs, _ := guider["inputs"].(map[string]any)
	condRef := guiderInputs["conditioning"]

	// Anchor locked suffix frames at frame_idx = -1 for dual-end keep_ending edits;
	// omit suffix pinning when ExitMode == "continue_to_end" so reveals persist cleanly to clip end.
	keepEnding := !strings.EqualFold(strings.TrimSpace(spec.ExitMode), "continue_to_end")
	if keepEnding && len(uploadedSuffix) > 0 {
		var suffixImgRef []any
		if len(uploadedSuffix) == 1 {
			graph["101"] = map[string]any{
				"class_type": "LoadImage",
				"inputs":     map[string]any{"image": uploadedSuffix[0]},
			}
			suffixImgRef = []any{"101", 0}
		} else {
			for i, name := range uploadedSuffix {
				nid := fmt.Sprintf("10%d", i+1)
				graph[nid] = map[string]any{
					"class_type": "LoadImage",
					"inputs":     map[string]any{"image": name},
				}
				cur := []any{nid, 0}
				if i == 0 {
					suffixImgRef = cur
				} else {
					bid := fmt.Sprintf("11%d", i)
					graph[bid] = map[string]any{
						"class_type": "ImageBatch",
						"inputs": map[string]any{
							"image1": suffixImgRef,
							"image2": cur,
						},
					}
					suffixImgRef = []any{bid, 0}
				}
			}
		}
		graph["120"] = map[string]any{
			"class_type": "MiniMaxH3AddGuide",
			"inputs": map[string]any{
				"conditioning": condRef,
				"vae":          []any{"3", 0},
				"latent":       []any{"50", 1},
				"image":        suffixImgRef,
				"frame_idx":    -1,
				"strength":     0.95,
			},
		}
		condRef = []any{"120", 0}
	}

	// Anchor optional VLM-verified Fix-Frame still at its exact relative frame offset inside the span!
	if strings.TrimSpace(uploadedFixFrame) != "" {
		fixOffset := int(math.Round((spec.FixFrameSec - plan.AlignedInSec) * float64(plan.FPS)))
		if fixOffset < 1 {
			fixOffset = plan.SpanFrames / 2
		}
		if fixOffset >= plan.SpanFrames-1 {
			fixOffset = plan.SpanFrames / 2
		}
		graph["125"] = map[string]any{
			"class_type": "LoadImage",
			"inputs":     map[string]any{"image": uploadedFixFrame},
		}
		graph["126"] = map[string]any{
			"class_type": "MiniMaxH3AddGuide",
			"inputs": map[string]any{
				"conditioning": condRef,
				"vae":          []any{"3", 0},
				"latent":       []any{"50", 1},
				"image":        []any{"125", 0},
				"frame_idx":    fixOffset,
				"strength":     1.0,
			},
		}
		condRef = []any{"126", 0}
	}
	guiderInputs["conditioning"] = condRef

	// When a persisted .safetensors AV latent is supplied, initialize sampling from LoadLatent
	// with partial denoise so untouched regions stay on H3's latent grid with zero VAE color shift.
	if strings.TrimSpace(uploadedLatent) != "" {
		denoise := spec.Denoise
		if denoise <= 0 || denoise > 1.0 {
			denoise = 0.72
		}
		graph["130"] = map[string]any{
			"class_type": "LoadLatent",
			"inputs":     map[string]any{"latent": uploadedLatent},
		}
		if sched, ok := graph["58"].(map[string]any); ok {
			if si, ok := sched["inputs"].(map[string]any); ok {
				si["denoise"] = denoise
			}
		}
		if samp, ok := graph["60"].(map[string]any); ok {
			if si, ok := samp["inputs"].(map[string]any); ok {
				si["latent_image"] = []any{"130", 0}
			}
		}
	}

	return graph
}

// RenderRangeEdit uploads prefix/suffix/fix-frame guides and executes an in-place [In, Out]
// range edit on the ComfyUI MiniMax H3 worker, returning the rendered patch MP4 bytes.
func (w *ComfyWorker) RenderRangeEdit(ctx context.Context, spec RangeEditSpec) ([]byte, RangeGridPlan, error) {
	if w.BaseURL == "" {
		return nil, RangeGridPlan{}, fmt.Errorf("comfy worker URL is empty")
	}
	plan := SnapRangeToH3Grid(spec.InSec, spec.OutSec, spec.TotalSec, spec.FPS)
	uploadList := func(paths []string) ([]string, error) {
		var out []string
		for _, p := range paths {
			if strings.TrimSpace(p) == "" || strings.HasSuffix(strings.ToLower(p), ".svg") {
				continue
			}
			if _, err := os.Stat(p); err != nil {
				continue
			}
			name, err := w.UploadImage(ctx, p)
			if err != nil {
				return nil, err
			}
			out = append(out, name)
		}
		return out, nil
	}
	refs, err := uploadList(spec.RefImagePaths)
	if err != nil {
		return nil, plan, fmt.Errorf("upload refs: %w", err)
	}
	prefix, err := uploadList(spec.PrefixFramePaths)
	if err != nil {
		return nil, plan, fmt.Errorf("upload prefix frames: %w", err)
	}
	suffix, err := uploadList(spec.SuffixFramePaths)
	if err != nil {
		return nil, plan, fmt.Errorf("upload suffix frames: %w", err)
	}
	uploadedFix := ""
	if p := strings.TrimSpace(spec.FixFrameImagePath); p != "" {
		if _, err := os.Stat(p); err == nil {
			if name, uErr := w.UploadImage(ctx, p); uErr == nil {
				uploadedFix = name
			}
		}
	}
	uploadedAudio := ""
	if p := strings.TrimSpace(spec.StartGuideAudioPath); p != "" {
		if _, err := os.Stat(p); err == nil {
			if name, uErr := w.UploadAudio(ctx, p); uErr == nil {
				uploadedAudio = name
			}
		}
	}
	uploadedLatent := ""
	if p := strings.TrimSpace(spec.SourceLatentPath); p != "" {
		if _, err := os.Stat(p); err == nil {
			if name, uErr := w.UploadImage(ctx, p); uErr == nil {
				uploadedLatent = name
			}
		}
	}
	graph := BuildRangeEditWorkflowGraph(spec, refs, prefix, suffix, uploadedFix, uploadedAudio, uploadedLatent)
	mp4, err := w.queueAndDownload(ctx, graph)
	return mp4, plan, err
}
