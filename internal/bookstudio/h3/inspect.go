// Package h3 provides MiniMax H3 safetensors checkpoint inspection, bounded
// 39-frame AV latent-tail continuation persistence, and an optional ComfyUI
// MiniMax H3 execution worker adapter for immediate Colab L4/H100 rendering.
package h3

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// ComponentKind classifies an inspected safetensors file in a MiniMax H3 stack.
type ComponentKind string

const (
	KindUnknown     ComponentKind = "unknown"
	KindH3Encoder   ComponentKind = "h3-encoder"
	KindH3FL2VA     ComponentKind = "h3-fl2va"
	KindH3Ref2VA    ComponentKind = "h3-ref2va"
	KindH3VisualVAE ComponentKind = "h3-visual-vae"
	KindH3AudioVAE  ComponentKind = "h3-audio-vae"
	KindH3LoRA      ComponentKind = "h3-lora"
)

// CheckpointReport summarizes one safetensors file read solely from its header (zero weight IO).
type CheckpointReport struct {
	Path               string           `json:"path"`
	Kind               ComponentKind    `json:"kind"`
	TensorCount        int              `json:"tensor_count"`
	TotalWeightBytes   int64            `json:"total_weight_bytes"`
	TransformerBlocks  int              `json:"transformer_blocks"`
	AvgBlockBytes      int64            `json:"avg_block_bytes"`
	PrunedAdaLN        bool             `json:"pruned_adaln"`
	QuantLayout        string           `json:"quant_layout"` // "bf16", "fp16", "fp8", "int8_convrot", "nvfp4_awq", "mixed"
	DTypeCounts        map[string]int   `json:"dtype_counts"`
	Metadata           map[string]string `json:"metadata,omitempty"`
}

type safetensorsEntry struct {
	DType   string   `json:"dtype"`
	Shape   []int64  `json:"shape"`
	Offsets [2]int64 `json:"data_offsets"`
}

// InspectSafetensors reads only the uint64 header length + JSON header of a .safetensors file
// to compute exact byte footprints, block counts, quantization layout, and H3 component kind.
func InspectSafetensors(path string) (CheckpointReport, error) {
	f, err := os.Open(path)
	if err != nil {
		return CheckpointReport{}, err
	}
	defer f.Close()

	var headerLen uint64
	if err := binary.Read(f, binary.LittleEndian, &headerLen); err != nil {
		return CheckpointReport{}, fmt.Errorf("read safetensors header length: %w", err)
	}
	if headerLen == 0 || headerLen > 64<<20 {
		return CheckpointReport{}, fmt.Errorf("invalid safetensors header length: %d", headerLen)
	}
	headerBytes := make([]byte, headerLen)
	if _, err := io.ReadFull(f, headerBytes); err != nil {
		return CheckpointReport{}, fmt.Errorf("read safetensors header: %w", err)
	}

	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(headerBytes, &rawMap); err != nil {
		return CheckpointReport{}, fmt.Errorf("parse safetensors header JSON: %w", err)
	}

	rep := CheckpointReport{
		Path:        path,
		DTypeCounts: map[string]int{},
	}

	blockBytes := map[int]int64{}
	hasAdaLNMod := false
	hasLoRA := false
	hasConvRot := false
	hasNVFP4 := false
	hasAudioVAE := false
	hasVisualVAE := false
	hasQwenEncoder := false

	for name, val := range rawMap {
		if name == "__metadata__" {
			_ = json.Unmarshal(val, &rep.Metadata)
			continue
		}
		var entry safetensorsEntry
		if err := json.Unmarshal(val, &entry); err != nil {
			continue
		}
		rep.TensorCount++
		rep.DTypeCounts[entry.DType]++
		sz := entry.Offsets[1] - entry.Offsets[0]
		if sz > 0 {
			rep.TotalWeightBytes += sz
		}

		lower := strings.ToLower(name)
		if strings.Contains(lower, "lora_a") || strings.Contains(lower, "lora_b") || strings.Contains(lower, "lora_up") || strings.Contains(lower, "lora_down") {
			hasLoRA = true
		}
		if strings.Contains(lower, "adaln") && strings.Contains(lower, "modulation") {
			hasAdaLNMod = true
		}
		if strings.Contains(lower, "convrot") || strings.Contains(lower, "rotation") {
			hasConvRot = true
		}
		if strings.Contains(lower, "nvfp4") || strings.Contains(lower, "awq") || strings.Contains(lower, "qweight") {
			hasNVFP4 = true
		}
		if strings.Contains(lower, "audio_vae") || strings.Contains(lower, "vocoder") {
			hasAudioVAE = true
		}
		if strings.Contains(lower, "decoder.conv_in") || strings.Contains(lower, "encoder.conv_in") {
			hasVisualVAE = true
		}
		if strings.Contains(lower, "model.layers.") && strings.Contains(lower, "embed_tokens") {
			hasQwenEncoder = true
		}

		if blkIdx, ok := extractBlockIndex(lower); ok && sz > 0 {
			blockBytes[blkIdx] += sz
		}
	}

	rep.TransformerBlocks = len(blockBytes)
	if rep.TransformerBlocks > 0 {
		var sum int64
		for _, b := range blockBytes {
			sum += b
		}
		rep.AvgBlockBytes = sum / int64(rep.TransformerBlocks)
	}

	base := strings.ToLower(filepath.Base(path))
	rep.Kind = classifyKind(base, hasLoRA, hasAudioVAE, hasVisualVAE, hasQwenEncoder)
	if (rep.Kind == KindH3FL2VA || rep.Kind == KindH3Ref2VA) && !hasAdaLNMod {
		rep.PrunedAdaLN = true
	}
	rep.QuantLayout = classifyQuant(base, rep.DTypeCounts, hasConvRot, hasNVFP4)
	return rep, nil
}

func extractBlockIndex(lowerName string) (int, bool) {
	for _, prefix := range []string{"blocks.", "transformer_blocks.", "double_blocks.", "single_blocks.", "layers.", "model.layers."} {
		if idx := strings.Index(lowerName, prefix); idx >= 0 {
			rest := lowerName[idx+len(prefix):]
			dot := strings.IndexByte(rest, '.')
			if dot > 0 {
				if n, err := strconv.Atoi(rest[:dot]); err == nil && n >= 0 {
					return n, true
				}
			}
		}
	}
	return 0, false
}

func classifyKind(base string, hasLoRA, hasAudioVAE, hasVisualVAE, hasQwenEncoder bool) ComponentKind {
	switch {
	case hasLoRA || strings.Contains(base, "lora"):
		return KindH3LoRA
	case strings.Contains(base, "ref2va"):
		return KindH3Ref2VA
	case strings.Contains(base, "fl2va"):
		return KindH3FL2VA
	case hasAudioVAE || strings.Contains(base, "audio_vae"):
		return KindH3AudioVAE
	case hasVisualVAE || strings.Contains(base, "video_vae") || strings.Contains(base, "lightvae"):
		return KindH3VisualVAE
	case hasQwenEncoder || strings.Contains(base, "qwen3vl") || strings.Contains(base, "encoder"):
		return KindH3Encoder
	default:
		return KindUnknown
	}
}

func classifyQuant(base string, dtypes map[string]int, hasConvRot, hasNVFP4 bool) string {
	switch {
	case hasNVFP4 || strings.Contains(base, "nvfp4"):
		return "nvfp4_awq"
	case hasConvRot || strings.Contains(base, "convrot"):
		return "int8_convrot"
	case dtypes["F8_E4M3"] > 0 || dtypes["F8_E5M2"] > 0 || strings.Contains(base, "fp8"):
		return "fp8"
	case dtypes["I8"] > 0 || strings.Contains(base, "int8"):
		return "int8"
	case dtypes["BF16"] > 0 && len(dtypes) <= 2:
		return "bf16"
	case dtypes["F16"] > 0 && len(dtypes) <= 2:
		return "fp16"
	default:
		keys := make([]string, 0, len(dtypes))
		for k := range dtypes {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		if len(keys) == 0 {
			return "unknown"
		}
		return strings.Join(keys, "+")
	}
}
