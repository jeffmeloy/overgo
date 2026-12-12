// Package drama3 implements clean-room Overgo recipe components for Fish Audio's
// Drama 3 multi-speaker speech & dramatic sound model using Overgo's native GGUF
// reader, qwen35moe backbone, and quantized CUDA/host primitives.
//
// No upstream fish-speech code is copied; all components are derived strictly from
// the published model weights and GGUF metadata schema (qwen35moe + drama3_gen mmproj).
package drama3

import (
	"fmt"
	"strings"

	"overgo/internal/gguf"
)

// SemanticTokenStart and SemanticTokenEnd bound Drama 3's 4096 semantic audio tokens
// inside the Qwen3.5-MoE vocabulary (as declared in model metadata).
const (
	SemanticTokenStart = 248099
	SemanticTokenEnd   = 252194
	NumCodebooks       = 10
	SampleRateHz       = 44100
	FrameRateHz        = 21.533203125 // 44100 / 2048
)

// QuantProfile selects a matched Drama 3 GGUF backbone + mmproj pair sized to a GPU's VRAM.
type QuantProfile struct {
	Name              string  `json:"name"`
	Repo              string  `json:"repo"`
	BackboneFile      string  `json:"backbone_file"`
	BackboneSHA256    string  `json:"backbone_sha256"`
	BackboneGB        float64 `json:"backbone_gb"`
	Experts           int     `json:"experts"`
	MMProjFile        string  `json:"mmproj_file"`
	MMProjSHA256      string  `json:"mmproj_sha256"`
	MMProjGB          float64 `json:"mmproj_gb"`
	TotalWeightGB     float64 `json:"total_weight_gb"`
	StreamExperts     bool    `json:"stream_experts"`
	EstimatedPeakGB   float64 `json:"estimated_peak_gb"`
	RecommendedReason string  `json:"recommended_reason"`
}

// SelectQuantProfile chooses the highest-fidelity quantized Drama 3 GGUF pair that fits
// cleanly inside vramBudgetGB (including ~2.5 GB activation/KV/codec headroom).
func SelectQuantProfile(vramBudgetGB float64) QuantProfile {
	switch {
	case vramBudgetGB >= 22:
		return QuantProfile{
			Name:              "drama3-4bpw-k256 + q8_0",
			Repo:              "LattifAI/Drama-3-GGUF",
			BackboneFile:      "drama3-4bpw-k256.gguf",
			BackboneSHA256:    "1b17612adea1d2b70e3608c4d3f6da5b51490703b28e5541d337432d8ac361f7",
			BackboneGB:        17.34,
			Experts:           256,
			MMProjFile:        "mmproj-drama3-q8_0.gguf",
			MMProjSHA256:      "db560d3c5ff124a19b188f8b4eea2775ef340f8322daa1247751cdb019bd54b5",
			MMProjGB:          2.17,
			TotalWeightGB:     19.51,
			StreamExperts:     false,
			EstimatedPeakGB:   21.6,
			RecommendedReason: "Full 256-expert ~4bpw qwen35moe backbone + Q8_0 codebook/DAC tower fits resident on 24 GB L4/4090/H100.",
		}
	case vramBudgetGB >= 16:
		return QuantProfile{
			Name:              "drama3-3bpw-k192 + q5_k",
			Repo:              "LattifAI/Drama-3-GGUF",
			BackboneFile:      "drama3-3bpw-k192.gguf",
			BackboneSHA256:    "4ec0c4c7cb756d538d090b701ee7da14b97d0385bec73d04278f1aaad08f4b9d",
			BackboneGB:        12.98,
			Experts:           192,
			MMProjFile:        "mmproj-drama3-q5_k.gguf",
			MMProjSHA256:      "cd954c2e8c9e14460de1f6c504fb3b146f0955daebc3d796032dd7515a49b36d",
			MMProjGB:          1.71,
			TotalWeightGB:     14.69,
			StreamExperts:     false,
			EstimatedPeakGB:   15.8,
			RecommendedReason: "Pruned 192-expert ~3bpw backbone + Q5_K audio tower fits resident on 16 GB consumer GPUs.",
		}
	case vramBudgetGB >= 12:
		return QuantProfile{
			Name:              "drama3-2bpw-k192 + q4_k",
			Repo:              "LattifAI/Drama-3-GGUF",
			BackboneFile:      "drama3-2bpw-k192.gguf",
			BackboneSHA256:    "f3e3b8ae7773d93c5b7756c09fc79c9230755b70d9d3791710decd9da7e61acb",
			BackboneGB:        8.65,
			Experts:           192,
			MMProjFile:        "mmproj-drama3-q4_k.gguf",
			MMProjSHA256:      "3c4bc74e5ff080a210d13286ddd319aadb48eb37331baec5c9278c78b9230c5f",
			MMProjGB:          1.56,
			TotalWeightGB:     10.21,
			StreamExperts:     false,
			EstimatedPeakGB:   11.4,
			RecommendedReason: "Pruned 192-expert ~2bpw backbone + Q4_K audio tower fits resident on 12 GB GPUs.",
		}
	default:
		return QuantProfile{
			Name:              "drama3-2bpw-k192 + q4_k (streamed)",
			Repo:              "LattifAI/Drama-3-GGUF",
			BackboneFile:      "drama3-2bpw-k192.gguf",
			BackboneSHA256:    "f3e3b8ae7773d93c5b7756c09fc79c9230755b70d9d3791710decd9da7e61acb",
			BackboneGB:        8.65,
			Experts:           192,
			MMProjFile:        "mmproj-drama3-q4_k.gguf",
			MMProjSHA256:      "3c4bc74e5ff080a210d13286ddd319aadb48eb37331baec5c9278c78b9230c5f",
			MMProjGB:          1.56,
			TotalWeightGB:     10.21,
			StreamExperts:     true,
			EstimatedPeakGB:   6.8,
			RecommendedReason: "Streams inactive MoE routed experts from pinned host RAM via CUDA async copy while keeping 3B active weights + Q4_K DAC tower resident in 8 GB VRAM.",
		}
	}
}

// InspectionReport summarizes a verified Drama 3 backbone + mmproj GGUF pair.
type InspectionReport struct {
	BackboneArch       string         `json:"backbone_arch"`
	BackboneLayers     uint32         `json:"backbone_layers"`
	BackboneExperts    uint32         `json:"backbone_experts"`
	BackboneActive     uint32         `json:"backbone_active_experts"`
	BackboneTensors    int            `json:"backbone_tensors"`
	BackboneBytes      uint64         `json:"backbone_bytes"`
	MMProjType         string         `json:"mmproj_type"`
	SpeakerEncoderType string         `json:"speaker_encoder_type,omitempty"`
	CodebookMTPLayers  uint32         `json:"codebook_mtp_layers"`
	MMProjTensors      int            `json:"mmproj_tensors"`
	MMProjBytes        uint64         `json:"mmproj_bytes"`
	ComponentCounts    map[string]int `json:"component_counts"`
	HasSpeakerEncoder  bool           `json:"has_speaker_encoder"`
	ReadyForOvergo     bool           `json:"ready_for_overgo"`
	Notes              []string       `json:"notes,omitempty"`
}

// InspectGGUF opens a Drama 3 backbone GGUF and/or mmproj GGUF via Overgo's native
// internal/gguf reader and validates every required recipe component without loading weights.
func InspectGGUF(backbonePath, mmprojPath string) (InspectionReport, error) {
	rep := InspectionReport{ComponentCounts: map[string]int{}}

	if strings.TrimSpace(backbonePath) != "" {
		bf, err := gguf.Open(backbonePath)
		if err != nil {
			return rep, fmt.Errorf("drama3: open backbone gguf: %w", err)
		}
		defer bf.Close()

		rep.BackboneArch = metaString(bf, "general.architecture")
		rep.BackboneLayers = metaUint32(bf, rep.BackboneArch+".block_count")
		rep.BackboneExperts = metaUint32(bf, rep.BackboneArch+".expert_count")
		rep.BackboneActive = metaUint32(bf, rep.BackboneArch+".expert_used_count")
		rep.BackboneTensors = len(bf.Tensors)
		for _, t := range bf.Tensors {
			rep.BackboneBytes += t.Size
		}
		if rep.BackboneArch != "qwen35moe" {
			rep.Notes = append(rep.Notes, fmt.Sprintf("expected backbone arch qwen35moe, got %q", rep.BackboneArch))
		}
	}

	if strings.TrimSpace(mmprojPath) != "" {
		mf, err := gguf.Open(mmprojPath)
		if err != nil {
			return rep, fmt.Errorf("drama3: open mmproj gguf: %w", err)
		}
		defer mf.Close()

		rep.MMProjType = metaString(mf, "clip.gen.audio.projector_type")
		rep.SpeakerEncoderType = metaString(mf, "clip.audio.projector_type")
		rep.CodebookMTPLayers = metaUint32(mf, "clip.gen.audio.block_count")
		rep.MMProjTensors = len(mf.Tensors)
		for _, t := range mf.Tensors {
			rep.MMProjBytes += t.Size
			switch {
			case strings.HasPrefix(t.Name, "a.gen.code.blk."):
				rep.ComponentCounts["codebook_mtp"]++
			case strings.HasPrefix(t.Name, "a.gen.wav.quant."):
				rep.ComponentCounts["rvq_codebooks"]++
			case strings.HasPrefix(t.Name, "a.gen.wav.tfm."):
				rep.ComponentCounts["dac_pre_transformer"]++
			case strings.HasPrefix(t.Name, "a.gen.wav.up."):
				rep.ComponentCounts["dac_upsampler"]++
			case strings.HasPrefix(t.Name, "a.gen.wav.dac."):
				rep.ComponentCounts["dac_vocoder"]++
			case strings.HasPrefix(t.Name, "a.codec.") || strings.HasPrefix(t.Name, "a.blk."):
				rep.ComponentCounts["speaker_encoder"]++
			}
		}
		rep.HasSpeakerEncoder = rep.ComponentCounts["speaker_encoder"] > 0
	}

	hasBackbone := backbonePath == "" || rep.BackboneArch == "qwen35moe"
	hasMMProj := mmprojPath == "" || (rep.MMProjType == "drama3_gen" &&
		rep.ComponentCounts["codebook_mtp"] > 0 &&
		rep.ComponentCounts["rvq_codebooks"] > 0 &&
		rep.ComponentCounts["dac_vocoder"] > 0)
	rep.ReadyForOvergo = hasBackbone && hasMMProj && (backbonePath != "" || mmprojPath != "")
	return rep, nil
}

func metaString(f *gguf.File, key string) string {
	v, ok := f.MetadataValue(key)
	if !ok {
		return ""
	}
	s, _ := v.Data.(string)
	return s
}

func metaUint32(f *gguf.File, key string) uint32 {
	v, ok := f.MetadataValue(key)
	if !ok {
		return 0
	}
	switch n := v.Data.(type) {
	case uint32:
		return n
	case int32:
		if n > 0 {
			return uint32(n)
		}
	case uint64:
		return uint32(n)
	}
	return 0
}
