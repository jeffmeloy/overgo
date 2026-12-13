//go:build modeltest

package main

import (
	"overgo/internal/artifact"
	"overgo/internal/devicestats"
)

// Filled from the retained comparison only after all declared acquisitions.
const imageVideoTransferSHA256 = "331e33f5a9c6c72afe576eae8ac138deeb3c297ce423a0273404cf92a083f3b0"

type mediaTransferComparison struct {
	Version    uint16                        `json:"version"`
	Decision   string                        `json:"decision"`
	Rationale  string                        `json:"rationale"`
	Acceptance artifact.ID                   `json:"acceptance"`
	Evidence   []artifact.ID                 `json:"evidence"`
	Sources    map[string]artifact.ID        `json:"sources"`
	Cases      []mediaTransferComparisonCase `json:"cases"`
	Quality    []mediaSharedCheck            `json:"quality"`
}

type mediaTransferComparisonCase struct {
	Name           string      `json:"name"`
	Steps          uint64      `json:"steps"`
	StepInputBytes uint64      `json:"step_input_bytes"`
	Baseline       artifact.ID `json:"baseline"`
	Candidate      artifact.ID `json:"candidate"`
	Ablation       artifact.ID `json:"ablation"`
}

type mediaTransferRecord struct {
	Source       string                                              `json:"source_base"`
	Sources      map[string]string                                   `json:"source_sha256"`
	Input        string                                              `json:"input_sha256"`
	Model        artifact.ID                                         `json:"model"`
	Recipe       artifact.ID                                         `json:"recipe"`
	Harness      string                                              `json:"harness_sha256"`
	Acceptance   string                                              `json:"acceptance_sha256"`
	CopyOwner    string                                              `json:"copy_owner_sha256"`
	CopyProbe    string                                              `json:"copy_probe_sha256"`
	CopyTiming   bool                                                `json:"copy_timing_hooks"`
	Completed    string                                              `json:"completed_at"`
	Observations []mediaTransferObservation                          `json:"observations"`
	AfterClose   struct{ Denoiser, Decoder devicestats.MemoryStats } `json:"after_close"`
}

type mediaTransferObservation struct {
	State          string                     `json:"state"`
	Wall           int64                      `json:"wall_ns"`
	Allocated      uint64                     `json:"total_alloc_bytes"`
	HostPeak       uint64                     `json:"process_lifetime_peak_host_bytes"`
	DenoiserBefore devicestats.ExecutionStats `json:"denoiser_before"`
	DenoiserAfter  devicestats.ExecutionStats `json:"denoiser_after"`
	DecoderBefore  devicestats.ExecutionStats `json:"decoder_before"`
	DecoderAfter   devicestats.ExecutionStats `json:"decoder_after"`
	DenoiserMemory devicestats.MemoryStats    `json:"denoiser_memory"`
	DecoderMemory  devicestats.MemoryStats    `json:"decoder_memory"`
	CopyBefore     map[string]int64           `json:"copy_api_before_ns"`
	CopyAfter      map[string]int64           `json:"copy_api_after_ns"`
	Latent         string                     `json:"latent_sha256"`
	Frames         []string                   `json:"frame_sha256"`
	GIF            string                     `json:"gif_sha256"`
	FrameCount     int                        `json:"frames"`
	Width          int                        `json:"width"`
	Height         int                        `json:"height"`
	FPS            int                        `json:"fps"`
	Delay          int                        `json:"delay_centiseconds"`
}
