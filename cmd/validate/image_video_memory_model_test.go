//go:build modeltest

package main

import (
	"overgo/internal/artifact"
)

const imageVideoMemorySHA256 = "5c62c46d0f730731a5f1bf199491da557fe3b5295891188a429381fb060006f6"

type mediaMemoryComparison struct {
	Version         uint16                 `json:"version"`
	Decision        string                 `json:"decision"`
	Rationale       string                 `json:"rationale"`
	Acceptance      artifact.ID            `json:"acceptance"`
	Sources         map[string]artifact.ID `json:"sources"`
	Evidence        []artifact.ID          `json:"evidence"`
	Quality         []mediaSharedCheck     `json:"quality"`
	Cases           []mediaMemoryCase      `json:"cases"`
	LayoutBaseline  artifact.ID            `json:"layout_baseline"`
	LayoutCandidate artifact.ID            `json:"layout_candidate"`
	LayoutAblation  artifact.ID            `json:"layout_ablation"`
}

type mediaMemoryCase struct {
	Name      string      `json:"name"`
	Steps     uint64      `json:"steps"`
	Baseline  artifact.ID `json:"baseline"`
	Candidate artifact.ID `json:"candidate"`
}

type mediaLayoutLifetime struct {
	Trace     bool   `json:"trace"`
	Allocated uint64 `json:"allocated_bytes"`
	Calls     uint64 `json:"allocation_calls"`
	Bytes     uint64 `json:"layout_bytes"`
	Steps     uint64 `json:"steps"`
	Output    string `json:"output_sha256"`
}

type mediaMemoryStorage struct {
	Pool struct {
		Total     uint64 `json:"total_bytes"`
		Free      uint64 `json:"free_bytes"`
		Live      uint64 `json:"live_bytes"`
		Count     uint64 `json:"allocation_count"`
		FreeCount uint64 `json:"free_count"`
	} `json:"denoiser_pool"`
	Arena struct {
		Required  uint64 `json:"arenaRequiredBytes"`
		Committed uint64 `json:"arenaCommittedBytes"`
		Unused    uint64 `json:"arenaUnusedBytes"`
	} `json:"denoiser_arena"`
	DecoderBytes uint64 `json:"decoder_workspace_bytes"`
	DecoderCount uint64 `json:"decoder_workspace_count"`
	Patch        uint64 `json:"patch_logical_bytes"`
	Branch       uint64 `json:"branch_output_logical_bytes"`
}
