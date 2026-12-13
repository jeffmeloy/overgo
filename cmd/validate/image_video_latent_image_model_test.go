//go:build modeltest

package main

import (
	"overgo/internal/artifact"
	"overgo/internal/devicestats"
)

const imageVideoLatentImagesSHA256 = "8d600c3ab06f7531bef85d5d45a077e079efb8e31f550b7081f6db3268a4a77f"

type mediaLatentBundleCase struct {
	Case        string      `json:"case"`
	Run         artifact.ID `json:"run"`
	Acquisition artifact.ID `json:"acquisition"`
	Review      artifact.ID `json:"review"`
	Test        artifact.ID `json:"test_evidence"`
}
type mediaLatentImageBundle struct {
	Version         uint16                  `json:"version"`
	Source          string                  `json:"source_base"`
	Protocol        artifact.ID             `json:"protocol"`
	Cases           []mediaLatentBundleCase `json:"cases"`
	Numerical       []mediaSharedCheck      `json:"numerical"`
	Instrumentation map[string]artifact.ID  `json:"instrumentation"`
	Failed          []artifact.ID           `json:"failed_attempts"`
	Scope           string                  `json:"scope"`
}

type mediaLatentObservation struct {
	Case        string                      `json:"case"`
	Source      string                      `json:"source_base"`
	Model       artifact.ID                 `json:"model"`
	Recipe      artifact.ID                 `json:"recipe"`
	Input       artifact.ID                 `json:"input"`
	Run         artifact.ID                 `json:"validation_run"`
	Output      artifact.ID                 `json:"output"`
	Environment artifact.ID                 `json:"environment"`
	Width       int                         `json:"width"`
	Height      int                         `json:"height"`
	Minimum     float64                     `json:"minimum"`
	Maximum     float64                     `json:"maximum"`
	Finite      bool                        `json:"prequantization_finite"`
	Wall        uint64                      `json:"request_ns"`
	Allocated   uint64                      `json:"allocated_bytes"`
	Peak        uint64                      `json:"peak_host_bytes"`
	Before      *devicestats.ExecutionStats `json:"before_counters"`
	Load        *devicestats.ExecutionStats `json:"load_counters"`
	After       devicestats.ExecutionStats  `json:"after_counters"`
	Memory      devicestats.MemoryStats     `json:"after_memory"`
	Closed      *devicestats.MemoryStats    `json:"closed_memory"`
}
