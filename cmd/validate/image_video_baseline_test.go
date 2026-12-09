package main

import (
	"overgo/internal/artifact"
)

type mediaLoaderAcquisition struct {
	Consumer     string      `json:"consumer"`
	Observations artifact.ID `json:"observations"`
	Evidence     artifact.ID `json:"evidence"`
	Command      string      `json:"command"`
}

type mediaLoaderObservation struct {
	Consumer  string `json:"consumer"`
	State     string `json:"load_state"`
	Wall      int64  `json:"wall_ns"`
	Allocated uint64 `json:"total_alloc_bytes"`
	Calls     uint64 `json:"allocation_calls"`
	Peak      uint64 `json:"process_lifetime_peak_host_bytes"`
	Live      uint64 `json:"live_heap_bytes"`
	Released  uint64 `json:"heap_bytes_after_release_gc"`
	Source    uint64 `json:"source_bytes"`
	Elements  uint64 `json:"elements"`
	Tensors   uint64 `json:"tensors"`
	Values    string `json:"values_sha256"`
	Upload    uint64 `json:"host_to_device_bytes"`
	Download  uint64 `json:"device_to_host_bytes"`
	Device    uint64 `json:"device_allocated_bytes"`
	Scope     string `json:"scope"`
}
